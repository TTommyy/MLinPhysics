"""Read and write ``.pscene`` files: compressed NumPy archives, never pickled."""

import os
import tempfile
from datetime import datetime
from pathlib import Path

import numpy as np

from physics_sim.core import ForceRecord, SavedTrailBlock, SavedTrails, SceneData
from physics_sim.core.validation import validate_bounds

from .model import (
    FORMAT_VERSION,
    GROUP_COLUMNS,
    KIND_FULL,
    SCENE_EXTENSION,
    SCENE_KINDS,
    SceneFileError,
    SceneSummary,
    ball_ids,
)
from .trail_choice import TRAIL_MODES

# What wrong values in a file lead to. _Archive raises ValueError for what can't be read.
_READ_ERRORS = (ValueError, TypeError, LookupError, OverflowError, MemoryError)
_DEFAULT_MODE = 0o644
_MAX_STEPS_AGO = 2**53  # drawing needs steps that fit into a float

_FLOAT_SCALAR_COLUMNS = frozenset({
    "radius",
    "mass",
    "restitution",
    "drag",
    "friction",
    "width",
    "height",
    "depth",
})


def ensure_scene_extension(path: str) -> str:
    return path if path.lower().endswith(SCENE_EXTENSION) else path + SCENE_EXTENSION


# ---------------------------------------------------------------------- writing
def _scene_to_arrays(scene: SceneData) -> dict[str, np.ndarray]:
    arrays: dict[str, np.ndarray] = {
        "meta/format_version": np.array(FORMAT_VERSION),
        "meta/kind": np.array(scene.kind),
        "meta/dimensions": np.array(scene.dimensions),
        "meta/bounds": np.asarray(scene.bounds, dtype=np.float64),
        "meta/sim_time": np.array(scene.sim_time, dtype=np.float64),
        "meta/friction_enabled": np.array(bool(scene.friction_enabled)),
        "meta/saved_at": np.array(scene.saved_at, dtype=np.str_),
        "meta/author": np.array(scene.author, dtype=np.str_),
        "entities/order": np.array(scene.order, dtype=np.str_),
        "forces/count": np.array(len(scene.forces)),
    }
    for group, columns in scene.groups.items():
        for name, values in columns.items():
            arrays[f"entities/{group}/{name}"] = values
    for i, force in enumerate(scene.forces):
        arrays[f"forces/{i}/type"] = np.array(force.type)
        for name, value in force.params.items():
            arrays[f"forces/{i}/param/{name}"] = np.array(value)
        for name, value in force.state.items():
            arrays[f"forces/{i}/state/{name}"] = np.array(value, dtype=np.float64)
    if scene.trails is not None:
        arrays.update(_trails_to_arrays(scene.trails))
    for key, array in arrays.items():
        if array.dtype.hasobject:
            raise SceneFileError(f"Can't store {key}: it isn't plain data")
    return arrays


def _trails_to_arrays(trails: SavedTrails) -> dict[str, np.ndarray]:
    arrays = {
        "trails/count": np.array(len(trails.blocks)),
        "trails/chosen": np.array(trails.chosen, dtype=np.str_),
    }
    if trails.mode is not None:
        arrays["trails/mode"] = np.array(trails.mode)
    for i, block in enumerate(trails.blocks):
        arrays[f"trails/{i}/steps_ago"] = np.array(min(block.steps_ago, _MAX_STEPS_AGO))
        arrays[f"trails/{i}/ids"] = np.array(block.ids, dtype=np.str_)
        arrays[f"trails/{i}/positions"] = block.positions
    return arrays


def write_scene(path: str | Path, scene: SceneData) -> None:
    """Write atomically: an existing file is only replaced by a complete one."""
    arrays = _scene_to_arrays(scene)
    target = Path(path)
    temp_name: str | None = None
    try:
        mode = (
            os.stat(target).st_mode & 0o777 if target.exists() else _DEFAULT_MODE
        )
        fd, temp_name = tempfile.mkstemp(dir=target.parent, suffix=".tmp")
        with os.fdopen(fd, "wb") as handle:
            np.savez_compressed(handle, **arrays)
            handle.flush()
            os.fsync(handle.fileno())
        os.chmod(temp_name, mode)
        os.replace(temp_name, target)
    except OSError as exc:
        if temp_name is not None and os.path.exists(temp_name):
            os.unlink(temp_name)
        raise SceneFileError(f"Couldn't save {target.name}: {exc}") from exc


# ---------------------------------------------------------------------- reading
class _Archive:
    """The arrays in a file. Raises ``ValueError`` for whatever can't be read as one.

    Damaged files make NumPy raise almost anything, or return bytes instead of an array.
    """

    def __init__(self, path: str | Path):
        try:
            self._data = np.load(path, allow_pickle=False)
        except Exception as exc:
            raise ValueError(str(exc)) from exc
        if not isinstance(self._data, np.lib.npyio.NpzFile):
            raise ValueError("not a scene archive")
        self.files: list[str] = self._data.files

    def __enter__(self) -> "_Archive":
        return self

    def __exit__(self, *_) -> None:
        self._data.close()

    def __getitem__(self, key: str) -> np.ndarray:
        try:
            value = self._data[key]
        except Exception as exc:
            raise ValueError(f"can't read {key}: {exc}") from exc
        if not isinstance(value, np.ndarray):
            raise ValueError(f"{key} isn't an array")
        return value


def _check_header(data) -> tuple[str, int]:
    version = int(data["meta/format_version"])
    if version > FORMAT_VERSION:
        raise SceneFileError(
            f"This file uses format version {version}, "
            f"newer than this app supports ({FORMAT_VERSION})."
        )
    if version < 1:
        raise ValueError(f"invalid format version {version}")
    kind = str(data["meta/kind"])
    if kind not in SCENE_KINDS:
        raise ValueError(f"invalid scene kind {kind!r}")
    dimensions = int(data["meta/dimensions"])
    if dimensions not in (2, 3):
        raise ValueError(f"invalid dimensions {dimensions}")
    return kind, dimensions


def _read_text(data, key: str) -> str:
    value = data[key]
    if value.dtype.kind != "U" or value.ndim != 0:
        raise ValueError(f"{key} must be text")
    return str(value)


def _read_saved_at(data) -> str:
    saved_at = _read_text(data, "meta/saved_at")
    if datetime.fromisoformat(saved_at).utcoffset() is None:
        raise ValueError("saved_at has no UTC offset")
    return saved_at


def _check_column(group: str, name: str, values: np.ndarray, n: int, d: int) -> None:
    label = f"{group}/{name}"
    if values.shape[:1] != (n,):
        raise ValueError(f"{label} has {values.shape[:1]} rows, expected {n}")
    if name == "id":
        valid = values.dtype.kind == "U" and values.ndim == 1
    elif name in ("position", "velocity"):
        valid = values.dtype.kind == "f" and values.shape == (n, d)
    elif name == "rotation_enabled":
        valid = values.dtype.kind == "b" and values.ndim == 1
    elif name in ("angular_velocity", "orientation"):
        expected = (n, 3) if d == 3 else (n,)
        valid = values.dtype.kind == "f" and values.shape == expected
    elif name == "color":
        valid = values.dtype == np.uint8 and values.shape == (n, 3)
    elif name in _FLOAT_SCALAR_COLUMNS:
        valid = values.dtype.kind == "f" and values.ndim == 1
    else:
        valid = False
    if not valid:
        raise ValueError(f"{label} has invalid type or shape: {values.dtype} {values.shape}")


def _read_groups(data, dimensions: int) -> dict[str, dict[str, np.ndarray]]:
    groups: dict[str, dict[str, np.ndarray]] = {}
    for key in data.files:
        if not key.startswith("entities/") or key == "entities/order":
            continue
        _, group, name = key.split("/", 2)
        if group not in GROUP_COLUMNS or name not in GROUP_COLUMNS[group]:
            raise ValueError(f"unexpected entry {key}")
        groups.setdefault(group, {})[name] = data[key]

    for group, columns in groups.items():
        expected = set(GROUP_COLUMNS[group])
        if group == "rect" and dimensions == 2:
            expected.discard("depth")
        if set(columns) != expected:
            raise ValueError(f"{group} has columns {sorted(columns)}")
        n = columns["id"].shape[0] if columns["id"].ndim else -1
        for name, values in columns.items():
            _check_column(group, name, values, n, dimensions)
    return groups


def _read_order(data, groups: dict[str, dict[str, np.ndarray]]) -> list[str]:
    order_array = data["entities/order"]
    if order_array.dtype.kind != "U" or order_array.ndim != 1:
        raise ValueError("invalid entity order")
    order = order_array.tolist()
    ids: list[str] = []
    for columns in groups.values():
        ids.extend(columns["id"].tolist())
    if len(set(ids)) != len(ids):
        raise ValueError("duplicate entity ids")
    if len(order) != len(ids) or set(order) != set(ids):
        raise ValueError("entity order doesn't match entity ids")
    return order


def _read_forces(data) -> list[ForceRecord]:
    count = int(data["forces/count"])
    if count < 0:
        raise ValueError("invalid force count")
    forces = [
        ForceRecord(type=str(data[f"forces/{i}/type"]), params={}, state={})
        for i in range(count)
    ]
    for key in data.files:
        if not key.startswith("forces/") or key == "forces/count":
            continue
        parts = key.split("/")
        index = int(parts[1])
        if index >= count or index < 0:
            raise ValueError(f"unexpected entry {key}")
        if len(parts) == 3 and parts[2] == "type":
            continue
        if len(parts) != 4 or parts[2] not in ("param", "state"):
            raise ValueError(f"unexpected entry {key}")
        value = data[key]
        if parts[2] == "param":
            if value.dtype.kind not in "biuf" or value.ndim > 1:
                raise ValueError(f"invalid force parameter {key}")
            forces[index].params[parts[3]] = value.tolist()
        else:
            if value.dtype.kind != "f" or value.ndim != 0:
                raise ValueError(f"invalid force state {key}")
            forces[index].state[parts[3]] = float(value)
    return forces


def _read_integer(data, key: str) -> int:
    value = data[key]
    if value.dtype.kind != "i" or value.ndim != 0:
        raise ValueError(f"{key} must be an integer")
    return int(value)


def _read_ball_ids(data, key: str, balls: set[str]) -> list[str]:
    value = data[key]
    if value.dtype.kind != "U" or value.ndim != 1:
        raise ValueError(f"{key} must be a list of ids")
    ids = value.tolist()
    if not balls.issuperset(ids):
        raise ValueError(f"{key} has ids that aren't balls of the scene")
    return ids


def _read_trail_block(data, name: str, dimensions: int, balls: set[str]) -> SavedTrailBlock:
    ids = _read_ball_ids(data, f"{name}/ids", balls)
    if len(set(ids)) != len(ids):
        raise ValueError(f"{name} has duplicate ids")
    positions = data[f"{name}/positions"]
    rows = positions.shape[0] if positions.ndim else 0
    if (
        positions.dtype != np.float32
        or rows < 2
        or positions.shape != (rows, len(ids), dimensions)
    ):
        raise ValueError(
            f"{name}/positions has invalid type or shape: {positions.dtype} {positions.shape}"
        )
    if not np.isfinite(positions).all():
        raise ValueError(f"{name}/positions has values that aren't finite")
    steps_ago = _read_integer(data, f"{name}/steps_ago")
    if steps_ago < rows - 1:
        raise ValueError(f"{name} ends after the scene was saved")
    if steps_ago > _MAX_STEPS_AGO:
        raise ValueError(f"{name} began too long ago")
    return SavedTrailBlock(steps_ago, ids, positions)


def _read_trails(data, scene: SceneData) -> SavedTrails | None:
    found = {key for key in data.files if key.startswith("trails/")}
    if not found:
        return None
    count = _read_integer(data, "trails/count")
    expected = {"trails/count", "trails/chosen"}
    if scene.kind == KIND_FULL:
        expected.add("trails/mode")
    for i in range(min(count, len(found))):  # a damaged count can be huge
        expected |= {f"trails/{i}/{name}" for name in ("steps_ago", "ids", "positions")}
    if count < 0 or found != expected:
        raise ValueError("trails have missing or unexpected entries")
    mode = None
    if scene.kind == KIND_FULL:
        mode = _read_text(data, "trails/mode")
        if mode not in TRAIL_MODES:
            raise ValueError(f"invalid trails mode {mode!r}")
    balls = set(ball_ids(scene))
    return SavedTrails(
        chosen=_read_ball_ids(data, "trails/chosen", balls),
        blocks=[
            _read_trail_block(data, f"trails/{i}", scene.dimensions, balls) for i in range(count)
        ],
        mode=mode,
    )


def read_scene(path: str | Path) -> SceneData:
    name = Path(path).name
    try:
        with _Archive(path) as data:
            kind, dimensions = _check_header(data)
            bounds = validate_bounds(data["meta/bounds"])
            if len(bounds) != dimensions:
                raise ValueError("bounds don't match dimensions")
            groups = _read_groups(data, dimensions)
            sim_time = float(data["meta/sim_time"])
            if not np.isfinite(sim_time) or sim_time < 0.0:
                raise ValueError(f"invalid simulation time {sim_time}")
            scene = SceneData(
                kind=kind,
                dimensions=dimensions,
                bounds=bounds,
                sim_time=sim_time,
                friction_enabled=bool(data["meta/friction_enabled"]),
                saved_at=_read_saved_at(data),
                author=_read_text(data, "meta/author"),
                order=_read_order(data, groups),
                groups=groups,
                forces=_read_forces(data),
            )
            scene.trails = _read_trails(data, scene)
            return scene
    except SceneFileError:
        raise
    except _READ_ERRORS as exc:
        raise SceneFileError(f"{name} isn't a valid scene file: {exc}") from exc


def read_scene_summary(path: str | Path) -> SceneSummary:
    """Read just enough to describe a file, for listing it in a dialog."""
    name = Path(path).name
    try:
        with _Archive(path) as data:
            kind, dimensions = _check_header(data)
            return SceneSummary(
                kind=kind,
                dimensions=dimensions,
                entity_count=int(data["entities/order"].shape[0]),
                force_count=int(data["forces/count"]),
            )
    except SceneFileError:
        raise
    except _READ_ERRORS as exc:
        raise SceneFileError(f"{name} isn't a valid scene file: {exc}") from exc
