"""Reading and writing .pscene files."""

import io
import os
import stat
import sys
import zipfile

import numpy as np
import pytest
from scene_fixtures import make_scene, make_trails

from physics_sim.core import ForceRecord, SavedTrails, SceneData
from physics_sim.scene import codec
from physics_sim.scene.codec import (
    ensure_scene_extension,
    read_scene,
    read_scene_summary,
    write_scene,
)
from physics_sim.scene.model import FORMAT_VERSION, SceneFileError, SceneSummary

DIMS = (2, 3)


def _assert_scenes_equal(a: SceneData, b: SceneData) -> None:
    assert a.kind == b.kind
    assert a.dimensions == b.dimensions
    assert a.bounds == b.bounds
    assert a.sim_time == b.sim_time
    assert a.friction_enabled == b.friction_enabled
    assert a.saved_at == b.saved_at
    assert a.author == b.author
    assert a.order == b.order
    assert set(a.groups) == set(b.groups)
    for group, columns in a.groups.items():
        assert set(columns) == set(b.groups[group])
        for name, values in columns.items():
            other = b.groups[group][name]
            assert np.array_equal(values, other), (group, name)
            if values.dtype.kind != "U":
                assert values.dtype == other.dtype, (group, name)
    assert a.forces == b.forces
    assert (a.trails is None) == (b.trails is None)
    if a.trails is not None:
        _assert_trails_equal(a.trails, b.trails)


def _assert_trails_equal(a: SavedTrails, b: SavedTrails) -> None:
    assert (a.chosen, a.mode) == (b.chosen, b.mode)
    assert len(a.blocks) == len(b.blocks)
    for block, other in zip(a.blocks, b.blocks):
        assert (block.steps_ago, block.ids) == (other.steps_ago, other.ids)
        assert other.positions.dtype == np.float32
        assert np.array_equal(block.positions, other.positions)


@pytest.mark.parametrize("kind", ["full", "partial"])
@pytest.mark.parametrize("dims", DIMS)
def test_round_trip_is_exact(tmp_path, dims, kind):
    scene = make_scene(dims, kind)
    path = tmp_path / "a.pscene"
    write_scene(path, scene)
    _assert_scenes_equal(scene, read_scene(path))


@pytest.mark.parametrize("kind", ["full", "partial"])
@pytest.mark.parametrize("dims", DIMS)
def test_round_trip_with_trails_is_exact(tmp_path, dims, kind):
    scene = make_scene(dims, kind)
    scene.trails = make_trails(dims, kind)
    path = tmp_path / "a.pscene"
    write_scene(path, scene)
    _assert_scenes_equal(scene, read_scene(path))


def test_trails_without_blocks_round_trip(tmp_path):
    scene = make_scene(2)
    scene.trails = SavedTrails(chosen=[], blocks=[], mode="off")
    path = tmp_path / "a.pscene"
    write_scene(path, scene)
    _assert_scenes_equal(scene, read_scene(path))


def _trail_keys(path):
    with np.load(path, allow_pickle=False) as data:
        return {key for key in data.files if key.startswith("trails")}


def test_trail_keys_match_format(tmp_path):
    path = tmp_path / "a.pscene"
    blocks = {f"trails/{i}/{name}" for i in (0, 1) for name in ("steps_ago", "ids", "positions")}
    for kind, mode in (("full", {"trails/mode"}), ("partial", set())):
        scene = make_scene(2, kind)
        scene.trails = make_trails(2, kind)
        write_scene(path, scene)
        assert _trail_keys(path) == {"trails/count", "trails/chosen"} | mode | blocks
    write_scene(path, make_scene(2))
    assert _trail_keys(path) == set()


def test_full_precision_floats_survive(tmp_path):
    scene = make_scene(2)
    scene.groups["ball"]["mass"][0] = 1.0 / 3.0
    scene.sim_time = 0.1 + 0.2
    path = tmp_path / "a.pscene"
    write_scene(path, scene)
    loaded = read_scene(path)
    assert loaded.groups["ball"]["mass"][0] == 1.0 / 3.0
    assert loaded.sim_time == 0.1 + 0.2


def test_file_keys_match_format(tmp_path):
    path = tmp_path / "a.pscene"
    write_scene(path, make_scene(2))
    with np.load(path, allow_pickle=False) as data:
        assert "meta/format_version" in data.files
        assert "entities/order" in data.files
        assert "entities/ball/position" in data.files
        assert "forces/count" in data.files
        assert "forces/0/type" in data.files
        assert "forces/0/param/center" in data.files
        assert "forces/1/state/time" in data.files
        assert data["entities/ball/color"].dtype == np.uint8
        assert int(data["meta/format_version"]) == FORMAT_VERSION


def test_file_with_old_bvh_setting_still_loads(tmp_path):
    path = tmp_path / "a.pscene"
    scene = make_scene(2)
    write_scene(path, scene)
    with np.load(path, allow_pickle=False) as data:
        arrays = {key: data[key] for key in data.files}
    assert "meta/bvh_enabled" not in arrays
    with open(path, "wb") as handle:
        np.savez_compressed(handle, **arrays, **{"meta/bvh_enabled": np.array(False)})
    _assert_scenes_equal(scene, read_scene(path))


def test_written_path_is_exact(tmp_path):
    path = tmp_path / "a.pscene"
    write_scene(path, make_scene(2))
    assert path.exists()
    assert not (tmp_path / "a.pscene.npz").exists()


def _empty_scene(dims=2, kind="full") -> SceneData:
    return SceneData(
        kind=kind,
        dimensions=dims,
        bounds=(20.0, 9.0, 8.0)[:dims],
        sim_time=0.0,
        friction_enabled=True,
        saved_at="2026-04-11T12:28:00+02:00",
        author="",
        order=[],
        groups={},
        forces=[],
    )


def test_empty_scene_round_trips(tmp_path):
    path = tmp_path / "a.pscene"
    scene = _empty_scene()
    write_scene(path, scene)
    _assert_scenes_equal(scene, read_scene(path))


def test_partial_with_only_forces_round_trips(tmp_path):
    path = tmp_path / "a.pscene"
    scene = _empty_scene(kind="partial")
    scene.forces = [ForceRecord("Drag", {"fluid_density": 1.0, "linear": True})]
    write_scene(path, scene)
    _assert_scenes_equal(scene, read_scene(path))


def test_bool_and_vector_params_keep_types(tmp_path):
    path = tmp_path / "a.pscene"
    scene = _empty_scene()
    scene.forces = [ForceRecord("Drag", {"fluid_density": 1.0, "linear": False})]
    write_scene(path, scene)
    params = read_scene(path).forces[0].params
    assert params["linear"] is False
    assert isinstance(params["fluid_density"], float)


def test_metadata_round_trips(tmp_path):
    path = tmp_path / "a.pscene"
    write_scene(path, make_scene(2))
    loaded = read_scene(path)
    assert loaded.saved_at == "2026-04-11T12:28:00+02:00"
    assert loaded.author == "John Doe"


def test_empty_author_is_valid(tmp_path):
    path = tmp_path / "a.pscene"
    scene = make_scene(2)
    scene.author = ""
    write_scene(path, scene)
    assert read_scene(path).author == ""


def test_non_ascii_author_round_trips(tmp_path):
    path = tmp_path / "a.pscene"
    scene = make_scene(2)
    scene.author = "Żółć"
    write_scene(path, scene)
    assert read_scene(path).author == "Żółć"


def test_ensure_scene_extension():
    assert ensure_scene_extension("a") == "a.pscene"
    assert ensure_scene_extension("a.pscene") == "a.pscene"
    assert ensure_scene_extension("a.PSCENE") == "a.PSCENE"


def test_summary(tmp_path):
    path = tmp_path / "a.pscene"
    write_scene(path, make_scene(2))
    assert read_scene_summary(path) == SceneSummary("full", 2, 4, 2)


def test_summary_of_bad_file_raises(tmp_path):
    path = tmp_path / "a.pscene"
    path.write_bytes(b"nope")
    with pytest.raises(SceneFileError):
        read_scene_summary(path)


def _rewrite(path, mutate):
    with np.load(path, allow_pickle=False) as data:
        arrays = {k: data[k] for k in data.files}
    mutate(arrays)
    with open(path, "wb") as handle:
        np.savez(handle, **arrays)


def _set(key, value):
    def mutate(arrays):
        arrays[key] = value

    return mutate


def _drop(key):
    def mutate(arrays):
        del arrays[key]

    return mutate


MUTATIONS = {
    "missing_saved_at": _drop("meta/saved_at"),
    "missing_author": _drop("meta/author"),
    "bad_saved_at": _set("meta/saved_at", np.array("yesterday")),
    "naive_saved_at": _set("meta/saved_at", np.array("2026-04-11T12:28:00")),
    "numeric_author": _set("meta/author", np.array(5)),
    "newer_version": _set("meta/format_version", np.array(FORMAT_VERSION + 1)),
    "missing_kind": _drop("meta/kind"),
    "bad_kind": _set("meta/kind", np.array("other")),
    "dimension_bounds_mismatch": _set("meta/bounds", np.array([1.0, 2.0, 3.0])),
    "non_positive_bounds": _set("meta/bounds", np.array([1.0, -2.0])),
    "pickled_array": _set("entities/ball/mass", np.array([{"a": 1}, None], dtype=object)),
    "column_length_mismatch": _set("entities/ball/mass", np.array([1.0])),
    "wrong_position_width": _set("entities/ball/position", np.zeros((2, 3))),
    "wrong_color_shape": _set("entities/ball/color", np.zeros((2, 4), dtype=np.uint8)),
    "wrong_color_type": _set("entities/ball/color", np.zeros((2, 3))),
    "order_missing_id": _set("entities/order", np.array(["ball0002", "rect0001", "ball0001"])),
    "duplicate_id": _set("entities/ball/id", np.array(["ball0001", "ball0001"])),
    "missing_column": _drop("entities/ball/mass"),
    "unknown_column": _set("entities/ball/extra", np.array([1.0, 2.0])),
    "unknown_group": _set("entities/blob/id", np.array(["x"])),
    "force_count_too_high": _set("forces/count", np.array(3)),
    "string_param": _set("forces/0/param/strength", np.array("hello")),
    "numeric_ids": _set("entities/ball/id", np.array([1, 2])),
    "text_mass": _set("entities/ball/mass", np.array(["a", "b"])),
}


@pytest.mark.parametrize("mutation", sorted(MUTATIONS))
def test_bad_files_raise_scene_file_error(tmp_path, mutation):
    path = tmp_path / "a.pscene"
    write_scene(path, make_scene(2))
    _rewrite(path, MUTATIONS[mutation])
    with pytest.raises(SceneFileError):
        read_scene(path)


def _trail_positions(change):
    def mutate(arrays):
        arrays["trails/0/positions"] = change(arrays["trails/0/positions"])

    return mutate


def _with_value(value):
    def change(positions):
        positions[1, 0, 1] = value
        return positions

    return change


def _negative_count_without_blocks(arrays):
    for key in [key for key in arrays if key.startswith(("trails/0/", "trails/1/"))]:
        del arrays[key]
    arrays["trails/count"] = np.array(-1)


# Each one is applied to a scene with the trails of ``make_trails``
TRAIL_MUTATIONS = {
    "missing_count": _drop("trails/count"),
    "missing_chosen": _drop("trails/chosen"),
    "missing_steps_ago": _drop("trails/0/steps_ago"),
    "missing_ids": _drop("trails/0/ids"),
    "missing_positions": _drop("trails/1/positions"),
    "unknown_key": _set("trails/extra", np.array(1)),
    "unknown_block_key": _set("trails/0/extra", np.array(1)),
    "block_beyond_count": _set("trails/count", np.array(1)),
    "count_too_high": _set("trails/count", np.array(3)),
    "huge_count": _set("trails/count", np.array(2**62)),
    "negative_count": _set("trails/count", np.array(-1)),
    "negative_count_without_blocks": _negative_count_without_blocks,
    "float_count": _set("trails/count", np.array(2.0)),
    "list_count": _set("trails/count", np.array([2])),
    "numeric_chosen": _set("trails/chosen", np.array([1, 2])),
    "scalar_chosen": _set("trails/chosen", np.array("ball0001")),
    "numeric_mode": _set("trails/mode", np.array(1)),
    "float_steps_ago": _set("trails/0/steps_ago", np.array(7.0)),
    "list_steps_ago": _set("trails/0/steps_ago", np.array([7])),
    "numeric_block_ids": _set("trails/0/ids", np.array([1, 2])),
    "scalar_block_ids": _set("trails/1/ids", np.array("ball0001")),
    "double_positions": _trail_positions(lambda p: p.astype(np.float64)),
    "one_row": _trail_positions(lambda p: p[:1]),
    "fewer_balls_than_ids": _trail_positions(lambda p: p[:, :1]),
    "other_dimensions": _trail_positions(lambda p: np.concatenate([p, p[..., :1]], axis=2)),
    "flat_positions": _trail_positions(lambda p: p[..., 0]),
    "nan_position": _trail_positions(_with_value(np.nan)),
    "infinite_position": _trail_positions(_with_value(np.inf)),
    "repeated_id": _set("trails/0/ids", np.array(["ball0001", "ball0001"])),
    "unknown_ball": _set("trails/0/ids", np.array(["ball0001", "ball0003"])),
    "trail_of_an_obstacle": _set("trails/0/ids", np.array(["ball0001", "rect0001"])),
    "unknown_chosen": _set("trails/chosen", np.array(["ball0003"])),
    "chosen_obstacle": _set("trails/chosen", np.array(["ball0001", "circ0001"])),
    "ends_after_the_save": _set("trails/0/steps_ago", np.array(3)),
    "began_too_long_ago": _set("trails/0/steps_ago", np.array(2**53 + 1)),
    "began_as_long_ago_as_possible": _set("trails/0/steps_ago", np.array(2**63 - 1)),
    "unknown_mode": _set("trails/mode", np.array("some")),
    "missing_mode": _drop("trails/mode"),
}


def _write_with_trails(path, kind="full"):
    scene = make_scene(2, kind)
    scene.trails = make_trails(2, kind)
    write_scene(path, scene)


@pytest.mark.parametrize("mutation", sorted(TRAIL_MUTATIONS))
def test_bad_trails_raise_scene_file_error(tmp_path, mutation):
    path = tmp_path / "a.pscene"
    _write_with_trails(path)
    _rewrite(path, lambda arrays: None)
    assert read_scene(path).trails is not None
    _rewrite(path, TRAIL_MUTATIONS[mutation])
    with pytest.raises(SceneFileError):
        read_scene(path)


def test_partial_scene_with_a_trails_mode_raises(tmp_path):
    path = tmp_path / "a.pscene"
    _write_with_trails(path, "partial")
    _rewrite(path, _set("trails/mode", np.array("all")))
    with pytest.raises(SceneFileError):
        read_scene(path)


def test_trail_that_ends_at_the_save_is_valid(tmp_path):
    path = tmp_path / "a.pscene"
    _write_with_trails(path)
    _rewrite(path, _set("trails/0/steps_ago", np.array(4)))
    assert read_scene(path).trails.blocks[0].steps_ago == 4


def test_the_longest_time_can_be_saved_again(tmp_path):
    path = tmp_path / "a.pscene"
    scene = make_scene(2)
    scene.trails = make_trails(2)
    for steps_ago in (2**53, 2**53 + 1):
        scene.trails.blocks[0].steps_ago = steps_ago
        write_scene(path, scene)
        assert read_scene(path).trails.blocks[0].steps_ago == 2**53


def _huge_array() -> bytes:
    """A header that claims 2**45 rows, without the rows."""
    content = io.BytesIO()
    header = {"descr": "<f4", "fortran_order": False, "shape": (2**45,)}
    np.lib.format.write_array_header_1_0(content, header)
    return content.getvalue()


def _impossible_array() -> bytes:
    """A header with more rows than NumPy can count."""
    return _huge_array().replace(str(2**45).encode(), str(2**70).encode())


DAMAGED_CONTENTS = {
    "not_an_array": lambda: b"1",
    "huge": _huge_array,
    "impossible": _impossible_array,
}


def _replace_entry(path, key, content):
    with zipfile.ZipFile(path) as archive:
        entries = {name: archive.read(name) for name in archive.namelist()}
    assert f"{key}.npy" in entries
    entries[f"{key}.npy"] = content
    with zipfile.ZipFile(path, "w") as archive:
        for name, data in entries.items():
            archive.writestr(name, data)


with_damaged_contents = pytest.mark.parametrize("content", sorted(DAMAGED_CONTENTS))


@with_damaged_contents
@pytest.mark.parametrize(
    "key",
    [
        "trails/count",
        "trails/chosen",
        "trails/0/positions",
        "meta/format_version",
        "meta/author",
        "entities/order",
        "entities/ball/id",
        "entities/ball/position",
        "forces/0/param/center",
    ],
)
def test_damaged_entries_raise_scene_file_error(tmp_path, key, content):
    path = tmp_path / "a.pscene"
    _write_with_trails(path)
    _replace_entry(path, key, DAMAGED_CONTENTS[content]())
    with pytest.raises(SceneFileError, match="isn't a valid scene file"):
        read_scene(path)


@with_damaged_contents
@pytest.mark.parametrize("key", ["meta/format_version", "entities/order", "forces/count"])
def test_summary_with_damaged_entries_raises_scene_file_error(tmp_path, key, content):
    path = tmp_path / "a.pscene"
    write_scene(path, make_scene(2))
    _replace_entry(path, key, DAMAGED_CONTENTS[content]())
    with pytest.raises(SceneFileError, match="isn't a valid scene file"):
        read_scene_summary(path)


@pytest.mark.parametrize("read", [read_scene, read_scene_summary])
def test_damaged_array_instead_of_an_archive_raises(tmp_path, read):
    path = tmp_path / "a.pscene"
    for content in (_huge_array(), _impossible_array()):
        path.write_bytes(content)
        with pytest.raises(SceneFileError):
            read(path)


@pytest.mark.parametrize("read", [read_scene, read_scene_summary])
@pytest.mark.parametrize(
    "key, value", [("meta/format_version", np.array(np.inf)), ("entities/order", np.array("a"))]
)
def test_wrong_numbers_and_shapes_raise_scene_file_error(tmp_path, read, key, value):
    path = tmp_path / "a.pscene"
    write_scene(path, make_scene(2))
    _rewrite(path, _set(key, value))
    with pytest.raises(SceneFileError):
        read(path)


def test_not_a_zip_raises(tmp_path):
    path = tmp_path / "a.pscene"
    path.write_bytes(b"this is not a scene")
    with pytest.raises(SceneFileError):
        read_scene(path)


def test_truncated_file_raises(tmp_path):
    path = tmp_path / "a.pscene"
    write_scene(path, make_scene(2))
    path.write_bytes(path.read_bytes()[:100])
    with pytest.raises(SceneFileError):
        read_scene(path)


def test_missing_file_raises(tmp_path):
    with pytest.raises(SceneFileError):
        read_scene(tmp_path / "missing.pscene")


def test_newer_version_message_is_clear(tmp_path):
    path = tmp_path / "a.pscene"
    write_scene(path, make_scene(2))
    _rewrite(path, MUTATIONS["newer_version"])
    with pytest.raises(SceneFileError, match="newer"):
        read_scene(path)


def test_failed_save_keeps_existing_file(tmp_path, monkeypatch):
    path = tmp_path / "a.pscene"
    write_scene(path, make_scene(2))
    before = path.read_bytes()

    def boom(*_args, **_kwargs):
        raise OSError("disk trouble")

    monkeypatch.setattr(codec.os, "replace", boom)
    with pytest.raises(SceneFileError):
        write_scene(path, make_scene(3))
    assert path.read_bytes() == before
    assert [p.name for p in tmp_path.iterdir()] == ["a.pscene"]


def test_save_to_missing_folder_raises_scene_file_error(tmp_path):
    with pytest.raises(SceneFileError):
        write_scene(tmp_path / "nope" / "a.pscene", make_scene(2))


def test_object_arrays_are_refused_on_write(tmp_path):
    scene = make_scene(2)
    scene.groups["ball"]["mass"] = np.array([{}, None], dtype=object)
    with pytest.raises(SceneFileError):
        write_scene(tmp_path / "a.pscene", scene)
    assert not list(tmp_path.iterdir())


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX modes")
def test_saved_file_is_not_owner_only(tmp_path):
    path = tmp_path / "a.pscene"
    write_scene(path, make_scene(2))
    assert stat.S_IMODE(os.stat(path).st_mode) == 0o644


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX modes")
def test_overwrite_keeps_existing_mode(tmp_path):
    path = tmp_path / "a.pscene"
    write_scene(path, make_scene(2))
    os.chmod(path, 0o600)
    write_scene(path, make_scene(2))
    assert stat.S_IMODE(os.stat(path).st_mode) == 0o600
