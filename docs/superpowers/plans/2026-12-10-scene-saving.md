# Scene Saving Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Save full scenes and hand-picked partial scenes to `.pscene` files, and load them (full replaces, partial merges), in 2D and 3D.

**Architecture:** A Kivy-free `physics_sim/scene/` package owns the data model, force records, file codec, selection state and selection geometry. A new engine mixin converts between engine arrays and `SceneData`. A `SceneController` in `physics_sim/simulation/` connects the engine, the panels and the dialogs, so `Simulator` only routes events to it.

**Tech Stack:** Python 3.13, NumPy 2.3 (`.npz`), Kivy 2.3, pytest, uv.

**Spec:** `docs/superpowers/specs/2026-12-10-scene-saving-design.md`

## Global Constraints

- Run everything with uv. Tests: `uv run --extra dev python -m pytest ...`.
- Baseline before this work: 171 tests pass with `--ignore=tests/test_main_runs.py --ignore=tests/test_performance.py`.
- No new dependencies. `pyproject.toml` and `uv.lock` must not change.
- File extension `.pscene`; `format_version` starts at 1.
- Files are read with `np.load(..., allow_pickle=False)`. No pickle anywhere, and no JSON in the file format.
- `physics_sim.scene` and the engine must import without Kivy.
- `get_inventory_data()` must not change.
- A failed load or save leaves the current scene and any existing file untouched.
- UI tests drive `Simulator` in a subprocess, following `tests/test_3d_support.py:879-948`.
- End every commit message with `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`.
- Work on branch `scene-saving`, never on `main`.

## Review Focus

Each line has a pinning test in the task named.

1. **Typing in a file dialog:** `G`, `F`, `A` and `Space` must type text, not fire shortcuts, and `Esc` must close the dialog, not quit. `_any_text_input_focused` walks only `root_widget`, so it can't see a popup. (Task 9)
2. **A save that fails during selection** (for example an unwritable folder): the editor stays open with the selection intact, and an error is shown. (Task 9)
3. **Full load while the Entity Editor holds an entity from the old engine:** the editor is cleared, so a later Save can't write stale data. (Task 10)
4. **Merging the same file twice:** every entity's second copy gets a new ID, with no crash and no lost entities. (Task 4)
5. **An active force type that isn't in `get_supported_forces()`:** the save fails clearly instead of writing a file that can't be loaded. (Task 3)

---

## File Structure

**Create**

| File | Responsibility |
|---|---|
| `physics_sim/scene/__init__.py` | Public exports |
| `physics_sim/scene/model.py` | `SceneData`, `ForceRecord`, `ImportReport`, `SceneSummary`, `SceneFileError`, constants |
| `physics_sim/scene/forces.py` | Force to and from `ForceRecord` |
| `physics_sim/scene/codec.py` | `.pscene` reading, writing, validation |
| `physics_sim/scene/selection.py` | `SceneSelection` |
| `physics_sim/scene/geometry.py` | Circle test and hit testing |
| `physics_sim/engines/numpy_engine/scene_io_mixin.py` | `export_scene`, `import_scene`, `get_scene_inventory_data` |
| `physics_sim/ui/control_panel/scene_controls.py` | The three Scene buttons |
| `physics_sim/ui/control_panel/scene_selection_panel.py` | Selection controls for the bottom-left panel |
| `physics_sim/ui/scene_file_dialog.py` | Save and load popup |
| `physics_sim/simulation/scene_controller.py` | Editor lifecycle, save and load flows, key handling |
| `tests/scene_fixtures.py`, `tests/scene_ui_support.py` | Shared test helpers |

**Modify:** `core/force.py`, `forces/explosion_impulse.py`, `engines/numpy_engine/engine.py`, `rendering/kivy_renderer.py`, `rendering/_shape_renderer_mixin.py`, `ui/sections/viewport_section.py`, `ui/sections/inventory_panel_section.py`, `ui/sections/force_manager_section.py`, `ui/sections/control_panel_section.py`, `ui/control_panel/__init__.py`, `ui/control_panel/display_controls.py`, `ui/control_panel/placement_controls.py`, `simulation/simulator.py`, `docs/UI.md`, `.gitignore`.

---

### Task 1: Scene model and force records

**Files:**
- Create: `physics_sim/scene/__init__.py`, `physics_sim/scene/model.py`, `physics_sim/scene/forces.py`
- Modify: `physics_sim/core/force.py`, `physics_sim/forces/explosion_impulse.py`, `.gitignore`
- Test: `tests/test_scene_forces.py`

**Interfaces:**
- Produces, in `model.py`:
  - `SCENE_EXTENSION = ".pscene"`, `FORMAT_VERSION = 1`
  - `class SceneFileError(Exception)`
  - `@dataclass ForceRecord: type: str; params: dict[str, bool | int | float | list[float]]; state: dict[str, float]`
  - `@dataclass SceneData: kind: str; dimensions: int; bounds: tuple[float, ...]; sim_time: float; friction_enabled: bool; bvh_enabled: bool; order: list[str]; groups: dict[str, dict[str, np.ndarray]]; forces: list[ForceRecord]`
  - `@dataclass ImportReport: added: int = 0; skipped_out_of_bounds: int = 0; ids_reassigned: int = 0; forces_added: list[str]; forces_replaced: list[str]` (lists default empty)
  - `@dataclass SceneSummary: kind: str; dimensions: int; entity_count: int; force_count: int`
  - `GROUP_COLUMNS`, mapping group to column names:
    - `"ball"`: `id, position, velocity, radius, mass, restitution, drag, friction, rotation_enabled, angular_velocity, orientation, color`
    - `"rect"`: `id, position, width, height, depth, friction, color` (`depth` in 3D only)
    - `"circle"`: `id, position, radius, friction, color`
- Produces, in `forces.py`:
  - `force_to_record(force: Force) -> ForceRecord`, raising `ValueError` for a type not in `get_supported_forces()`
  - `force_from_record(record: ForceRecord, dimensions: int) -> Force`, raising `SceneFileError`
- Produces, on `Force`: `get_runtime_state(self) -> dict[str, float]` (default `{}`) and `set_runtime_state(self, state: dict[str, float]) -> None` (default no-op)

- [ ] **Step 1: Create the branch and ignore prototype files**

```bash
git switch -c scene-saving
printf '\n# Brainstorming mockups\n.superpowers/\n' >> .gitignore
git add .gitignore docs/superpowers
git commit -m "docs: add scene saving design and plan"
```

- [ ] **Step 2: Write failing tests in `tests/test_scene_forces.py`**

Parametrize over all 8 forces and `dims in (2, 3)`, using these non-default parameters. `center` has `dims` components; `acceleration` is `[1.5, -2.5]` or `[1.5, 0.5, -2.5]`.

| Force | Parameters |
|---|---|
| `CentralGravityForce` | `center, center_mass=3.25, gravitational_constant=1.75` |
| `LinearGravityForce` | `acceleration` |
| `DragForce` | `fluid_density=0.75, linear=False` |
| `VortexForce` | `center, axis=[0.0, 1.0, 0.0], strength=7.5, falloff=1.25` |
| `WireConstraintPBDForce` | `center, radius=2.25` |
| `SpringTetherPBDForce` | `center, spring_k=9.5, rest_length=1.25` |
| `ExplosionImpulseForce` | `center, peak_impulse=33.0, duration=1.5, falloff=0.75` |
| `PairwiseDistancePBDForce` | `rest_length=1.25, max_distance=2.75` |

```python
def test_force_round_trip_preserves_parameters(force, dims):
    rebuilt = force_from_record(force_to_record(force), dims)
    assert type(rebuilt) is type(force)
    assert settable_values(rebuilt) == settable_values(force)  # exact equality

def test_explosion_elapsed_time_survives():
    # step apply_force with dt=0.25 twice, then round-trip
    assert rebuilt.get_runtime_state() == {"time": 0.5}

def test_unknown_force_type_rejected():            # SceneFileError
def test_missing_parameter_rejected():             # params lacks one name -> SceneFileError
def test_extra_parameter_rejected():               # unknown name -> SceneFileError
def test_non_finite_parameter_rejected():          # fluid_density=nan -> SceneFileError
def test_center_of_wrong_dimension_rejected():     # 3-vector center, dimensions=2 -> SceneFileError
def test_negative_explosion_time_rejected():       # state {"time": -1.0} -> SceneFileError
def test_unsupported_force_cannot_be_recorded():   # local Force subclass -> ValueError

def test_scene_package_imports_without_kivy():
    # subprocess: import physics_sim.scene, physics_sim.engines
    # then assert "kivy" not in sys.modules
```

- [ ] **Step 3: Run the tests and confirm they fail**

Run: `uv run --extra dev python -m pytest tests/test_scene_forces.py -v`
Expected: collection error, `No module named 'physics_sim.scene'`.

- [ ] **Step 4: Implement**

- `force_to_record` reads the current values from `get_settable_parameters()[name]["default"]` and converts them to plain Python values.
- `force_from_record` resolves the type from `{cls.get_name(): cls for cls in get_supported_forces()}`, creates it with no arguments, and requires the parameter names to equal `get_settable_parameters()`'s names exactly.
- It then calls `update_parameters` (`False` fails the load), `set_runtime_state` and `validate_for_dimensions`. `ValueError` or `TypeError` becomes `SceneFileError`.
- `ExplosionImpulseForce` returns `{"time": self._time}`. Its setter requires a finite value `>= 0`, otherwise it raises `ValueError`.

- [ ] **Step 5: Run the tests and confirm they pass**

Run: `uv run --extra dev python -m pytest tests/test_scene_forces.py -v`
Expected: all pass.

- [ ] **Step 6: Commit**

`git commit -am` plus new files, message `feat(scene): add scene model and force records`.

---

### Task 2: File codec

**Files:**
- Create: `physics_sim/scene/codec.py`, `tests/scene_fixtures.py`
- Test: `tests/test_scene_codec.py`

**Interfaces:**
- Consumes: Task 1 `model.py`.
- Produces:
  - `write_scene(path: str | Path, scene: SceneData) -> None`, raising `SceneFileError`
  - `read_scene(path: str | Path) -> SceneData`, raising `SceneFileError`
  - `read_scene_summary(path: str | Path) -> SceneSummary`, raising `SceneFileError`
  - `ensure_scene_extension(path: str) -> str`
- Produces, in `tests/scene_fixtures.py`: `make_scene(dims: int, kind: str = "full") -> SceneData`, with 2 balls, 1 rect, 1 circle, plus a `Vortex` and an `Explosion`, all with distinct values.

**File keys** (spec table): `meta/format_version`, `meta/kind`, `meta/dimensions`, `meta/bounds`, `meta/sim_time`, `meta/friction_enabled`, `meta/bvh_enabled`, `entities/order`, `entities/<group>/<column>`, `forces/count`, `forces/<i>/type`, `forces/<i>/param/<name>`, `forces/<i>/state/<name>`. Empty groups are omitted.

- [ ] **Step 1: Write failing tests**

```python
def test_round_trip_is_exact(tmp_path, dims):            # dims in (2, 3)
    # every meta field, order, every column (np.array_equal, same dtype), every ForceRecord
def test_file_keys_match_format(tmp_path):
    # np.load(...).files contains "meta/format_version", "entities/ball/position",
    # "forces/0/param/center"; color dtype is uint8
def test_written_path_is_exact(tmp_path):                # "a.pscene" exists, "a.pscene.npz" does not
def test_empty_scene_round_trips(tmp_path):              # no entities, no forces
def test_partial_with_only_forces_round_trips(tmp_path):
def test_ensure_scene_extension():
    assert ensure_scene_extension("a") == "a.pscene"
    assert ensure_scene_extension("a.pscene") == "a.pscene"
    assert ensure_scene_extension("a.PSCENE") == "a.PSCENE"
def test_summary(tmp_path):
    assert read_scene_summary(p) == SceneSummary("full", 2, 4, 2)

@pytest.mark.parametrize("mutation", [
    "not_a_zip", "truncated", "newer_version", "missing_kind", "bad_kind",
    "dimension_bounds_mismatch", "non_positive_bounds", "pickled_array",
    "column_length_mismatch", "wrong_position_width", "wrong_color_shape",
    "order_missing_id", "duplicate_id", "force_count_too_high", "string_param",
])
def test_bad_files_raise_scene_file_error(tmp_path, mutation): ...

def test_newer_version_message_is_clear(tmp_path):       # message contains "newer"
def test_failed_save_keeps_existing_file(tmp_path, monkeypatch):
    # monkeypatch os.replace to raise OSError; bytes unchanged, no *.tmp left, SceneFileError raised
def test_save_to_missing_folder_raises_scene_file_error(tmp_path):
def test_saved_file_is_not_owner_only(tmp_path):         # new file mode is 0o644, on POSIX
```

- [ ] **Step 2: Run the tests and confirm they fail**

Run: `uv run --extra dev python -m pytest tests/test_scene_codec.py -v`
Expected: collection error, `No module named 'physics_sim.scene.codec'`.

- [ ] **Step 3: Implement**

- Write through `tempfile.mkstemp(dir=parent, suffix=".tmp")`, call `np.savez_compressed` on the open file object (this prevents `.npz` being appended), flush and `fsync`, set the mode, then `os.replace`. Remove the temp file on any failure.
- Mode: the existing file's mode when overwriting, otherwise `0o644`.
- Refuse to write any array whose `dtype.hasobject` is true.
- On read, catch `OSError`, `ValueError`, `KeyError`, `EOFError`, `zipfile.BadZipFile` and `zlib.error`, and re-raise as `SceneFileError`.
- Validate `kind`, version (`> FORMAT_VERSION` fails), `validate_bounds`, column names against `GROUP_COLUMNS`, equal column lengths, shapes against `dimensions`, unique ids, and `order` being a permutation of all ids. Force parameter values must have dtype kind `b`, `i`, `u` or `f`.
- `read_scene_summary` reads only `meta/*`, `entities/order` and `forces/count`.

- [ ] **Step 4: Run the tests and confirm they pass**

Run: `uv run --extra dev python -m pytest tests/test_scene_codec.py -v`
Expected: all pass.

- [ ] **Step 5: Commit**

Message: `feat(scene): add pscene file codec`.

---

### Task 3: Engine export and replace

**Files:**
- Create: `physics_sim/engines/numpy_engine/scene_io_mixin.py`
- Modify: `physics_sim/engines/numpy_engine/engine.py` (add `SceneIOMixin` before `PhysicsEngine` in the bases)
- Test: `tests/test_scene_engine.py`

**Interfaces:**
- Consumes: Tasks 1 and 2.
- Produces, on `NumpyPhysicsEngine`:
  - `export_scene(self, *, entity_ids: Iterable[str] | None = None, forces: Iterable[Force] | None = None, kind: str = "full", sim_time: float = 0.0) -> SceneData`. `None` means everything; an empty iterable means none.
  - `import_scene(self, scene: SceneData, mode: str) -> ImportReport`, where `mode` is `"replace"` or `"merge"`. This task implements `"replace"`, which raises `ValueError` unless `scene.bounds == self.bounds`. Task 10 creates a fresh engine with the file's bounds before calling it.
  - `get_scene_inventory_data(self) -> list[dict]`, one dict per entity in engine order: `id`, `type`, `position`, plus `mass`, `radius`, `velocity` for balls; `width`, `height`, `depth` for rectangles; `radius` for circle obstacles.

- [ ] **Step 1: Write failing tests**

```python
def test_full_round_trip_restores_every_field(tmp_path, dims):
    # world with ball (rotation on, non-default values), rect, circle obstacle.
    # export -> write -> read -> import into a fresh engine.
    # Compare get_render_data(), get_inventory_data(), get_entity_for_editing() per id: exact.
def test_order_preserved_after_removal(dims):
    # add a, b, c, d; remove b (d swaps into its slot); scene.order == ["a", "d", "c"]
def test_loaded_copy_steps_identically(tmp_path, dims):
    # 12 balls + obstacles + LinearGravity, Drag, PairwiseDistancePBD; step 30 times;
    # save/load; step both copies 60 more; positions and velocities exactly equal
def test_finished_explosion_does_not_refire(tmp_path, dims):
    # run past duration, save/load, step: velocities match the original exactly
def test_running_explosion_continues(tmp_path, dims):
def test_partial_export_contains_only_selected(dims):
def test_empty_selections_export_nothing(dims):
def test_export_records_engine_settings(dims):          # friction_enabled, bvh_enabled, sim_time
def test_export_unknown_entity_raises_value_error(dims):
def test_export_foreign_force_raises_value_error(dims): # force object not in the engine
def test_unsupported_active_force_fails_export(dims):   # Review Focus 5: custom Force -> ValueError
def test_replace_with_other_bounds_raises(dims):
@pytest.mark.parametrize("corrupt", ["negative_radius", "nan_position", "zero_mass"])
def test_invalid_scene_leaves_engine_unchanged(dims, corrupt):
    # engine has entities and forces; import raises; render data and forces unchanged
def test_scene_inventory_includes_obstacles(dims):      # 3 entries; get_inventory_data() still 1
```

- [ ] **Step 2: Run the tests and confirm they fail**

Run: `uv run --extra dev python -m pytest tests/test_scene_engine.py -v`
Expected: FAIL, `AttributeError` on `export_scene`.

- [ ] **Step 3: Implement**

- Export slices arrays by type with boolean masks. Colors pass through `sanitize_color` into `uint8` N×3 arrays. Records are made before anything is returned, so an unsupported force fails with no side effects.
- Import builds the entity objects (`Ball`, `RectangleObstacle`, `CircleObstacle`) in `scene.order`, runs `_validate_entity_for_engine` on each, and builds all forces with `force_from_record`. **Only then** does it change the engine: `clear()`, `clear_forces()`, `add_entity`, `add_force`.
- `SceneFileError` and `ValueError` from validation propagate.

- [ ] **Step 4: Run the tests and confirm they pass**

Run: `uv run --extra dev python -m pytest tests/test_scene_engine.py -v`
Expected: all pass.

- [ ] **Step 5: Commit**

Message: `feat(engine): export scenes and import in replace mode`.

---

### Task 4: Engine merge

**Files:**
- Modify: `physics_sim/engines/numpy_engine/scene_io_mixin.py`
- Test: `tests/test_scene_merge.py`

**Interfaces:**
- Consumes: Task 3.
- Produces: `import_scene(scene, "merge")`, returning a filled `ImportReport`.

- [ ] **Step 1: Write failing tests**

```python
def test_merge_adds_to_existing_entities(dims):       # report.added == count; old entities unchanged
def test_id_clash_gets_new_id(dims):                  # report.ids_reassigned == 1; other values equal
def test_merging_same_scene_twice(dims):              # Review Focus 4: count doubles, ids unique
def test_out_of_bounds_center_skipped(dims):          # report.skipped_out_of_bounds == 1
def test_center_exactly_on_boundary_is_kept(dims):    # coordinate == bound stays in
def test_unique_force_replaced_in_place(dims):
    # engine [Gravity, Vortex A, Drag] + file Vortex B -> [Gravity, Vortex B, Drag]
    # report.forces_replaced == ["Vortex"]
def test_explosion_is_added_not_replaced(dims):       # report.forces_added == ["Explosion"]
def test_new_unique_force_is_added(dims):
def test_dimension_mismatch_raises_value_error():     # 3D scene into 2D; message contains "3D" and "2D"
def test_invalid_force_leaves_engine_unchanged(dims):
def test_empty_partial_scene_changes_nothing(dims):   # report.added == 0
```

- [ ] **Step 2: Run the tests and confirm they fail**

Run: `uv run --extra dev python -m pytest tests/test_scene_merge.py -v`
Expected: FAIL, `ValueError` for unsupported mode.

- [ ] **Step 3: Implement**

Build and validate everything first, as in Task 3. In-bounds means `0 <= position[k] <= bounds[k]` for every axis. New IDs use `uuid.uuid4().hex[:8]`, checked against existing and incoming IDs. Keep scene order among added entities. A unique force (`is_unique()`) replaces the first existing force of its class at the same list index.

- [ ] **Step 4: Run the tests and confirm they pass**

Run: `uv run --extra dev python -m pytest tests/test_scene_merge.py tests/test_scene_engine.py -v`
Expected: all pass.

- [ ] **Step 5: Commit**

Message: `feat(engine): merge partial scenes`.

---

### Task 5: Selection and geometry

**Files:**
- Create: `physics_sim/scene/selection.py`, `physics_sim/scene/geometry.py`
- Test: `tests/test_scene_selection.py`

**Interfaces:**
- Produces, in `selection.py`, class `SceneSelection`:
  - Properties: `entity_ids -> frozenset[str]`, `forces -> list[Force]`, `entity_count -> int`, `force_count -> int`, `is_empty -> bool`
  - `toggle_entity(entity_id: str) -> None`, `add_entities(entity_ids: Iterable[str]) -> None`
  - `toggle_force_type(name: str, active_forces: Iterable[Force]) -> None`: if any instance of that `get_name()` is selected, removes all of them; otherwise adds all active instances
  - `is_force_type_selected(name: str) -> bool`
  - `select_all(entity_ids: Iterable[str], forces: Iterable[Force]) -> None`, `clear() -> None`
- Produces, in `geometry.py`:
  - `CLICK_MAX_PX = 6.0`, `MIN_HIT_PX = 7.0`
  - `is_click(radius_px: float) -> bool`: true when `radius_px < CLICK_MAX_PX`
  - `entities_in_circle(points: Iterable[tuple[str, float, float]], cx: float, cy: float, radius: float) -> list[str]`: inclusive of the edge
  - `hit_test_2d(x: float, y: float, render_data: list[dict], min_radius: float) -> str | None`
  - `hit_test_3d(sx: float, sy: float, render_data: list[dict], project: Callable[[float, float, float], tuple[float, float, float, float]], scale: float) -> str | None`

- [ ] **Step 1: Write failing tests**

```python
def test_toggle_entity_adds_then_removes():
def test_force_row_selects_all_instances():      # 2 Explosions + Drag -> force_count == 2
def test_force_row_toggle_removes_all_instances():
def test_forces_compared_by_identity():          # two equal-valued instances counted separately
def test_center_on_edge_counts_as_inside():
def test_center_outside_is_excluded_even_if_body_overlaps():
def test_movement_under_threshold_is_click():    # is_click(5.9) True, is_click(6.0) False
def test_rectangle_corner_is_hit_2d():           # far from center, inside the shape
def test_empty_space_misses_2d():
def test_tiny_ball_clickable_with_min_radius():
def test_ball_on_top_of_obstacle_wins_2d():      # overlap: smallest shape wins, even if farther from center
def test_nearest_to_camera_wins_3d():            # fake project; smaller z_cam wins
def test_small_entity_has_min_pixel_hit_3d():
```

- [ ] **Step 2: Run the tests and confirm they fail**

Run: `uv run --extra dev python -m pytest tests/test_scene_selection.py -v`
Expected: collection error for the missing modules.

- [ ] **Step 3: Implement**

2D overlaps: pick the smallest area, then the nearest center. This keeps a ball pickable when it sits on a large obstacle. 3D: reuse the body-size rules from `EntitySelector.select_entity_screen_3d` (projected radius, or half-diagonal for boxes), with `max(body_px, MIN_HIT_PX)`, sorted by `(z_cam, dist_px)`.

- [ ] **Step 4: Run the tests and confirm they pass**

Run: `uv run --extra dev python -m pytest tests/test_scene_selection.py -v`
Expected: all pass.

- [ ] **Step 5: Commit**

Message: `feat(scene): add selection state and geometry`.

---

### Task 6: Renderer highlights and viewport gesture

**Files:**
- Create: `tests/scene_ui_support.py`
- Modify: `physics_sim/rendering/_shape_renderer_mixin.py`, `physics_sim/rendering/kivy_renderer.py`, `physics_sim/ui/sections/viewport_section.py`, `physics_sim/simulation/simulator.py:351`
- Test: `tests/test_scene_viewport.py`

**Interfaces:**
- Consumes: Task 5 `is_click`.
- Produces, in `tests/scene_ui_support.py`: `run_ui_script(script: str) -> None`, which runs the script in a subprocess as in `tests/test_3d_support.py:943-948`, with a 60 s timeout, and asserts return code 0. The module also exports `PRELUDE`, a script string defining `FakeTouch(x, y, button="left")` with `pos`, `x`, `y`, `button`, `grab(w)`, `ungrab(w)`.
- Produces, on `KivyRenderer`:
  - `selected_entity_ids: set[str]`, replacing `selected_entity_id`
  - `entity_screen_positions(render_data: list[dict]) -> list[tuple[str, float, float]]`
  - `set_selecting(active: bool) -> None`: highlight border
  - `show_selection_circle(cx: float, cy: float, radius: float) -> None`, `clear_selection_circle() -> None`
- Produces, on `ViewportSection`:
  - `selection_mode: bool`, default `False`
  - Callbacks: `on_selection_click(x, y)`, `on_selection_circle(cx, cy, radius)`, `on_selection_preview(cx, cy, radius) -> int`
  - `show_message(text: str, is_error: bool = False) -> None`: visible for `MESSAGE_SECONDS = 4.0`
  - `set_hint(text: str) -> None`: empty text hides it
  - `circle_count_label.text`: `+N` during a drag

- [ ] **Step 1: Write failing UI tests, using `run_ui_script`**

```python
def test_selected_set_highlights_every_entity():      # 2D slot outline colors for 2 of 3; then 3D renders
def test_screen_positions_match_projection(dims):     # physics_to_screen_* in 2D, project_3d in 3D
def test_short_press_is_click():                      # down, 3 px move, up -> click callback only
def test_drag_is_circle():                            # 50 px -> circle callback with radius == 50
def test_preview_updates_circle_and_count():          # on_selection_preview returning 4 -> label "+4"
def test_circle_clears_on_release():                  # overlay group empty
def test_normal_mode_still_uses_on_click():           # selection_mode False -> on_click, no gesture
def test_right_button_still_orbits_in_selection_3d(): # camera azimuth changes; no selection callback
def test_message_can_be_shown_and_replaced():
```

- [ ] **Step 2: Run the tests and confirm they fail**

Run: `uv run --extra dev python -m pytest tests/test_scene_viewport.py -v`
Expected: FAIL, the subprocess reports missing attributes.

- [ ] **Step 3: Implement**

- In `_shape_renderer_mixin.py`, replace both `selected_entity_id` comparisons with set membership.
- In `simulator.py:351`, set `renderer.selected_entity_ids` to `{selected}` or an empty set. Task 9 passes the editor's set instead.
- Add a `selection_group` as the last child of `instructions`, for the border and circle.
- In the viewport, a left press in `selection_mode` stores `self._select_touch` and grabs it, following the existing `_orbit_touch` pattern. Show the live circle only once `is_click` is false. On release, fire exactly one of click or circle.
- Add the hint, message and count as `Label` children of the viewport, positioned from `pos` and `size`.

- [ ] **Step 4: Run the tests and confirm they pass**

Run: `uv run --extra dev python -m pytest tests/test_scene_viewport.py tests/test_3d_support.py -v`
Expected: all pass.

- [ ] **Step 5: Commit**

Message: `feat(ui): add multi-select highlights and circle gesture`.

---

### Task 7: Inventory and Force Manager selection modes

**Files:**
- Modify: `physics_sim/ui/sections/inventory_panel_section.py`, `physics_sim/ui/sections/force_manager_section.py`
- Test: `tests/test_scene_panels.py`

**Interfaces:**
- Consumes: Task 5 `SceneSelection`; Task 3 `get_scene_inventory_data()` data shape.
- Produces, on `InventoryPanelSection`:
  - `set_selection_mode(selection: SceneSelection | None, on_change: Callable[[], None] | None = None) -> None`
  - In selection mode, `card_widgets` hold `SelectableCard(ButtonBehavior, Panel)`, each with an `entity_id`.
- Produces, on `ForceManagerSection`:
  - `set_selection_mode(selection: SceneSelection | None, on_change: Callable[[], None] | None = None) -> None`
  - `selection_rows: dict[str, FlatButton]`, keyed by force name
  - `title_label`, a stored reference to the title

- [ ] **Step 1: Write failing UI tests**

```python
def test_inventory_selection_lists_obstacles():    # render_with_data with ball + rect -> 2 cards
def test_card_release_toggles_selection():         # dispatch("on_release") twice; on_change called twice
def test_selected_card_is_highlighted():           # background color is the selected color; "[x]" in title
def test_selection_survives_page_change():
def test_rebuild_keeps_highlight():                # render_with_data again
def test_normal_inventory_unchanged():             # after set_selection_mode(None): plain Panels, "Entities: N"
def test_force_title_changes():                    # "FORCE INVENTORY", then "FORCE MANAGER"
def test_active_force_row_toggles():               # selection_rows["Drag"].dispatch("on_release")
def test_inactive_force_row_is_disabled():
def test_force_row_selects_all_explosions():       # 2 active Explosions -> force_count == 2
def test_force_parameter_editor_closed_on_entry(): # edited_force_instance is None
def test_force_rows_cross_pages():                 # next page keeps selected state
def test_toggle_and_edit_restored_on_exit():       # force_checkboxes and edit_buttons repopulated
```

- [ ] **Step 2: Run the tests and confirm they fail**

Run: `uv run --extra dev python -m pytest tests/test_scene_panels.py -v`
Expected: FAIL, no attribute `set_selection_mode`.

- [ ] **Step 3: Implement**

- Selected state uses yellow `(255, 246, 191)` backgrounds, matching the prototype.
- Inventory summary in selection mode: `All entities: {n} · selected: {m}`. Obstacle cards show size or radius and position.
- Force rows in selection mode are full-width `FlatButton`s labelled `[x] Name` or `[  ] Name`; inactive rows are disabled.
- The right-hand force panel lists `Forces to save`, the selected names (or `None yet. Click an active force on the left.`), and `Forces that are OFF can't be saved.`
- Clicking a card uses `on_release`, not press, because cards live in a `ScrollView`. Task 9 stops the periodic rebuild during selection, so a rebuild can't lose a release.

- [ ] **Step 4: Run the tests and confirm they pass**

Run: `uv run --extra dev python -m pytest tests/test_scene_panels.py -v`
Expected: all pass.

- [ ] **Step 5: Commit**

Message: `feat(ui): add selection modes to inventory and force manager`.

---

### Task 8: Scene buttons, selection panel and file dialog

**Files:**
- Create: `physics_sim/ui/control_panel/scene_controls.py`, `physics_sim/ui/control_panel/scene_selection_panel.py`, `physics_sim/ui/scene_file_dialog.py`
- Modify: `physics_sim/ui/control_panel/__init__.py`, `physics_sim/ui/sections/control_panel_section.py`, `physics_sim/ui/control_panel/display_controls.py`, `physics_sim/ui/control_panel/placement_controls.py`
- Test: `tests/test_scene_widgets.py`

**Interfaces:**
- Consumes: Task 2 `read_scene_summary`, `ensure_scene_extension`.
- Produces:
  - `SceneControls`: `save_full_button`, `save_partial_button`, `load_button`, callbacks `on_save_full()`, `on_save_partial()`, `on_load()`, `set_locked(locked: bool)`, `get_layout()`
  - `SceneSelectionPanel`: buttons `select_all_button`, `clear_button`, `save_button`, `cancel_button`, callbacks `on_select_all()`, `on_clear()`, `on_save()`, `on_cancel()`, `update_counts(entities: int, forces: int, all_selected: bool)`, `get_layout()`
  - `ControlPanelSection.scene_controls`, `ControlPanelSection.scene_selection_panel`, `ControlPanelSection.show_scene_selection(active: bool)`
  - `DisplayControls.set_scene_locked(locked: bool)`: disables the dimension and pause buttons only
  - `PlacementControls.set_scene_locked(locked: bool)`: disables both placement buttons
  - `SceneFileDialog(mode: str, start_dir: str, on_confirm: Callable[[str], None])`, where `mode` is `"save_full"`, `"save_partial"` or `"load"`. Methods: `open()`, `dismiss()`, `select_file(path: str)`, `open_directory(path: str)`, `confirm()`, `set_error(text: str)`. Attributes: `is_open`, `name_input`, `confirm_button`, `message_label`, `file_rows: dict[str, FlatButton]`, `current_dir`.

**File list, not `FileChooser`:** the prototype the user approved tags every file row, which Kivy's `FileChooserListView` doesn't support without replacing its templates. The dialog uses a small list instead: an `Up` row, folder rows, and `.pscene` rows from `read_scene_summary`. The spec is updated to match.

- [ ] **Step 1: Write failing UI tests**

```python
def test_save_button_disabled_when_empty():         # update_counts(0, 0, False)
def test_counts_text():
    # update_counts(1, 2, False) -> "Selected: 1 entity, 2 forces"
    # update_counts(12, 1, False) -> "Selected: 12 entities, 1 force"
def test_select_all_disabled_when_all_selected():
def test_panel_swaps_with_entity_editor():
    # show_scene_selection(True) -> entity editor not in panel; False -> restored
def test_set_scene_locked():                        # grid and forces buttons stay enabled
def test_load_rows_show_kind_tags(tmp_path):        # "FULL", "PARTIAL" in row text; bad file row has "INVALID"
def test_load_button_label_follows_file(tmp_path):
    # "Replace Current Scene" for full, "Merge Into Scene" for partial, disabled until picked
def test_save_adds_extension(tmp_path):             # type "x", confirm -> on_confirm(".../x.pscene")
def test_overwrite_needs_second_confirm(tmp_path):
    # first confirm: not called, button text "Overwrite", message mentions the file
    # second confirm: called once. Editing the name resets to "Save"
def test_blank_name_cannot_confirm():
def test_error_stays_in_dialog():                   # set_error(text): open, message shown
def test_folder_navigation(tmp_path):               # open_directory into subfolder, then Up
def test_unreadable_folder_shows_message():         # monkeypatched listdir raising PermissionError: no crash
def test_dialog_does_not_auto_dismiss():            # popup.auto_dismiss is False
```

- [ ] **Step 2: Run the tests and confirm they fail**

Run: `uv run --extra dev python -m pytest tests/test_scene_widgets.py -v`
Expected: FAIL, modules not found.

- [ ] **Step 3: Implement**

- Add `scene_controls` to the controls scroll after placement controls. `show_scene_selection` swaps the bottom panel's heading to `SCENE SELECTION`, and the content to the selection panel, then restores `ENTITY EDITOR`.
- Dialog titles: `Save Full Scene`, `Save Partial Scene`, `Load Scene`. Row detail: `{kind tag}  {name}  {n} entities, {m} forces · {d}D`.
- Load messages: `Replaces everything in the current scene.` and `Adds these items to the current scene at their saved positions.`
- Overwrite message: `{name} already exists. Saving will overwrite it.`
- `auto_dismiss=False`: Task 9 handles `Esc` itself, and a stray click outside mustn't discard a typed name.

- [ ] **Step 4: Run the tests and confirm they pass**

Run: `uv run --extra dev python -m pytest tests/test_scene_widgets.py -v`
Expected: all pass.

- [ ] **Step 5: Commit**

Message: `feat(ui): add scene controls, selection panel and file dialog`.

---

### Task 9: Editor lifecycle and saving

**Files:**
- Create: `physics_sim/simulation/scene_controller.py`
- Modify: `physics_sim/simulation/simulator.py`
- Test: `tests/test_scene_editor.py`

**Interfaces:**
- Consumes: Tasks 3, 5, 6, 7, 8.
- Produces, class `SceneController(simulator: Simulator)`:
  - State: `selection: SceneSelection | None`, `is_editing: bool`, `dialog: SceneFileDialog | None`, `dialog_open: bool`
  - `enter_editor() -> None`, `exit_editor() -> None`
  - `request_save_full() -> None`, `request_save_selection() -> None`
  - `save_to(path: str, kind: str) -> bool`: returns success and doesn't touch the dialog; called by the dialog confirm flow
  - `handle_key(name: str) -> bool | None`: `True` means handled, `False` means let it pass to text input, `None` means no opinion
- Produces, on `Simulator`: `self.scene: SceneController`

**Key rules for `handle_key`:**

| State | `escape` | `a`, `space`, `tab` | `g`, `f` |
|---|---|---|---|
| Dialog open | Dismiss, `True` | `False` | `False` |
| Editing | `exit_editor`, `True` | `True` (ignored) | `None` |
| Otherwise | `None` | `None` | `None` |

`Simulator._on_window_key_down` calls `handle_key` first, for every key in `KEY_NAMES`, before its focus check.

**Exact messages** (singular handled: `1 entity`, `1 force`):
- `Saved {filename}: {n} entities, {m} forces.`
- Failure: the `SceneFileError` text, with `is_error=True`
- Cancel: no message

- [ ] **Step 1: Write failing UI tests**

```python
def test_enter_pauses_and_exit_restores_running():
def test_enter_while_paused_stays_paused_on_exit():
def test_enter_clears_add_mode_and_entity_editor():
def test_starts_with_empty_selection():
def test_locks_applied_and_released():
    # dimension, pause, placement, scene buttons disabled; grid and forces enabled; restored after exit
def test_viewport_click_toggles_entity_2d_and_3d():
def test_viewport_click_on_empty_space_keeps_selection():
def test_circle_adds_and_does_not_remove():
def test_preview_count_matches_circle():
def test_inventory_card_toggles_and_updates_renderer_and_counts():
def test_force_row_updates_counts():
def test_select_all_and_clear():
def test_normal_click_does_nothing_in_editor():     # entity editor not loaded
def test_inventory_timer_does_not_rebuild_while_editing():
def test_shows_hint_on_entry_and_hides_on_exit():

# keyboard
def test_escape_in_editor_closes_it_without_quitting():
def test_space_and_a_ignored_in_editor():
def test_g_still_works_in_editor():
def test_dialog_keys_do_not_fire_shortcuts():       # Review Focus 1: g, f, a, space with dialog open
def test_escape_closes_dialog_and_keeps_editor():   # Review Focus 1
def test_escape_quits_as_before_with_nothing_open():

# saving
def test_save_selection_writes_partial_and_exits(tmp_path):
    # kind "partial", only the selected ids and forces; pause state restored; message shown
def test_save_full_writes_all_without_pausing(tmp_path):
def test_failed_save_keeps_editor_and_selection(tmp_path):  # Review Focus 2: error message; selection unchanged
def test_cancelled_dialog_returns_to_editor():
def test_force_only_selection_can_be_saved(tmp_path):
def test_entity_only_selection_can_be_saved(tmp_path):
```

- [ ] **Step 2: Run the tests and confirm they fail**

Run: `uv run --extra dev python -m pytest tests/test_scene_editor.py -v`
Expected: FAIL, no attribute `scene`.

- [ ] **Step 3: Implement**

- `enter_editor`: remember the pause state; pause; turn off Add Mode through `placement_controls.set_add_mode(False)` and `_on_add_mode_toggle(False)`; clear `entity_selector` and the entity editor; apply all locks, selection modes and `show_scene_selection(True)`; set the hint to `SELECTING · simulation paused · drag = circle · click = toggle · Esc = exit`.
- Wire the panel, viewport and section callbacks in `Simulator._setup_callbacks`.
- In 2D, `hit_test_2d` needs `min_radius = MIN_HIT_PX / renderer.scale`, with physics coordinates from `screen_to_physics_*`. In 3D, pass `renderer.project_3d` and `renderer._scale_3d`.
- `on_draw` sets `renderer.selected_entity_ids` from the selection while editing.
- `on_update` skips the inventory timer refresh while editing; refresh only on selection changes. Use `engine.get_scene_inventory_data()` during selection.
- `on_mouse_press` returns immediately while editing.
- `save_to` calls `export_scene` at that moment, passes `Simulator._simulation_time`, and writes with `write_scene`. On failure it returns `False` after showing the error, and the editor stays open. The last folder used is remembered for the session; the first dialog starts at `Path.home()`.

- [ ] **Step 4: Run the tests and confirm they pass**

Run: `uv run --extra dev python -m pytest tests/test_scene_editor.py -v`
Expected: all pass.

- [ ] **Step 5: Commit**

Message: `feat(ui): add partial scene editor and saving`.

---

### Task 10: Loading, docs and final verification

**Files:**
- Modify: `physics_sim/simulation/scene_controller.py`, `physics_sim/simulation/simulator.py`, `docs/UI.md`
- Test: `tests/test_scene_load.py`

**Interfaces:**
- Consumes: Tasks 3, 4, 8, 9.
- Produces:
  - `SceneController.request_load() -> None`
  - `SceneController.load_from(path: str) -> bool`: returns success; on failure calls `dialog.set_error` when a dialog is open and leaves the scene unchanged
  - `Simulator.apply_scene_replace(scene: SceneData) -> None`
  - `Simulator._install_engine(new_engine: NumpyPhysicsEngine) -> None`: the shared part of `set_dimensions`, which `set_dimensions` must also use

**Exact messages:**
- `Loaded {filename}. Scene replaced. Paused.`
- `Merged {filename}: {a} added, {s} skipped (out of bounds), {r} IDs reassigned, {force changes}. Paused.`, where force changes reads like `Vortex replaced, Explosion added`. Omit zero or empty parts, except `added`.
- Dimension mismatch: `Can't merge: {filename} is {x}D and the current scene is {y}D. Nothing was changed.`

- [ ] **Step 1: Write failing UI tests**

```python
def test_full_load_replaces_everything(tmp_path):         # entities, forces, sim time; energy history cleared
def test_full_load_adopts_other_bounds(tmp_path):
    # file bounds (30, 10) on a (12, 8) app: engine and renderer use them;
    # entity keeps its exact position; screen mapping is letterboxed
def test_bounds_survive_later_dimension_toggle(tmp_path):
    # after load: 2D -> 3D -> 2D keeps width 30, height 10
def test_full_load_switches_dimensions(tmp_path):         # 3D file in 2D app: button says 3D
def test_full_load_restores_engine_settings(tmp_path):    # friction, bvh
def test_full_load_clears_entity_editor(tmp_path):        # Review Focus 3: entity_instance None, add mode off
def test_merge_keeps_time_and_existing_state(tmp_path):
def test_merge_message_reports_results(tmp_path):
def test_merge_mismatch_keeps_dialog_open(tmp_path):      # exact message; scene unchanged
def test_any_load_leaves_sim_paused(tmp_path):            # engine, renderer and pause button agree
def test_corrupt_file_changes_nothing(tmp_path):          # dialog error; same engine object
def test_force_manager_and_inventory_refresh(tmp_path):   # active rows and cards match
def test_app_keeps_running_after_load(tmp_path):          # on_update(1/60) twice after unpausing
def test_set_dimensions_still_clears_scene():             # refactor guard
```

- [ ] **Step 2: Run the tests and confirm they fail**

Run: `uv run --extra dev python -m pytest tests/test_scene_load.py -v`
Expected: FAIL, no attribute `load_from`.

- [ ] **Step 3: Implement**

`load_from` reads the file, then branches on `scene.kind`.

- **Full:**
  1. Build `NumpyPhysicsEngine(bounds=scene.bounds, bvh=scene.bvh_enabled, friction_enabled=scene.friction_enabled)` and call `import_scene(scene, "replace")`. The old engine stays live until this succeeds.
  2. Then call `apply_scene_replace`, which updates `_config.sim_width`, `sim_height` and, for 3D scenes, `sim_depth`.
  3. It calls `_install_engine`, sets `_simulation_time = scene.sim_time`, clears energy history, entity selector and entity editor, turns off Add Mode, and refreshes the panels.
- **Partial:** call `engine.import_scene(scene, "merge")`. Catch the dimension mismatch before importing, to produce the exact message.
- **Both:** pause through a helper that keeps engine, renderer and button in sync, then dismiss the dialog and show the result.

- [ ] **Step 4: Run the tests and confirm they pass**

Run: `uv run --extra dev python -m pytest tests/test_scene_load.py -v`
Expected: all pass.

- [ ] **Step 5: Update `docs/UI.md`**

Add a `# Scenes` section: Save Full, Save Partial and Load; the selection methods; replace versus merge. Add `Left drag (selecting)` and `Esc (selecting)` to the input table.

- [ ] **Step 6: Run the full suite**

Run: `uv run --extra dev python -m pytest -q --ignore=tests/test_performance.py`
Expected: all pass, including `test_main_runs`, with more than the 171 baseline tests. `git diff main -- pyproject.toml uv.lock` is empty.

- [ ] **Step 7: Check it in the real app, in 2D and 3D**

Run: `uv run main.py`. Check that:
- selecting by click, inventory card, force row and circle all work;
- typing in the save dialog doesn't fire shortcuts;
- a partial save merges back in;
- a full save reloads after a restart;
- in 3D, a circle selects through depth and right-drag still orbits.

Record anything that differs from the prototype.

- [ ] **Step 8: Commit**

Message: `feat(ui): load full and partial scenes`.
