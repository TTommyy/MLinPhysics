# Scene Inventory Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** List every scene save and load from the session in a Scenes view of the inventory panel, store save time and author in scene files, and default scenes to `<MLINPHYSICS_HOME>/scenes`.

**Architecture:** Kivy-free `physics_sim/paths.py` and `physics_sim/scene/records.py` hold the home directory rules and record formatting. `SceneController` adds a record after each successful save or load and hands the list to `InventoryPanelSection`, which gains an Entities/Scenes view.

**Tech Stack:** Python 3.13, NumPy, Kivy 2.3, pytest, uv.

**Spec:** `docs/superpowers/specs/2026-12-10-scene-inventory-design.md`

## Global Constraints

- Run with uv: `uv run --extra dev python -m pytest ...`.
- Baseline: 451 tests pass with `--ignore=tests/test_performance.py`.
- No new dependencies; `pyproject.toml` and `uv.lock` don't change.
- Environment variable `MLINPHYSICS_HOME`, default `~/Documents/MLinPhysics`; scenes in its `scenes` folder.
- `format_version` stays 1. `meta/saved_at` and `meta/author` are required.
- `physics_sim/paths.py` and `physics_sim/scene/` stay importable without Kivy.
- Tests never touch the real `~/Documents`.
- Work on branch `scene-saving`.
- End every commit message with `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`.

## Review Focus

Each line has a pinning test in the task named.

1. **Non-ASCII author** such as `Żółć`: saved, reloaded and displayed unchanged. (Task 1)
2. **Author of only spaces:** treated as no author, so the row shows `[Saved] ...`. (Tasks 1, 4)
3. **The same file saved or loaded twice in one minute:** two records with independent expand state, because state lives on the record, not its name. (Task 3)
4. **Selecting from the Scenes view, then saving:** the panel returns to Scenes with the new record visible. (Task 4)
5. **`MLINPHYSICS_HOME` pointing at a file:** the dialog falls back to the home folder, shows the message, and saving still works. (Task 4)

---

### Task 1: Home directory and file metadata

**Files:**
- Create: `physics_sim/paths.py`, `tests/conftest.py`, `tests/test_paths.py`
- Modify: `physics_sim/scene/model.py`, `physics_sim/scene/codec.py`, `physics_sim/engines/numpy_engine/scene_io_mixin.py`, `tests/scene_fixtures.py`, `tests/test_scene_codec.py`, `tests/test_scene_engine.py`

**Interfaces:**
- Produces, in `physics_sim/paths.py`: `HOME_ENV_VAR = "MLINPHYSICS_HOME"`, `DEFAULT_HOME = "~/Documents/MLinPhysics"`, `home_dir() -> Path` (reads the environment on each call, expands `~`, empty means default), `scenes_dir() -> Path`, `ensure_scenes_dir() -> Path` (creates parents; raises `OSError`).
- Produces: `SceneData` gains required fields `saved_at: str` and `author: str`, placed after `bvh_enabled`.
- Produces: `export_scene(..., author: str = "")`. `saved_at` is the current time from `datetime.now().astimezone().isoformat(timespec="seconds")`; `author` is stripped.

- [ ] **Step 1: Add `tests/conftest.py` and fix fixtures**

`conftest.py` sets `os.environ["MLINPHYSICS_HOME"] = tempfile.mkdtemp(prefix="mlinphysics-test-")` at import, which UI check subprocesses inherit. Update `make_scene` to `saved_at="2026-04-11T12:28:00+02:00"`, `author="John Doe"`, and `_empty_scene` to the same `saved_at` with `author=""`.

- [ ] **Step 2: Write failing tests**

```python
# tests/test_paths.py
def test_default_home(monkeypatch):        # env deleted -> Path.home()/"Documents"/"MLinPhysics"
def test_custom_home(monkeypatch, tmp_path):
    assert home_dir() == tmp_path
    assert scenes_dir() == tmp_path / "scenes"
def test_tilde_expanded(monkeypatch):      # "~/x" -> Path.home()/"x"
def test_empty_env_means_default(monkeypatch):
def test_ensure_creates_parents(monkeypatch, tmp_path):
def test_ensure_raises_when_home_is_a_file(monkeypatch, tmp_path):  # OSError
def test_paths_import_without_kivy():      # subprocess, as in test_scene_forces.py

# tests/test_scene_codec.py: add to MUTATIONS
"missing_saved_at", "missing_author", "bad_saved_at" ("yesterday"),
"naive_saved_at" ("2026-04-11T12:28:00"), "numeric_author" (np.array(5))
def test_metadata_round_trips(tmp_path):       # exact saved_at and author
def test_empty_author_is_valid(tmp_path):
def test_non_ascii_author_round_trips(tmp_path):  # "Żółć"

# tests/test_scene_engine.py
def test_export_stamps_current_time(dims):     # parses, has tzinfo, within 5 s of now
def test_export_strips_author(dims):           # "  Ann  " -> "Ann"; "   " -> ""
```

- [ ] **Step 3: Run and confirm failure**

Run: `uv run --extra dev python -m pytest tests/test_paths.py tests/test_scene_codec.py tests/test_scene_engine.py -q`
Expected: collection error for `physics_sim.paths`.

- [ ] **Step 4: Implement**

Write keys `meta/saved_at` and `meta/author`. On read, `author` must be a 0-d dtype kind `U`, and `saved_at` must parse with `datetime.fromisoformat` and have a UTC offset.

- [ ] **Step 5: Run the tests and confirm they pass**

Run: `uv run --extra dev python -m pytest tests/test_paths.py tests/test_scene_codec.py tests/test_scene_engine.py tests/test_scene_merge.py -q`
Expected: all pass.

- [ ] **Step 6: Commit**

Include the spec and this plan. Message: `feat(scene): add home directory and save metadata`.

---

### Task 2: Scene records

**Files:**
- Create: `physics_sim/scene/records.py`
- Test: `tests/test_scene_records.py`

**Interfaces:**
- Consumes: `SceneData`.
- Produces: `@dataclass(eq=False) SceneRecord: action: str; name: str; occurred_at: datetime; saved_at: str; author: str; group_counts: dict[str, int]; force_names: list[str]; expanded: bool = False`, with methods:
  - `tag_line() -> str`: `[LOADED] SceneName 12:28` or `[SAVED] SceneName 12:28`
  - `contents_line() -> str`: `[+] [SCENE] 31 entities, 2 forces`, or `[-] ...` when expanded
  - `detail_lines() -> list[str]`: `28 Balls`, `2 Rectangles`, `1 Circle`, then forces in file order
  - `author_line() -> str`: `[Author] John Doe 11 April 2026`, or `[Saved] 11 April 2026`
- Produces: `record_from_scene(action: str, path: str, scene: SceneData, occurred_at: datetime | None = None) -> SceneRecord`, with `action` being `ACTION_SAVED = "saved"` or `ACTION_LOADED = "loaded"`.

- [ ] **Step 1: Write failing tests**

```python
LOCAL = datetime(2026, 4, 11, 12, 28).astimezone()
def test_tag_line():              # "[LOADED] part 12:28"; "[SAVED] part 12:28"
def test_name_drops_extension():  # "/x/part.pscene" -> "part"; "/x/a.b.pscene" -> "a.b"
def test_collapsed_by_default():
    assert record.contents_line() == "[+] [SCENE] 4 entities, 2 forces"
def test_expanded_marker():       # "[-] ..."
def test_singular_summary():      # "[+] [SCENE] 1 entity, 1 force"
def test_detail_lines():
    assert record.detail_lines() == ["2 Balls", "1 Rectangle", "1 Circle", "Vortex", "Explosion"]
def test_zero_counts_left_out():  # a balls-only scene -> ["28 Balls"]
def test_repeated_force_is_counted():  # two Explosions -> ["2 Explosion"]
def test_author_line():           # saved_at local time -> "[Author] John Doe 11 April 2026"
def test_no_author_line():        # "[Saved] 11 April 2026"
def test_day_has_no_leading_zero():  # 5 April -> "5 April 2026"
def test_empty_scene():           # "[+] [SCENE] 0 entities, 0 forces"; detail_lines() == []
def test_records_are_distinct():  # eq=False: two identical records are not equal
```

- [ ] **Step 2: Run and confirm failure**

Run: `uv run --extra dev python -m pytest tests/test_scene_records.py -q`
Expected: collection error for `physics_sim.scene.records`.

- [ ] **Step 3: Implement**

Times display in local time via `.astimezone()`. Summaries reuse `format_counts`. Labels: `Ball/Balls`, `Rectangle/Rectangles`, `Circle/Circles`. Date format: `f"{d.day} {d:%B %Y}"`.

- [ ] **Step 4: Run the tests and confirm they pass**

Run: `uv run --extra dev python -m pytest tests/test_scene_records.py -q`
Expected: all pass.

- [ ] **Step 5: Commit**

Message: `feat(scene): add scene records`.

---

### Task 3: Scenes view in the inventory panel

**Files:**
- Modify: `physics_sim/ui/sections/inventory_panel_section.py`
- Test: `tests/test_scene_inventory_view.py`

**Interfaces:**
- Consumes: Task 2 `SceneRecord`.
- Produces, on `InventoryPanelSection`:
  - `view: str`, `"entities"` or `"scenes"`, default `"entities"`
  - `entities_button`, `scenes_button` (`FlatButton`; the active one uses `BUTTON_ACTIVE_COLOR`)
  - `set_view(view: str) -> None`
  - `set_scene_records(records: list[SceneRecord]) -> None`: shares the list and redraws if showing Scenes
- Produces: in Scenes view, `card_widgets` are `SceneRecordCard` with `record`, `contents_button` and `detail_labels: list[TextLabel]`.

- [ ] **Step 1: Write failing UI tests**

Use the `run_checks` pattern from `tests/test_scene_panels.py`.

```python
def check_starts_on_entities():
def check_toggle_shows_scenes():        # title "SCENES"; summary "Records: 2"; 2 SceneRecordCards
def check_toggle_back_shows_entities(): # title "INVENTORY"; entity cards back
def check_empty_scenes_message():       # "No scenes saved or loaded yet."
def check_card_shows_three_lines():     # exact tag, contents and author text
def check_contents_click_expands():     # dispatch("on_release"): "[-]" and 5 detail_labels; again collapses
def check_expand_survives_paging():     # expand on page 1, go to page 2 and back
def check_expand_survives_view_change():
def check_same_named_records_expand_separately():  # Review Focus 3
def check_views_keep_their_own_pages(): # entities page 2, scenes page 1, toggle: each kept
def check_prev_next_work_in_scenes():   # 7 records: 2 pages
def check_entity_refresh_does_not_rebuild_scenes():
    # in Scenes, render_with_data keeps the same card objects; on return Entities shows the new data
def check_selection_forces_entities_and_locks():
    # from Scenes: set_selection_mode(sel) -> view entities, both buttons disabled
def check_selection_exit_restores_view():
def check_long_name_stays_inside_card():  # label text_size width <= card width; height grows
```

- [ ] **Step 2: Run and confirm failure**

Run: `uv run --extra dev python -m pytest tests/test_scene_inventory_view.py -q`
Expected: FAIL, missing `SceneRecordCard` import.

- [ ] **Step 3: Implement**

Keep separate page numbers per view; total pages come from the active list. `render_with_data` always stores entity data but rebuilds only in Entities view. `set_selection_mode` remembers the current view when entering, and restores it on `None`. The contents line is a flat full-width button that sets `record.expanded` and rebuilds the page.

- [ ] **Step 4: Run the tests and confirm they pass**

Run: `uv run --extra dev python -m pytest tests/test_scene_inventory_view.py tests/test_scene_panels.py -q`
Expected: all pass.

- [ ] **Step 5: Commit**

Message: `feat(ui): add scenes view to inventory panel`.

---

### Task 4: Author field, default folder, records on save and load

**Files:**
- Modify: `physics_sim/ui/scene_file_dialog.py`, `physics_sim/simulation/scene_controller.py`, `docs/UI.md`
- Test: `tests/test_scene_records_flow.py`

**Interfaces:**
- Consumes: Tasks 1, 2 and 3.
- Produces: `SceneFileDialog(mode, start_dir, on_confirm, author: str = "")`, with `author_input` shown only when saving.
- Produces, on `SceneController`: `records: list[SceneRecord]` (newest first), `save_to(path: str, kind: str, author: str = "") -> bool`.

- [ ] **Step 1: Write failing UI tests**

```python
def check_author_field_only_when_saving():
def check_author_saved_to_file():            # read_scene(...).author == "John Doe"
def check_blank_author_saved_empty():        # Review Focus 2; record line "[Saved] ..."
def check_author_remembered_for_session():   # next dialog's author_input.text == "John Doe"
def check_save_adds_record():                # records[0]: saved; tag "[SAVED] name hh:mm"
def check_full_load_adds_record():           # "[LOADED]"; shows the file's author
def check_partial_load_adds_record():        # counts come from the file, not what merge added
def check_newest_first():
def check_failed_save_adds_no_record():
def check_failed_load_adds_no_record():      # corrupt file and dimension mismatch
def check_view_does_not_switch_on_save():    # stays on Entities
def check_save_from_scenes_view_after_selecting():  # Review Focus 4
def check_dialog_starts_in_scenes_dir():     # current_dir == str(scenes_dir()); folder exists
def check_load_starts_in_scenes_dir():
def check_home_is_a_file_falls_back():       # Review Focus 5:
    # current_dir == str(Path.home()); message "Can't create {path}."; a save elsewhere succeeds
def check_other_folder_remembered():         # save in a temp folder; next dialog opens there
```

The fallback check sets `os.environ["MLINPHYSICS_HOME"]` inside the check and restores it afterwards.

- [ ] **Step 2: Run and confirm failure**

Run: `uv run --extra dev python -m pytest tests/test_scene_records_flow.py -q`
Expected: FAIL, no attribute `author_input`.

- [ ] **Step 3: Implement**

`_last_dir` starts as `None`. `_open_dialog` uses it if set, otherwise `ensure_scenes_dir()`; on `OSError` it uses `Path.home()` and calls `dialog.set_error(f"Can't create {scenes_dir()}.")`. `save_to` passes `author` to `export_scene`, and returns after recording. `load_from` records only after a successful load. Each new record goes to the front of `records`, then `inventory_section.set_scene_records(records)`. Keep the author remembered only after a successful save.

In `docs/UI.md`, add the Entities/Scenes toggle, the record format, and `MLINPHYSICS_HOME`.

- [ ] **Step 4: Run the tests and confirm they pass**

Run: `uv run --extra dev python -m pytest tests/test_scene_records_flow.py tests/test_scene_editor.py tests/test_scene_load.py -q`
Expected: all pass.

- [ ] **Step 5: Run the full suite**

Run: `uv run --extra dev python -m pytest -q --ignore=tests/test_performance.py`
Expected: all pass, with more than 451 tests. `~/Documents/MLinPhysics` isn't created by the run.

- [ ] **Step 6: Check it in the real app**

Drive the real app as before, with `MLINPHYSICS_HOME` set to a temporary folder. Save with an author, load, toggle to Scenes, expand a record, and take a screenshot.

- [ ] **Step 7: Commit**

Message: `feat(ui): record scene saves and loads in the inventory`.
