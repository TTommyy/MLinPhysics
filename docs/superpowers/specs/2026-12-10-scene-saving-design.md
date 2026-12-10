# Scene Saving: Design

## Intent

Let users keep what they build in the simulator. A **full scene** is a complete
snapshot of the simulation. A **partial scene** is a hand-picked set of entities
and forces that can be merged into whatever scene is currently open, so it works
like a reusable template.

## Goals

- Save a full scene: all entities and all forces.
- Save a partial scene through an editor, selecting items by:
  - clicking an entity in the viewport;
  - clicking an entity record in the inventory;
  - clicking a force in the Force Manager, which acts as the force inventory;
  - dragging out a circle in the viewport, which selects every entity inside it.
- Load both kinds. Full replaces the current scene. Partial merges into it.
- Work in both 2D and 3D.
- Use a binary, non-JSON file format.

## Non-goals

- Undo for load or merge.
- Saving camera position, grid/force display toggles, or energy plot history.
- Moving or offsetting a partial scene while merging. It lands at its saved
  coordinates.
- Showing several instances of one force type separately in the Force Manager.
- Removing entities from the selection with a circle. Circles only add.

## Anti-goals

- Opening a scene file must never be able to run code (no pickle).
- A failed load or save must never damage the current scene or an existing file.
- The physics engine and file code must stay importable and testable without Kivy.

## Constraints from the existing code

- All 8 forces apply globally and hold no entity references, so entity and force
  selection are independent and a partial save cannot leave dangling references.
- `get_inventory_data()` returns dynamic entities only, and many tests rely on
  that. It must not change.
- The inventory rebuilds its cards every `inventory_update_interval` (2 s), so
  selection state cannot live on card widgets.
- The Force Manager has one row per force type. `update_active_forces` keys on
  `get_name()`, so several `Explosion` instances collapse into one row.
- `SimulationConfig.from_screen_size` fixes width at 20 and derives height from
  the screen's aspect ratio, so bounds differ between displays.
- `Simulator.set_dimensions` replaces the engine and reads bounds from
  `self._config`.
- `Esc` quits the app unless Add Mode is on.
- Project uses `uv`; Python is 3.13; NumPy is already a dependency.

## Approaches: file format

| Format | 100k balls: size | Save | Load | New dependency |
|---|---|---|---|---|
| Compressed `.npz` | 5.1 MB | 347 ms | 23 ms | None |
| HDF5 + gzip | 5.4 MB | 167 ms | 8 ms | `h5py` |
| MessagePack, raw arrays | 16.9 MB | 6 ms | 2 ms | `msgpack` |
| Uncompressed `.npz` | 16.9 MB | 3 ms | 4 ms | None |

Measured on synthetic data with many constant columns; real sizes will vary.

**Chosen by the user: compressed NumPy archive (`.npz`).** It adds no dependency,
keeps `float64` values exact, has zip checksums, and can be opened directly with
NumPy. HDF5 was faster but needs a large binary dependency for a small gain.
MessagePack was fastest but three times larger.

## Decided by the user

- Partial scenes merge into the current scene on load.
- Forces are selected in the Force Manager, not the inventory.
- A circle is drawn by pressing at its centre and dragging out to set the radius.
- The format is a NumPy archive.
- Partial-scene controls replace the Entity Editor panel while the editor is open.

## Proposed by Claude, accepted in review

The user reviewed these in the architecture list and did not object.

- Include loading in this work, even though the original request named only saving.
- Full load replaces the current scene.
- Unique-force conflict on merge: the file's force replaces the existing force of
  that type. Non-unique forces (`Explosion`) are added.
- Entity ID conflict on merge: the incoming entity gets a new ID.
- Selection starts empty when the editor opens.
- An entity is inside a circle if its centre is inside. Each circle adds to the
  selection.
- 3D circles work in screen space, selecting through the full depth.
- Saves restore exact state, including velocities, rotation and explosion timers.
- The simulation is paused after any load.
- Editor mode pauses the simulation and restores the previous pause state on exit.
- File dialogs are a Kivy popup with a small custom file list, not `FileChooser`,
  because `FileChooserListView` can't show a FULL or PARTIAL tag on each row without
  replacing its templates. Changed during planning.
- Result messages appear over the viewport.

## File format

Extension `.pscene`. The file is a compressed `.npz`, written with
`np.savez_compressed` and read with `np.load(..., allow_pickle=False)`.

| Key | Contents |
|---|---|
| `meta/format_version` | int, starts at 1 |
| `meta/kind` | `"full"` or `"partial"` |
| `meta/dimensions` | 2 or 3 |
| `meta/bounds` | `float64` array |
| `meta/sim_time` | `float64` |
| `meta/friction_enabled`, `meta/bvh_enabled` | bool |
| `entities/order` | ids in engine order, across all types |
| `entities/ball/<column>` | id, position, velocity, radius, mass, restitution, drag, friction, rotation enabled, angular velocity, orientation, color |
| `entities/rect/<column>` | id, position, width, height, depth (3D only), friction, color |
| `entities/circle/<column>` | id, position, radius, friction, color |
| `forces/count` | int |
| `forces/<i>/type` | `get_name()` value |
| `forces/<i>/param/<name>` | parameter value |
| `forces/<i>/state/<name>` | runtime state value |

Colors are stored as `uint8` N×3 arrays after `sanitize_color`. Ids are fixed-width
unicode arrays. Empty entity groups are omitted.

**Not stored:** acceleration, `_prev_positions`, `_applied_forces` and
cross-section, which are all recomputed.

**Version handling:** a file with a newer `format_version` than the app supports is
rejected with a clear message.

## Architecture

### `physics_sim/scene/` (new, no Kivy)

- `model.py`: `SceneData` dataclass, the in-memory form of a file.
- `codec.py`: `write_scene(path, scene)` and `read_scene(path)`. Writing goes to a
  temp file in the same directory, then `os.replace`. Reading validates structure,
  version and array shapes, and raises `SceneFileError` for any problem, including
  corrupt zip data.
- `selection.py`: `SceneSelection`, a set of entity ids and a list of force objects.
  Provides toggle, add, clear, select all and counts.

### Engine (`SceneIOMixin`, new)

Follows the existing mixin pattern and is the only scene code touching engine arrays.

- `export_scene(entity_ids=None, forces=None, kind="full") -> SceneData`. `None`
  means everything. Entities keep engine array order, because constraint solving
  depends on order. Any `sim_time` is passed in by the simulator.
- `import_scene(scene, mode)`, where `mode` is `"replace"` or `"merge"`.
  - All entities and forces are built and validated **before** the engine changes.
  - Entities enter through the existing `add_entity` validation.
  - Returns a report: entities added, entities skipped as out of bounds, ids
    reassigned.

### Forces

- Parameters round-trip through `get_settable_parameters()` (current value in
  `"default"`) and `update_parameters()`.
- Add `get_runtime_state()` and `set_runtime_state(state)` to `Force`, defaulting to
  an empty no-op. `ExplosionImpulseForce` uses them for `_time`.
- Force types are resolved only through a lookup built from `get_supported_forces()`.
  An unknown type fails the load.
- On rebuild, create the force with its defaults, apply the parameters, then call
  `validate_for_dimensions`. A `False` from `update_parameters` fails the load.

### Load rules

**Full (replace)**
- Adopts the file's dimensions and bounds, even if they differ from the screen's
  defaults. The renderer letterboxes as it already does.
- `self._config.sim_width/height/depth` must be updated too, so a later 2D/3D toggle
  doesn't revert to other bounds.
- Restores friction and BVH settings and simulation time.
- Clears energy history and any selection.

**Partial (merge)**
- Must match the current dimensions, otherwise the load is rejected with a message.
- Keeps file coordinates. Entities outside current bounds are skipped and counted.
- Current simulation time and engine settings are unchanged.
- Force conflicts and id conflicts follow the rules above.

**Both**
- A full file can only be opened as full and a partial file only as partial; the
  file's `kind` decides. There is one Load button.
- A partial file with `entities` or `forces` missing is valid.
- After a successful load the simulation is paused and the UI is refreshed (force
  manager, inventory, render cache).
- Failures leave the scene untouched and show the message in the UI.

### Partial editor

**Entry and exit.** A Scene group in the Controls panel holds the entry points. While
the editor is open, its controls **replace the Entity Editor panel** (bottom-left),
which is locked during selection anyway. The user chose this layout from a clickable
prototype. A Controls-panel layout pushed Save out of view at 1440×900, and a toolbar
above the viewport shifted the simulation when the editor opened.

```
Controls panel            Bottom-left panel, editor open
SCENE                     SCENE SELECTION
[Save Full Scene]         Selected: 12 entities, 2 forces
[Save Partial Scene...]   [Select All] [Clear]
[Load Scene...]           [Save Selection...]
                          [Cancel]
```

The Scene buttons are disabled while the editor is open. Select All covers all
entities and all active forces. The viewport shows a highlight border and a short
hint while selecting, and a live `+N` beside the pointer while drawing a circle.

Opening the editor exits Add Mode. Closing it, by save or cancel, clears the
selection and restores the previous pause state. Save Selection with nothing
selected is disabled.

**Blocked while open.** Add Mode and the `A` key, `Space` and the pause button, the
2D/3D toggle, force ON/OFF and Edit, Entity Editor loading, and Load Scene. `Esc`
closes the editor instead of quitting the app.

**Viewport gesture** (`ViewportSection`). In editor mode, left press grabs the touch.
- Movement under about 6 px at release counts as a click: toggles the entity hit.
- More movement draws a circle, shown live from press point to pointer. On release,
  every entity whose projected centre is inside is added, and the circle disappears.
- Screen space is used in 2D and 3D, through `physics_to_screen_*` and `project_3d`.
- Orbit (right/middle) and scroll zoom remain available in 3D.

**Hit testing.** New shape-aware function for editor clicks: inside the circle or
rectangle in 2D; projected radius or half-diagonal in 3D, nearest to the camera
first. A small minimum pixel size keeps tiny entities clickable. The existing
`EntitySelector` methods are unchanged for normal editing.

**Inventory.** In editor mode it lists balls **and obstacles** through a new
`get_scene_inventory_data()`. Clicking a card toggles it and selected cards are
highlighted. Pagination stays. Outside the editor the inventory is unchanged.

**Force Manager.** In editor mode the panel is titled "Force Inventory". Each active
force's row is clickable and shows a selected state. Inactive rows are dimmed and
can't be selected. Each row is one force type, so
toggling a row selects **all** active instances of that type.

**Rendering.** `selected_entity_id` becomes a set, `selected_entity_ids`, in the
renderer's 2D and 3D paths, keeping the current highlight style. The circle goes in
a new instruction group after entities, cleared when no circle is being drawn.

### Saving flow

Save Full and Save Selection both open the file popup. `.pscene` is added if
missing, and overwriting an existing file asks for confirmation. The simulation may
keep running behind a full save; the state saved is the state at the moment the file
is confirmed.

### Loading flow

The Load popup tags each file FULL or PARTIAL. Its confirm button reads **Replace
Current Scene** or **Merge Into Scene** depending on the file picked. A load that
can't proceed, such as a dimension mismatch, shows its reason in the popup and leaves
the scene unchanged.

### Result messages

Save and load results appear as a brief message over the viewport, because the status
area in the Controls panel can scroll out of view. A merge reports what happened, for
example "3 added, 1 skipped (out of bounds), 1 ID reassigned, Vortex replaced".

## Testing

- **Without Kivy:**
  - round-trip for each entity type and each of the 8 forces, 2D and 3D, exact
    float equality;
  - determinism: run, save, load, and step both copies; trajectories match;
  - explosion timer survives, and a finished explosion doesn't refire;
  - merge rules: id clash, unique force replace, Explosion add, out-of-bounds skip,
    dimension mismatch;
  - bad files (corrupt, newer version, unknown force, wrong shapes, pickle content)
    leave the engine unchanged;
  - an interrupted save leaves the existing file intact;
  - `SceneSelection` behaviour.
- **Pure geometry functions** (circle test, hit testing) are written without Kivy so
  they can be tested directly.
- **UI:** run the app to confirm the editor, gesture and dialogs work in 2D and 3D.

## Left to the builder

- Exact widget layout, colors and status wording.
- Internal naming and module split inside `physics_sim/scene/`.
- How the popup and confirmation dialog are composed.
- Whether new keyboard shortcuts are worth adding.
- Updating `docs/UI.md` to describe the feature.
