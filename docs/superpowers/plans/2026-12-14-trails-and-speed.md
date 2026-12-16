# Ball Trails and Simulation Speed Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Record every ball's path, draw the trails of all or chosen balls in three styles, save them in scenes, and play the simulation from 1/16x to 16x without changing the physics.

**Architecture:** `SimClock` turns real time into fixed steps, and the app draws balls between the last two states. `TrailRecorder` stores positions after every step and is read through the `TrailHistory` interface. A fourth renderer part, `TrailRenderer`, keeps trail pieces on the graphics card and only sends new ones.

**Tech Stack:** Python 3.13, NumPy, Kivy 2.3 with GLSL, pytest, uv.

**Spec:** `docs/superpowers/specs/2026-12-14-trails-and-speed-design.md`

## Global Constraints

- Run tests with `env -u VIRTUAL_ENV uv run --extra dev python -m pytest -q`. Baseline: 1083 pass.
- Work on branch `trails-and-speed`. No new dependencies: `pyproject.toml` and `uv.lock` don't change.
- End every commit message with `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`.
- The physics step stays `SimulationConfig.timestep`. Speed is never passed to the engine.
- Speeds: 1/16, 1/8, 1/4, 1/2, 1, 2, 4, 8, 16. Frame limits: 0.1 s of real time, 12 ms of steps.
- Defaults: 256 MB recorded, 500,000 pieces drawn, 6 steps between dots, 4 s fading tail, style `line`.
- `format_version` stays 1. Files without `trails/` keys load as before.
- Shortcuts are ignored while a text field has focus.
- Comments and docs follow the repo: short, plain, and only where the code can't say it.

### Interface rules

Existing tests enforce the first four. Don't weaken those tests to make a task pass.

1. `core` imports nothing from `engines`, `entities`, `forces`, `rendering`, `scene`, `simulation` or `ui`, and has no Kivy.
2. `simulation` doesn't import `engines`, and only uses what `PhysicsEngine` declares. `NumpyPhysicsEngine` has no public members besides those.
3. No object uses another one's private attributes, and no subclass uses those of its base class.
4. `env.example` lists exactly the variables in the code, with their defaults.
5. Renderer parts don't know each other. They get everything as arguments of `render`.
6. Only `Viewport` computes where things are on screen. Shaders multiply by its matrix.
7. Renderers read trails through `TrailHistory`, never through `TrailRecorder`.
8. `ui` doesn't import `simulation`. What both need is in `scene` or at the top level, as `SceneSelection` and `view_styles` are.

## Review Focus

Each line has a pinning test in the task named.

1. **A ball is deleted while others have trails.** The engine moves its last entity into the free row. Every other trail must stay with its own ball. (Task 4)
2. **The window was hidden for a minute.** The simulation goes on from where it was, without a burst of steps. (Task 2)
3. **Balls are added one after another while running.** Each starts a new block, and none keeps memory for steps it never recorded. (Task 4)
4. **The viewport shrinks to nothing and comes back, or the camera turns.** Trails are in the right place again, and nothing is sent twice. (Task 6)
5. **A chosen ball is deleted, then the scene is saved with trails.** The file loads, and doesn't name the deleted ball. (Task 8)

## Files

| File | Responsibility |
|---|---|
| `core/ball_states.py` | `BallStates`: ids, positions and orientations of all balls at one step |
| `core/trails.py` | `TrailBlock`, `TrailHistory`, `ShownTrails`: what can be read from trails |
| `core/trail_renderer.py` | `TrailRenderer` interface |
| `speeds.py` | The speeds and their names, without Kivy |
| `trail_settings.py` | `TrailSettings`, the numbers from the environment, without Kivy |
| `simulation/sim_clock.py` | Real time to steps |
| `simulation/blending.py` | Entities between two states |
| `simulation/trail_recorder.py` | `TrailRecorder(TrailHistory)`: storage, limit, loading and saving blocks |
| `simulation/trail_controller.py` | Connects recorder, choice, panels and renderer, as `SceneController` does for scenes |
| `scene/trail_choice.py` | `TrailChoice`: the mode and the chosen balls, without Kivy |
| `rendering/trails/` | `base.py`, `line.py`, `dots.py`, `fade.py`, and the list in `__init__.py` |

All paths are in `physics_sim/`. New names in `core` are exported from `core/__init__.py`.

---

### Task 1: Ball states from the engine

**Files:**
- Create: `physics_sim/core/ball_states.py`
- Modify: `physics_sim/core/engine.py`, `physics_sim/core/__init__.py`, `physics_sim/engines/numpy_engine/data_export.py`, `physics_sim/engines/numpy_engine/engine.py`
- Test: `tests/test_ball_states.py`

**Interfaces:**
- Produces:

```python
@dataclass(frozen=True)
class BallStates:
    """Where all balls are at one moment. Row i of the arrays is the ball ``ids[i]``."""
    ids: list[str]
    positions: np.ndarray     # (n, d)
    orientations: np.ndarray  # (n,) in 2D, (n, 3) in 3D

# PhysicsEngine, abstract
def get_ball_states(self) -> BallStates:
    """Ids, positions and orientations of all balls, as copies in the same order."""
```

- [ ] **Step 1: Write the failing tests**, each for 2D and 3D:

```python
def test_states_match_the_render_data(dims):     # 3 balls with an obstacle between them: same ids, positions, orientations; no obstacle
def test_states_are_copies(dims):                # keep the states, step(1/60): the kept arrays haven't changed
def test_rows_follow_their_ball_after_a_removal(dims):  # remove the first of 3: each id still has its own position
def test_no_balls(dims):                         # only an obstacle: ids == [], positions.shape == (0, dims)
```

- [ ] **Step 2: Run** `... pytest -q tests/test_ball_states.py`. Expected: FAIL, `get_ball_states` missing.
- [ ] **Step 3: Implement** it as `DataExport.ball_states()`, called by the engine. This runs after every step, so avoid a Python loop over balls: select ids with `itertools.compress`.
- [ ] **Step 4: Run the full suite.** Expected: PASS, including `test_numpy_engine_adds_nothing_to_the_interface`.
- [ ] **Step 5: Commit** `feat(engine): states of all balls in one call`

---

### Task 2: Clock and blending

**Files:**
- Create: `physics_sim/speeds.py`, `physics_sim/simulation/sim_clock.py`, `physics_sim/simulation/blending.py`
- Test: `tests/test_sim_clock.py`, `tests/test_blending.py`

**Interfaces:**
- Consumes: `BallStates`.
- Produces:

```python
# speeds.py
SPEEDS = (1/16, 1/8, 1/4, 1/2, 1.0, 2.0, 4.0, 8.0, 16.0)
DEFAULT_SPEED = 1.0
def format_speed(speed: float) -> str   # "1/16x", "1x", "16x"; anything else with one decimal, "9.3x"

# sim_clock.py
MAX_FRAME_SECONDS = 0.1
MAX_STEP_SECONDS = 0.012
class SimClock:
    def __init__(self, timestep: float, timer: Callable[[], float] = time.perf_counter)
    speed: float                        # DEFAULT_SPEED at first; raises ValueError if not in SPEEDS
    @property
    def part(self) -> float             # 0..1, how far between the last two states to draw
    def run(self, seconds: float, step: Callable[[], None]) -> None
    def show_exact(self) -> None        # makes part 1.0, so the next step is due at once
    def take_kept_up(self) -> float     # share of the due steps that ran since the last call, 1.0 if none were due

# blending.py
def blend(entities: list[dict], before: BallStates, after: BallStates, part: float) -> None
    """Move balls in render data to between two states. Others stay as they are."""
```

`run` adds `min(seconds, MAX_FRAME_SECONDS) * speed / timestep` to the part that was left over, and runs the whole steps in it. Add `1e-9` before rounding down, so that 60 frames of 1/60 s are 60 steps. After each step it stops if `timer()` shows that `MAX_STEP_SECONDS` have passed. Steps that didn't run are forgotten, but the fraction stays. Both those steps and real time above the limit count as due in `take_kept_up`.

- [ ] **Step 1: Write the failing tests.** `steps_after(clock, frames, seconds)` counts calls of `step`, with a fake timer that stands still unless a test moves it.

```python
def test_real_time():                    # 60 frames of 1/60 -> 60 steps; 75 frames of 1/75 -> 60 (+-1)
def test_each_speed(speed):              # 10 s at 60 FPS -> 600 * speed steps (+-1)
def test_slow_motion_moves_evenly():     # 1/4x at 60 FPS: part is 0.25, 0.5, 0.75, then 0.0 with one step
def test_long_frame_is_not_caught_up():  # run(60.0) at 1x -> 6 steps, and the next 1/60 frame -> 1
def test_steps_stop_after_12_ms():       # 16x, each step takes 5 ms: run(1/60) -> 3 steps, the next one 3 again
def test_a_due_step_always_runs():       # each step takes 1 s: run(1/60) -> 1 step
def test_kept_up():                      # the 5 ms case: 3 / 16, then 1.0 on a second call
def test_show_exact():                   # part == 1.0; then run(1/60) at 1/16x -> 1 step and part == 1/16
def test_unknown_speed():                # 3.0 -> ValueError
def test_format_speed():                 # every name above
def test_no_kivy():                      # subprocess, as in test_view_styles.py, for speeds
def test_speed_does_not_change_physics(dims):
    # 120 steps with gravity, two colliding rotating balls and an obstacle, driven by SimClock
    # at 1/16, 1 and 16: np.array_equal on positions and orientations of all three

def test_blend(dims):                    # part 0.25: position and orientation a quarter of the way; keeps tuples as tuples
def test_blend_ends(dims):               # part 0 -> before, part 1 -> after
def test_blend_skips_what_is_not_in_both():   # obstacle, and a ball only in `after`: unchanged
```

- [ ] **Step 2: Run both files.** Expected: FAIL, modules missing.
- [ ] **Step 3: Implement** the three modules.
- [ ] **Step 4: Run both files.** Expected: PASS.
- [ ] **Step 5: Commit** `feat(simulation): clock with speed, and states in between`

---

### Task 3: Speed in the app

**Files:**
- Modify: `physics_sim/simulation/simulator.py`, `physics_sim/ui/control_panel/display_controls.py`, `physics_sim/ui/control_panel/status_display.py`, `docs/UI.md`
- Test: `tests/test_speed_ui.py` (with `run_checks` from `scene_ui_support`)

**Interfaces:**
- Consumes: everything from Tasks 1 and 2.
- Produces:
  - `Simulator.clock: SimClock`, `Simulator.set_speed(speed: float)`.
  - `Simulator.on_draw` draws blended entities. The last two states are kept as `self._before` and `self._after: BallStates | None`.
  - `DisplayControls.on_speed_change: Callable[[float], None]`, `set_speed(speed)`, `speed_label`, `speed_slider` (a Kivy `Slider` from 0 to 8 in steps of 1, an index of `SPEEDS`).
  - `StatusDisplay.update_speed(chosen: float, kept_up: float)`, `speed_label`.

Behavior the tests don't make obvious:
- For each step, the simulator takes the state after it. The state before the first step of a frame is read again, because the user may have changed something since the last frame.
- `pause()` and everything that replaces the engine call `clock.show_exact()`. Replacing it also sets both states to `None`.
- While paused, nothing is blended, so clicks match what is drawn.
- `take_kept_up` is read in the block that updates the FPS. Status shows `Speed: 9.3x of 16x` only below 0.95 and while running.
- `-` is key 45 and `=` is 61. They move one stop and do nothing at the ends.

- [ ] **Step 1: Write the failing checks**

```python
def check_one_step_per_frame_at_1x():      # on_update(1/60) three times: simulation_time == 3 * timestep
def check_four_steps_per_frame_at_4x():
def check_balls_are_drawn_between_steps(): # 1/4x: positions given to render_with_data move evenly, by 1/4 of a step
def check_paused_shows_the_exact_state():  # pause at 1/16x: drawn position == engine position, and clicking it selects the ball
def check_moving_a_ball_while_paused():    # edit its position, resume, one frame at 1/16x: drawn near the new place
def check_slider_label_and_status():       # value 8 -> clock.speed 16, "Speed: 16x" in both; works while paused
def check_keys():                          # "-" from 1x -> 1/2x; "=" at 16x stays; slider follows; ignored with a focused text field
def check_status_when_too_slow():          # update_speed(16, 0.58) -> "Speed: 9.3x of 16x"; (16, 0.97) -> "Speed: 16x"
def check_speed_survives():                # loading a full scene and toggling 2D/3D keep 4x
```

- [ ] **Step 2: Run the file.** Expected: FAIL.
- [ ] **Step 3: Implement.** In `docs/UI.md`, add Speed to the Controls, and the two keys to the table.
- [ ] **Step 4: Run the full suite.** Expected: PASS. Some checks call `on_update(100.0)`: that is 6 steps now instead of one, which none of them depends on.
- [ ] **Step 5: Commit** `feat(ui): speed bar from 1/16x to 16x`

---

### Task 4: Recording trails

**Files:**
- Create: `physics_sim/core/trails.py`, `physics_sim/trail_settings.py`, `physics_sim/simulation/trail_recorder.py`
- Modify: `physics_sim/core/__init__.py`, `physics_sim/env_choice.py`, `physics_sim/simulation/config.py`, `env.example`, `tests/test_env_example.py`
- Test: `tests/test_trail_recorder.py`, `tests/test_trail_settings.py`

**Interfaces:**
- Consumes: `BallStates`.
- Produces:

```python
# core/trails.py
@dataclass
class TrailBlock:
    """Positions of the same balls over some steps. Only rows of one block are connected."""
    key: int                # unique, and larger for blocks made later
    first_step: int         # step of the first row
    ids: list[str]          # "" for a ball whose trail was forgotten
    positions: np.ndarray   # (rows, balls, dimensions), float32, only the recorded rows

class TrailHistory(ABC):
    """What renderers can read of the recorded trails."""
    @property
    @abstractmethod
    def revision(self) -> int: ...          # changes whenever anything but adding rows happened, except dropping old blocks
    @abstractmethod
    def blocks(self) -> list[TrailBlock]: ...  # ordered by their last step

@dataclass(frozen=True)
class ShownTrails:
    history: TrailHistory
    colors: dict[str, tuple]   # the balls to show, with their colors as in the render data
    step: float                # what is on screen, with the part between two steps
    timestep: float            # seconds per step

# trail_settings.py
@dataclass(frozen=True)
class TrailSettings:
    memory_mb: int = 256
    max_pieces: int = 500_000
    dot_steps: int = 6
    fade_seconds: float = 4.0
    # __post_init__: ValueError unless all are above 0
    @classmethod
    def from_env(cls) -> "TrailSettings"
TRAIL_ENV_VARS: dict[str, str]   # field -> MLINPHYSICS_TRAIL_MEMORY_MB, _MAX_PIECES, _DOT_STEPS, _FADE_SECONDS

# env_choice.py, next to choice_from_env
def number_from_env(variable: str, default: float) -> float   # int if the default is one; logs wrong or non-positive values

# simulation/trail_recorder.py
BLOCK_STEPS = 256
class TrailRecorder(TrailHistory):
    def __init__(self, memory_limit: int)                     # bytes
    @property
    def step(self) -> int                                     # steps so far; clear() doesn't reset it
    def record(self, before: BallStates, after: BallStates) -> None
    def forget(self, ball_id: str) -> None
    def clear(self) -> None
    def size(self) -> int                                     # bytes allocated
```

- `SimulationConfig` gets `trails: TrailSettings = field(default_factory=TrailSettings.from_env)`.
- `record` goes on with the current block only if it isn't full, the ids are the same, and its last row equals `before` as float32. Otherwise it starts one whose first row is `before`. Without balls, only `step` grows.
- Allocate `BLOCK_STEPS + 1` rows, and cut a block to its used rows (a copy) when it ends. After that, drop the oldest blocks while `size()` is above the limit, but never the current one.

- [ ] **Step 1: Write the failing tests.** Use the real engine: `run(engine, recorder, steps)` takes states around each `engine.step(1/60)`. `path(recorder, ball_id)` returns the connected pieces as pairs of points.

```python
def test_positions_are_exact(dims):             # 600 steps: every row equals the engine's position as float32; 600 pieces, without gaps
def test_full_block_continues_without_a_gap():  # 300 steps: 2 blocks, the second starts with the last row of the first
def test_added_ball_starts_its_own_trail():     # added at step 100: the old ball has 200 pieces at 200, the new one 100
def test_removed_ball_does_not_mix_up_others(dims):  # remove the first of 3: the other trails still equal their own balls' positions
def test_moved_ball_leaves_a_gap():             # update_entity_from_object with a new position: no piece is longer than one step of movement
def test_forgotten_ball():                      # its id is in no block; a new ball with that id only has new pieces; revision changed
def test_many_single_additions_use_little_memory():  # 50 balls added one per step in 2D: all blocks but the last hold < 60 kB together
def test_limit_drops_the_oldest():              # size() stays <= limit, the newest 256 steps are there, revision is unchanged
def test_limit_below_one_block_still_records():
def test_clear_keeps_counting_steps():          # no blocks, new revision, step unchanged
def test_no_balls_then_balls():
def test_blocks_only_have_recorded_rows():      # after 10 steps positions.shape[0] == 11

def test_settings_defaults_and_each_variable():
def test_wrong_numbers_warn_and_use_the_default():   # "many", "0", "-5", "nan", "2.5" for an int field
def test_settings_in_code_must_be_positive():        # ValueError
def test_settings_without_kivy():
```

  Extend `test_shows_the_defaults` in `test_env_example.py` with `TRAIL_ENV_VARS` and `str(getattr(TrailSettings(), field))`. `env.example` therefore says `4.0` for the tail.

- [ ] **Step 2: Run the three files.** Expected: FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run the full suite.** Expected: PASS.
- [ ] **Step 5: Measure.** Write a script in the scratchpad that times `engine.step` with and without `get_ball_states` and `record`, for 1,000 balls and 10 obstacles in 2D and 3D. Expected: recording adds less than 5%. Report the numbers.
- [ ] **Step 6: Commit** `feat(simulation): record the path of every ball`

---

### Task 5: Screen matrix, and hiding entities

**Files:**
- Modify: `physics_sim/core/viewport.py`, `physics_sim/core/renderer.py`, `physics_sim/simulation/simulator.py`, `physics_sim/ui/control_panel/display_controls.py`, `docs/UI.md`
- Test: `tests/test_viewport.py`, `tests/test_renderer_design.py`, `tests/test_entities_toggle.py`

**Interfaces:**
- Produces:
  - `Viewport.screen_matrix() -> np.ndarray`, shape (4, 4). For `x, y, _, w = matrix @ (*point, 1)`, with z = 0 in 2D, `(x / w, y / w)` is `to_screen(point)`.
  - `Renderer.show_entities: bool = True`, `Renderer.toggle_entities()`, and `Renderer.entities_needed: bool = False`, which draws them even if they are switched off.
  - `DisplayControls.on_entities_toggle`, `set_entities_enabled(bool)`, `entities_button` (`Entities: ON`), between Forces and Pause.

In 3D, `w` is `(distance + depth) / distance`. The lower limit in `project` never applies inside the box, so the matrix leaves it out. The simulator sets `entities_needed` to `add_mode or scene.is_editing` in `on_draw`. `E` is key 101.

- [ ] **Step 1: Write the failing tests**

```python
# test_viewport.py
def test_screen_matrix_agrees_with_to_screen(dims):   # 50 random points in the box; after orbit, zoom_by and set_region; atol 1e-6 px

# test_renderer_design.py
def test_hidden_entities_are_cleared():               # ("clear entities",) and no render call
def test_needed_entities_are_drawn_anyway():

# test_entities_toggle.py (run_checks)
def check_button_and_key():                           # "E" and the button switch, and the text follows
def check_shown_while_adding_and_selecting():         # off: drawn in Add Mode and in scene selection, hidden again after
def check_hidden_ball_can_be_clicked():               # paused: a click still loads it into the editor
```

- [ ] **Step 2: Run the three files.** Expected: FAIL.
- [ ] **Step 3: Implement**, and add Entities and `E` to `docs/UI.md`.
- [ ] **Step 4: Run the full suite.** Expected: PASS.
- [ ] **Step 5: Commit** `feat(ui): hide entities`

---

### Task 6: Drawing trails

**Files:**
- Create: `physics_sim/core/trail_renderer.py`, `physics_sim/rendering/trails/__init__.py`, `base.py`, `line.py`, `dots.py`, `fade.py`
- Modify: `physics_sim/core/renderer.py`, `physics_sim/core/__init__.py`, `physics_sim/rendering/layers.py`, `physics_sim/rendering/kivy_renderer.py`, `physics_sim/view_styles.py`, `physics_sim/ui/sections/viewport_section.py`, `physics_sim/simulation/simulator.py`, `env.example`
- Test: `tests/test_trail_drawing.py`, `tests/test_renderer_design.py`, `tests/test_view_styles.py`

**Interfaces:**
- Consumes: `ShownTrails`, `TrailHistory`, `TrailBlock`, `TrailSettings`, `Viewport.screen_matrix`.
- Produces:

```python
# core/trail_renderer.py
class TrailRenderer(ABC):
    """Draws the paths of balls in one style."""
    @classmethod
    @abstractmethod
    def get_name(cls) -> str: ...
    @abstractmethod
    def render(self, viewport: Viewport, trails: ShownTrails) -> None: ...
    @abstractmethod
    def clear(self) -> None: ...          # costs nothing if nothing is drawn

# core/renderer.py
Renderer.__init__(viewport, grid, forces, trails, entities, clock)
def render_frame(self, entities, sample_forces, trails: ShownTrails | None = None)  # None: no trails
def set_trails(self, trails: TrailRenderer) -> None      # clears the old part and uses this one
@abstractmethod
def set_trail_style(self, name: str) -> None

# rendering/trails/base.py
class ShaderTrails(TrailRenderer):
    def __init__(self, layers: Layers, settings: TrailSettings)
    pieces_sent: int                      # how many were given to the graphics card so far
    @classmethod
    @abstractmethod
    def get_style_shader(cls) -> str
        """GLSL that defines ``float piece_opacity(float step, float age)``, both in steps.
        It can use ``dot_steps`` and ``fade_steps``. Pieces with opacity 0 aren't drawn."""
    @classmethod
    def draws_dots(cls) -> bool           # False; with True, a piece is a dot at its start
```

- `KivyRenderer` and `ViewportSection` get `trails: TrailSettings | None = None` after `view`, and the simulator passes `config.trails`. `KivyRenderer` creates every style once, and `set_trail_style` picks one. Compiling them costs little, and switching doesn't leave old instructions behind.
- `ViewStyles.trails`, `TRAIL_STYLES = ("line", "dots", "fade")`, `VIEW_ENV_VARS["trails"] = "MLINPHYSICS_TRAIL_STYLE"`.
- Order of a frame: grid, forces, trails, entities. `Layers.trails` is directly below `entities`.

**How `ShaderTrails` works**
- A piece is a quad with the fields `start` (3), `end` (3), `corner` (2), `step` (1) and `color` (3). Put one `QuadMesh` after another, and only fill the newest one. Each holds up to `MAX_QUADS_PER_MESH` pieces, or a quarter of `max_pieces` if that is less, so that dropping one never empties the picture.
- Remember the key of the newest block that was sent and how many of its rows. Each frame, go on from there.
- Send everything again if `history.revision` or `colors` changed. Then collect blocks from the newest to the oldest until `max_pieces` are reached, and send them oldest first.
- Above `max_pieces`, remove the oldest whole mesh. Hide pieces older than the oldest step in the history with a uniform, so the picture doesn't depend on when it was last sent.
- The vertex shader gets the four rows of `screen_matrix` and the shown step. A piece at or after it is hidden, and the one that contains it ends at `mix(start, end, fraction)`.
- Widths are `dp(1.5)` for lines and `dp(1.6)` as the radius of dots, with one pixel of soft edge. `line` is opaque with round ends. `fade` has opacity `1 - age / fade_steps` and flat ends, because overlapping transparent ends would show as beads.
- Colors come from `color_to_rgba`. Scale them down if their luminance (0.299, 0.587, 0.114) is above 0.6, so that it is 0.6.

- [ ] **Step 1: Write the failing tests.** For pixels, draw `layers.trails` into an `Fbo` as `_pixels` in `test_entity_drawing.py` does. Use a small fake `TrailHistory`, which also proves that renderers only need the interface.

```python
# test_renderer_design.py: FakeTrails, and FakeRenderer.set_trail_style
def test_frame_draws_grid_then_forces_then_trails_then_entities():  # replaces the existing order test
def test_no_trails_clears_them():
def test_set_trails_clears_the_old_one():
# also: TrailRenderer in the abstract test, TRAIL_STYLES in the registered styles test, "clear trails" in the clear test

# test_view_styles.py: trails in the defaults, each variable and unknown values

# test_trail_drawing.py (run_checks), in 2D and 3D unless it says otherwise
def check_line_follows_the_path():        # pixels at to_screen of every recorded point have the color; a point 10 px beside has none
def check_gap_between_blocks():           # nothing is drawn between two blocks that don't touch
def check_trail_ends_at_the_shown_step(): # step 10.5 of a straight path: ink at 10.4, none at 10.8
def check_dots():                         # ink at steps 0, 6 and 12, none at 3 and 9 (long steps)
def check_fade():                         # opacity falls with age, and is 0 beyond fade_seconds
def check_fade_has_no_beads():            # straight path with 3 px steps: opacity along it only falls
def check_only_chosen_balls():            # only the ids in colors
def check_color_change():                 # new color on the next frame; a white ball's trail is visible on white
def check_only_new_pieces_are_sent():     # 1,000 balls, 20 steps, then 1 more: pieces_sent grows by at most one mesh
def check_camera_and_resizing_send_nothing():  # orbit, zoom, region 0x0 and back: pieces_sent unchanged, pixels equal a fresh renderer
def check_limit():                        # max_pieces 40_000: newest pieces drawn, oldest gone, at most 40_000 kept
def check_switching_styles():             # line -> dots -> line equals a fresh renderer with the same style
def check_every_frame_matches_a_fresh_renderer():   # adding rows in parts looks the same as all at once
def check_forgotten_and_dropped_blocks_disappear()
```

- [ ] **Step 2: Run the three files.** Expected: FAIL.
- [ ] **Step 3: Implement the interface and the fourth part of `Renderer`.** Run `test_renderer_design.py`. Expected: the fake-based tests PASS.
- [ ] **Step 4: Implement `ShaderTrails` and the three styles.**
- [ ] **Step 5: Run the full suite.** Expected: PASS.
- [ ] **Step 6: Commit** `feat(rendering): trails as lines, dots or fading tails`

---

### Task 7: Trails in the app

**Files:**
- Create: `physics_sim/scene/trail_choice.py`, `physics_sim/simulation/trail_controller.py`
- Modify: `physics_sim/simulation/simulator.py`, `physics_sim/ui/control_panel/display_controls.py`, `physics_sim/ui/control_panel/entity_editor.py`, `physics_sim/ui/sections/inventory_panel_section.py`, `physics_sim/ui/sections/viewport_section.py`, `docs/UI.md`
- Test: `tests/test_trail_choice.py`, `tests/test_trails_ui.py`

**Interfaces:**
- Consumes: `TrailRecorder`, `ShownTrails`, `Renderer.set_trail_style`, `SimClock.part`.
- Produces:

```python
# scene/trail_choice.py
TRAILS_OFF, TRAILS_ALL, TRAILS_CHOSEN = TRAIL_MODES = ("off", "all", "chosen")
class TrailChoice:
    mode: str = TRAILS_OFF
    chosen: set[str]
    def next_mode(self) -> None               # off -> all -> chosen -> off
    def is_on(self, ball_id: str) -> bool     # what the Trail button shows: True with "all", else whether it is chosen
    @property
    def can_choose(self) -> bool              # False with "all"
    def toggle(self, ball_id: str) -> None    # turning one on while off switches to "chosen"
    def forget(self, ball_id: str) -> None

# simulation/trail_controller.py
class TrailController:
    def __init__(self, simulator) -> None     # binds the panels' callbacks, as SceneController does
    recorder: TrailRecorder
    choice: TrailChoice
    def shown(self, entities: list[dict], step: float) -> ShownTrails | None   # None if off or nothing is chosen
    def clear(self) -> None                   # forgets what was recorded
    def forget(self, ball_id: str) -> None    # in the recorder and the choice
    def reset(self) -> None                   # clear(), and no chosen balls; the mode stays
    def handle_key(self, name: str) -> bool   # "t" is the next mode

# panels
DisplayControls: on_trails_toggle, on_trail_style_change, on_clear_trails   # no arguments
                 set_trail_mode(mode), set_trail_style(name), trails_button, trail_style_button, clear_trails_button
InventoryPanelSection.set_trail_choice(choice: TrailChoice, on_toggle: Callable[[str], None])
EntityEditorPanel.set_trail_choice(choice, on_toggle)
EntityEditorPanel.refresh_trail_button(), InventoryPanelSection.refresh_trail_buttons()
```

- `Simulator.trails: TrailController`. After each step it calls `trails.recorder.record(before, after)`.
- The shown step is `recorder.step - 1 + clock.part`, or `recorder.step` while paused or before the first step.
- `shown` takes its balls from the render data: those with an `enable_rotation` key are balls, as `TexturedEntities` already assumes. With Trails OFF it must return before looking at any entity.
- `reset()` is called by `_install_engine` and `clear_entities`. `_on_entity_editor_delete` calls `forget`.
- Button texts: `Trails: OFF`, `Trail style: LINE`, `Clear Trails`, `Trail: ON`. The order in the panel is in the spec. `T` is key 116.
- Trail buttons are only for balls, read ON and are disabled with ALL, and are missing on Inventory cards while selecting a scene. In the Entity Editor the button is only there in edit mode.

- [ ] **Step 1: Write the failing tests**

```python
# test_trail_choice.py
def test_modes_go_around():
def test_turning_one_on_while_off_switches_to_chosen():
def test_turning_one_off_keeps_the_mode():
def test_all_keeps_the_choice_for_later():        # chosen {"a"}, all: is_on("b"), toggle does nothing; back to chosen: only "a"
def test_forget():
def test_no_kivy():

# test_trails_ui.py (run_checks)
def check_recording_is_always_on():               # trails off for 100 steps, then ALL: ShownTrails has 100 steps of history
def check_off_looks_at_nothing():                 # shown([object()], 5.0) is None
def check_key_and_button_go_through_the_modes():
def check_style_button():                         # line -> dots -> fade -> line, on the button and in renderer.trails.get_name()
def check_start_style_comes_from_the_config():    # ViewStyles(trails="dots"): the button reads DOTS
def check_clear_trails():                         # no blocks; the next step starts a new one; works while paused
def check_trail_button_on_cards():                # chosen, mode CHOSEN; obstacles and selection mode have no button
def check_trail_button_in_the_editor():           # click a ball while paused, press it: the card shows ON too; none for obstacles or in Add Mode
def check_all_disables_the_trail_buttons():
def check_deleting_a_ball():                      # its trail and choice are gone, and the others stay
def check_switching_dimensions_and_clearing():    # nothing recorded, nothing chosen, mode and style stay
def check_16x_records_every_step():               # one frame at 16x: 16 pieces per ball
def check_shown_step():                           # 1/4x: rises by 0.25 per frame, and is whole while paused
def check_editing_a_color_changes_the_trail():
```

- [ ] **Step 2: Run both files.** Expected: FAIL.
- [ ] **Step 3: Implement.** In `docs/UI.md`, describe the controls, the Trail buttons and `T`.
- [ ] **Step 4: Run the full suite.** Expected: PASS.
- [ ] **Step 5: Look at it.** Run `uv run main.py`, add a ball that orbits `CentralGravity`, and check line, dots and fade in 2D and 3D, with entities hidden and at 1/16x and 16x. Report what you saw.
- [ ] **Step 6: Commit** `feat(ui): show the trails of all or chosen balls`

---

### Task 8: Trails in scene files

**Files:**
- Modify: `physics_sim/core/scene_data.py`, `physics_sim/core/__init__.py`, `physics_sim/scene/codec.py`, `physics_sim/scene/model.py`, `physics_sim/engines/numpy_engine/scene_io.py`, `physics_sim/simulation/trail_recorder.py`, `physics_sim/simulation/trail_controller.py`, `physics_sim/simulation/scene_controller.py`, `physics_sim/ui/scene_file_dialog.py`, `docs/UI.md`
- Test: `tests/test_scene_trails.py`, `tests/test_scene_codec.py`, `tests/test_scene_merge.py`, `tests/test_trail_recorder.py`

**Interfaces:**
- Consumes: `TrailRecorder`, `TrailChoice`, `TRAIL_MODES`.
- Produces:

```python
# core/scene_data.py
@dataclass
class SavedTrailBlock:
    steps_ago: int          # from its first row to when the scene was saved
    ids: list[str]
    positions: np.ndarray   # (rows, balls, dimensions), float32

@dataclass
class SavedTrails:
    chosen: list[str]
    blocks: list[SavedTrailBlock]
    mode: str | None = None    # only in full scenes

SceneData.trails: SavedTrails | None = None     # engines leave it empty
ImportReport.new_ids: dict[str, str]            # saved id -> id now, only those that changed
ImportReport.skipped_ids: list[str]

# TrailRecorder
def saved_blocks(self, ids: Iterable[str]) -> list[SavedTrailBlock]   # only these balls; no block without balls
def saved_size(self, ids: Iterable[str]) -> int                       # bytes of their positions
def load(self, blocks: list[SavedTrailBlock], ids: dict[str, str]) -> None
    """Add blocks that end now. ``ids`` maps saved ids to current ones, and others are left out."""

# TrailController
def save(self, ids: Iterable[str], kind: str) -> SavedTrails
def restore(self, saved: SavedTrails | None, ids: dict[str, str], replace: bool) -> None

# SceneController.save_to(path, kind, author="", include_trails=False)
# SceneFileDialog(..., trail_bytes: int = 0), .include_trails: bool, .trails_button (None if trail_bytes is 0)
# scene/model.py
def format_size(size: int) -> str    # "31 MB"; "0.4 MB" below 1 MB, at least "0.1 MB"
```

File keys: `trails/count`, `trails/chosen`, `trails/mode` (full scenes only), and for block i `trails/{i}/steps_ago`, `trails/{i}/ids`, `trails/{i}/positions`. All are missing if `SceneData.trails` is `None`.

`read_scene` raises `SceneFileError` if:
- a key is missing, unknown or has the wrong type;
- positions aren't float32 of shape (2 or more rows, as many as ids, dimensions), or aren't finite;
- an id is repeated in a block, or an id in a block or in `chosen` isn't a ball of the scene;
- `steps_ago` is smaller than the number of rows minus one;
- the mode is unknown, or is missing in a full scene.

Behavior:
- `load` sorts the new blocks in by their last step, keeps the current block last, applies the limit, and changes `revision`.
- Saving only includes ids that are balls in the exported scene, so deleted balls never get into a file.
- A full load calls `restore(..., replace=True)` after `_install_engine`, also without trails in the file. Then nothing is chosen and the mode stays.
- A merge adds the saved choice to the current one and doesn't change the mode. Its `ids` are all saved balls, without `skipped_ids`, changed by `new_ids`.
- The dialog has a button `Include trails: OFF`, with `(31 MB)` after it, below the author. It starts OFF each time.

- [ ] **Step 1: Write the failing tests**

```python
# test_scene_codec.py: round trip with trails in 2D and 3D, without trails no "trails/" key is in the file,
# and one MUTATION for each reason above
# test_scene_merge.py: new_ids and skipped_ids for a clash and for an entity out of bounds
# test_trail_recorder.py
def test_saved_and_loaded_blocks_are_the_same(dims):    # into a recorder at another step: they end at its step
def test_loading_with_other_ids():                      # renamed one kept, missing one left out
def test_trail_goes_on_after_loading():                 # next step: no gap between the loaded and the new pieces
def test_limit_applies_to_loaded_blocks():

# test_scene_trails.py (run_checks)
def check_full_round_trip():               # 2D and 3D: same paths, choice and mode; the file is loaded into a new Simulator
def check_off_by_default():                # save without pressing the button: the file has no trails
def check_button_shows_the_size():         # hidden when nothing is recorded, and when only obstacles are selected
def check_partial_only_has_selected_balls():
def check_merge_into_a_running_scene():    # clashing id: the trail belongs to the renamed ball, and the old one keeps its own; mode unchanged
def check_full_scene_without_trails():     # nothing recorded or chosen any more, and the mode stays
def check_deleted_chosen_ball_is_not_saved():  # and the file loads
def check_damaged_trails_change_nothing():     # error in the dialog; engine, recorder and choice as before
```

- [ ] **Step 2: Run the four files.** Expected: FAIL.
- [ ] **Step 3: Implement**, and describe saving trails in `docs/UI.md` under Scenes.
- [ ] **Step 4: Run the full suite.** Expected: PASS.
- [ ] **Step 5: Check old versions.** Save a scene with trails, then read it with `git worktree` at `main` and `read_scene`. Expected: it loads without an error. Remove the worktree.
- [ ] **Step 6: Commit** `feat(scene): save trails in scenes`

---

### Task 9: Docs, pictures and speed check

**Files:**
- Modify: `docs/rendering.md`, `docs/engine.md`, `docs/styles.md`, `docs/UI.md`, `docs/screenshots.py`, `docs/image/*.png`
- Test: `tests/test_docs.py`

- [ ] **Step 1: Extend the failing test.** Add `trails_{style}` for `TRAIL_STYLES` to `test_every_style_is_shown_in_2d_and_3d`. Run it. Expected: FAIL.
- [ ] **Step 2: Pictures.** In `screenshots.py`, `save_style` gets `show_trails: bool = False`: run the scene for 600 steps with a `TrailRecorder`, then draw with `ShownTrails` of all balls. Add one loop for `TRAIL_STYLES`. Run `uv run python docs/screenshots.py`, and look at the new pictures and at the Control Panel.
- [ ] **Step 3: Text.**
  - `styles.md`: a Trails section with a table like the others, the four numbers, and that the style can also be switched in the app.
  - `rendering.md`: `TrailRenderer` in the diagram, the table and the order of a frame; the file tree; that the shader uses `screen_matrix`; and how to add a trail style.
  - `engine.md`: `get_ball_states`, and that speed and trails are outside the engine.
  - `UI.md`: read it as a whole, so the parts added by earlier tasks fit together.
- [ ] **Step 4: Measure the whole app.** A script in the scratchpad runs `Simulator` with 1,000 balls and ALL at 1x for 60 s, in 2D and 3D, and prints the FPS and the 95th percentile of the frame time for the last 10 s. Expected: 60 FPS on the development computer. If it is less, profile and report it. Don't lower a default without asking.
- [ ] **Step 5: Run the full suite.** Expected: PASS.
- [ ] **Step 6: Commit** `docs: trails and speed`
