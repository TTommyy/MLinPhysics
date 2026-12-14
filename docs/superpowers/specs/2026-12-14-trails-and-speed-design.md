# Ball Trails and Simulation Speed: Design

## Intent

See the orbits of balls, as in plots of discrete dynamical systems, and control how fast
the simulation plays. Both are mainly for debugging: notice something odd, pause, turn on
a ball's trail, and see exactly how it got there. Or replay a scene slowly, with the same
physics.

## Goals

- Every ball's position is recorded after every physics step, so a trail that is turned on
  late still shows the past.
- Trails of all balls, or of chosen ones, in three styles: line, dots and fading tail.
- Balls and obstacles can be hidden, so that only the orbits are visible.
- Trails can be saved in scene files.
- A speed bar from 1/16x to 16x. Speed never changes the physics.
- Smooth at any speed: balls are drawn between steps, and 500,000 trail pieces on screen
  still leave room for 60 FPS.

## Non-goals

- Phase-space plots (position against velocity), or exporting trails to other formats.
- Rewinding the simulation, or going forward one step at a time.
- Trails of obstacles, which don't move.
- Reducing the number of points in long trails.
- Changing the physics step or the integrator.

## Anti-goals

- The same scene plays out differently at another speed.
- A trail shows places where the ball never was: ahead of the drawn ball, or a straight
  line to where the user moved it.
- The physics engine knows about trails, drawing or speed.

## Approaches

Where recording happens:
- **A separate recorder next to the simulator (chosen).** Works with any engine through one
  small method of `PhysicsEngine`.
- **Inside `NumpyPhysicsEngine`.** Slightly less copying, but each future engine would have
  to write it again.
- **Inside the renderer.** The least code, but it only sees drawn frames. At 16x it would
  miss 15 of every 16 points.

How trails are drawn:
- **Pieces stay on the graphics card (chosen).** Only new pieces are sent. Moving the 3D
  camera sends nothing.
- **Painted onto a picture that builds up.** Any length, but each camera move or resize
  repaints everything, and the fading style doesn't fit.

Playing slower:
- **Same step, drawn in between (chosen).**
- **A smaller step.** Simpler, but the Euler integrator gives different results with it.

## Decided by the user

- All three styles, configurable.
- Trails of all balls or of chosen balls.
- A switch that hides entities.
- The physics step stays fixed. Slower only means displayed slower.
- Recording is always on, with a limit of 256 MB that drops the oldest points.
- A separate recorder, and pieces that stay on the graphics card.
- Efficient, following the existing interfaces and folders, and configurable.

## Proposed by Claude

- **`Clear Trails`** forgets what was recorded, to start an orbit plot after a warm-up.
- A **Trail** switch in the Entity Editor too, not only on Inventory cards. With 1,000 balls
  the Inventory has 200 pages, and clicking the ball in the ViewPort is faster.
- Keys: `T` for trails, `E` for entities, `-` and `=` for slower and faster.
- Saving trails is off by default, and the dialog shows how much it adds.
- At most 500,000 pieces are drawn, newest first.

## The Control Panel

In Display Options, in this order. New controls are marked with `*`:

```
[ 2D/3D: 2D         ]
[ Grid: ON          ]
[ Forces: OFF       ]
[ Entities: ON      ] *
[ Trails: OFF       ] *   OFF -> ALL -> CHOSEN -> OFF
[ Trail style: LINE ] *   LINE -> DOTS -> FADE -> LINE
[ Clear Trails      ] *
[ Pause: OFF        ]
Speed: 1x             *
1/16 ─────●───── 16   *
```

- **Entities OFF** hides balls, obstacles and shadows. They are drawn anyway in Add Mode and
  while selecting a scene, because both need them. Clicking a hidden ball while paused still
  loads it into the Entity Editor.
- **Choosing balls:** cards of balls in the Inventory, and the Entity Editor when it edits a
  ball, have a button `Trail: ON` or `Trail: OFF`.
  - Turning one on while Trails is OFF switches to CHOSEN, so the click has a visible effect.
  - With ALL, these buttons read ON and are disabled. Going back to CHOSEN brings back the
    choice from before.
  - While selecting a scene, cards have no Trail button, because a click selects the card.
- **Speed** has nine stops: 1/16, 1/8, 1/4, 1/2, 1, 2, 4, 8 and 16. It can be changed while
  paused, and pausing doesn't change it.
- Under Status, `Speed: 16x` is what was chosen. If the computer can't keep up, it reads
  `Speed: 9.3x of 16x`, measured over the same second as the FPS.
- Style, Trails mode, Entities and speed keep their values when a scene is loaded or 2D/3D
  is switched, except as described under Scene files.
- The new keys are ignored while a text field has focus, like the others.

## Speed

`SimClock` in `simulation/sim_clock.py` has no Kivy and no engine in it. It turns the real
time since the last frame into a number of steps, and keeps the part of a step that is left
over.

- 1x is real time. Today one step runs per drawn frame, so at 75 FPS the simulation is 1.25
  times too fast.
- Balls are drawn between the last two states, at the part of a step that is left over. This
  blends positions and orientations, and delays what is shown by at most one step.
- A frame counts for at most 0.1 s of real time, so a pause of the window or a slow frame
  isn't caught up with a burst.
- Steps may take at most 12 ms per frame, but at least one step that is due always runs.
  What didn't fit is dropped, not saved up. The simulation then runs slower and stays
  responsive.
- **Pausing** shows the engine's actual state, so that clicking and editing match what is
  seen. The balls move by less than one step when that happens. After resuming, the next
  step is due at once.
- `simulation_time` grows by one timestep per step, as now. The energy plot is still sampled
  every 0.2 s of real time.

## Recording

`PhysicsEngine` gets one method, which must be cheap enough to call after every step:

```python
def get_ball_states(self) -> BallStates:
    """Ids, positions and orientations of all balls, as copies in the same order."""
```

`BallStates` is in `core` and holds a list of ids and two arrays. The simulator takes it
before and after each step, and uses both for blending and for recording.

`TrailRecorder` in `simulation/trail_recorder.py` stores positions as 32-bit floats in
blocks. A block is for a fixed list of balls and has up to 256 steps. Its first row is the
state **before** its first step. Pieces of a trail only connect rows inside one block. That
makes the difficult cases the same as the normal one:

| What happens | Result |
|---|---|
| A block is full | The next one starts with the row the last one ended with |
| A ball is added or removed | A new block with the new list starts |
| The editor moves a ball | The state before the step isn't the last recorded one, so a new block starts, and the trail has a gap instead of a false line |
| The limit is reached | The oldest blocks are dropped |

- A block that ends early gives back the memory it didn't use.
- A removed ball's trail is no longer shown. A new ball with the same id starts without one.
- Switching 2D/3D, replacing the scene, removing all entities and `Clear Trails` empty the
  recorder.
- Measured: copying positions takes 0.0005 ms per step for 1,000 balls, against 0.5 ms for
  the step. All of recording, including reading the states, should stay below 5% of a step.

## Drawing

`TrailRenderer` in `core/trail_renderer.py` is an interface like `GridRenderer`: a name,
`render` and `clear`. `Renderer` gets it as its fourth part. It calls it after the forces and
before the entities, with the viewport, the recorded trails, which balls to show in which
color, and the step that is shown. `core` defines what a renderer can read from recorded
trails, and `TrailRecorder` implements it. The renderer never sees the recorder's class.

```
rendering/trails/
  __init__.py   get_supported_trails(), the first one is the default
  base.py       pieces in meshes, and everything the styles share
  line.py       the whole path
  dots.py       one dot every few steps
  fade.py       the last seconds, getting fainter with age
```

- A style is a class with a name and a piece of shader code, like `ShaderGrid`. A new style
  is one class, its entry in the list, and its name in `TRAIL_STYLES` in `view_styles.py`.
- The style can be switched while running. The new one is filled from the recorded trails.
- Trails have their own layer, directly below the entities, and are never hidden by anything
  else in 3D. Lines are 1.5 px wide and sharp on high-density screens.
- A trail has its ball's color, darkened if it is too light to see on the white background.
  Editing the ball's color changes the trail too.

**What is sent to the card.** A piece is a quad that contains both of its ends in simulation
units, its step and its color. The shader places it on screen. `Viewport` stays the only
place with screen math: it gets a method that returns the matrix from simulation to screen
for 2D and 3D, and the shader only multiplies by it. It must agree with `to_screen`.

- Each frame only fills the newest mesh, or the next ones if there are many new pieces.
- When the limit is passed, the oldest whole mesh is dropped.
- Everything is sent again only if the shown balls, their colors or the style change, or
  after the recorder was emptied or loaded.
- The shader gets the step that is shown, including its fraction. It hides pieces after it
  and shortens the current one, so a trail always ends at its ball, also in slow motion.
- With Trails OFF, nothing is kept on the card and nothing is computed.

**Measured** on the development computer at 2400x1600, with one mesh refilled per frame:

| Pieces | Frame |
|---|---|
| 100,000 | 2.2 ms |
| 500,000 | 5.6 ms |
| 1,000,000 | 10.3 ms |

Sending 500,000 pieces at once takes 82-120 ms for that frame, so changing what is shown can
cost 5 to 7 frames at that size. 500,000 pieces take about 500 MB of main memory and 100 MB on
the card, only while they are shown.

## Settings

Environment variables, listed in `env.example`. Wrong values are logged and the default is
used, as for the existing ones.

| Variable | Default | |
|---|---|---|
| `MLINPHYSICS_TRAIL_STYLE` | `line` | Style at the start: line, dots or fade |
| `MLINPHYSICS_TRAIL_MEMORY_MB` | `256` | Limit of the recorder |
| `MLINPHYSICS_TRAIL_MAX_PIECES` | `500000` | Limit of what is drawn |
| `MLINPHYSICS_TRAIL_DOT_STEPS` | `6` | Steps between dots |
| `MLINPHYSICS_TRAIL_FADE_SECONDS` | `4` | Length of the fading tail, in simulated time |

The style is a field of `ViewStyles`. The numbers are in a new `TrailSettings`, which
`SimulationConfig` holds next to `view` and `textures`.

## Scene files

- The save dialog gets `Include trails: OFF`, with the size before compression next to it,
  for example `31 MB`. It is hidden if nothing was recorded. It starts OFF each time.
- A full scene saves the trails of all its balls, a partial scene those of the selected ones.
  Which balls were chosen is saved with them, and for full scenes also the Trails mode.
- New optional keys start with `trails/`: the mode, the chosen ids, and for each block its
  ids, its positions and how many steps before the save it started. `format_version` stays 1.
  Existing files load as before, and older versions of the app ignore the new keys.
- `SceneData` gets an optional field for this. The engine leaves it empty, and
  `SceneController` fills it from the recorder and gives it back to it.
- **Loading a full scene** replaces the recorded trails. If the file has trails, the chosen
  balls and the mode come from it too. If not, no balls are chosen and the mode stays.
- **Merging a partial scene** adds its trails so that they end now. Balls that got a new id
  keep their trail, and skipped balls lose it. `ImportReport` says which saved id became
  which. The mode doesn't change.
- If the trails are damaged, the file is invalid and nothing changes. Damaged means wrong
  shapes, numbers that aren't finite, or ids that aren't balls of the scene.
- The limits also apply to loaded trails.

## Testing

- **Speed:** for the same number of steps, the engine's state is exactly equal at 1/16x, 1x
  and 16x. `SimClock` is tested with made-up times, including slow frames and pausing.
- **Recorder:** every row of the table above, the limit, and exact positions against the
  engine.
- **Drawing:** the matrix against `to_screen` in 2D and 3D. Styles are drawn and checked by
  pixels, as the existing renderer tests do. One test counts what is sent, and fails if a
  frame or a camera move sends old pieces again.
- **Scenes:** save and load in 2D and 3D, merging with changed ids, files without trails, and
  damaged ones.
- **By hand:** 1,000 balls with ALL at 1x in 2D and 3D stays at 60 FPS on the development
  computer.

## Docs

- `UI.md`: controls, keys and saving trails.
- `rendering.md`: the fourth part, its layer, and how to add a trail style.
- `engine.md`: `get_ball_states`, and that speed and trails are outside the engine.
- `styles.md`: pictures of each trail style in 2D and 3D, made by `docs/screenshots.py`.

## Left to the builder

- How blocks, meshes and colors are stored, as long as the measured costs stay similar.
- The look of the speed bar within the existing widgets, and exact wording of messages.
- How light colors are darkened.
- The order of work. Speed and trails can be built and reviewed one after the other, speed
  first, because the shown step comes from the clock.
