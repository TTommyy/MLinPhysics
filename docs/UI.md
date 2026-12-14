
![View](./image/UI.png)

# ViewPort (center)
- Main view on the simulation
![View](./image/viewport.png)

# Control Panel (Left)
![View](./image/control_panel.png)

## Controls
- Pause
- Display Grid

## Debugs
- FPS
- Entitys count

## Entity Editor
- Add Entity / Edit Parameters
- Place them by click on ViewPort

# Force Manager (Top Center)

![View](./image/force_manager.png)

- Allows to activate/deactivate forces
- Allows to edit force parameters / calculations models

# Energy Manager (Bottom Center)
![View](./image/energy_manager.png)

- Displays Plots of Potential and Kinectc energy over time

# Inventory Panel (Right)
![View](./image/inventory_panel.png)
- Allows to see paramenters of all entities in simulation.

# Scenes
Scene files use the `.pscene` extension. The Scene group in the Control Panel has three
buttons:
- **Save Full Scene** saves every entity and force, with the simulation's bounds,
  settings and time.
- **Save Partial Scene...** opens selection mode. The Entity Editor panel changes to
  show the selection controls, and the simulation pauses until you finish. Select items
  in any of these ways:
  - click an entity in the ViewPort;
  - click an entity's card in the Inventory, which also lists obstacles while selecting;
  - click an active force's row in the Force Manager;
  - drag in the ViewPort to draw a circle. Every entity whose center is inside is added.
    In 3D the circle selects through the full depth.
- **Load Scene...** lists scene files, tagged FULL or PARTIAL.
  - A full scene replaces the current one, including its bounds and 2D/3D mode.
  - A partial scene merges into the current one at its saved positions. Entities outside
    the current bounds are skipped, clashing IDs get new ones, and a force that allows
    only one instance replaces the existing force of that type.
  - The simulation is paused after any load.

Save and load dialogs start in `<MLINPHYSICS_HOME>/scenes`. `MLINPHYSICS_HOME` is an
environment variable that defaults to `~/Documents/MLinPhysics`. The folder is created
when needed, and you can browse to any other folder.

Scene files store when they were saved and an optional author. The Author field starts
with the environment variable `MLINPHYSICS_AUTHOR`, or `author@mlinphysics.com` if it
isn't set, then with the last author used that session.

## Scenes view
The Entities/Scenes toggle at the top of the Inventory Panel switches to a list of every
save and load since the app started, newest first:

```
[LOADED] SceneName 12:28
[+] [PARTIAL SCENE] 31 entities, 2 forces
[Author] John Doe 11 April 2026
```

Saves have a blue background and loads a green one. Full scenes have a solid border and
partial scenes a dashed one.

The first line shows when that save or load happened, and the last shows when the file
was saved. Click the scene line to expand or collapse the breakdown by type. The
panel shows Entities while you select a partial scene.

# Settings
`env.example` lists every environment variable the app reads, with its default. Copy it
to `.env`, edit it, and start the app with `uv run --env-file .env main.py`.

# Grid and forces
Both have a style, set with an environment variable or with
`SimulationConfig(view=ViewStyles(grid="dots", forces="heat"))`.

| `MLINPHYSICS_GRID_STYLE` | |
|--------|---|
| `ruled` (default) | Fine, medium and strong lines, like engineering paper |
| `dots` | Dots where lines would cross |
| `minimal` | A few thin lines |

| `MLINPHYSICS_FORCES_STYLE` | |
|--------|---|
| `flow` (default) | Streaks that move along the force, faster where it is stronger |
| `arrows` | Arrows, longer and darker where the force is stronger |
| `heat` | Strength as color with contour lines in 2D, and as nested glass shells in 3D. Small arrows show the direction |

Forces are drawn as they are in each frame, for a 1 kg ball at rest. That leaves out
drag, which only acts on moving balls. The legend in the upper right corner shows the
strength: the force at its dark end, or more.

# Textures
Each kind of entity has its own texture style, set with an environment variable:

| Variable | Applies to |
|----------|------------|
| `MLINPHYSICS_BALL_TEXTURE` | Balls without rotation |
| `MLINPHYSICS_ROTATING_BALL_TEXTURE` | Balls with rotation enabled |
| `MLINPHYSICS_CIRCLE_TEXTURE` | Circle obstacles (spheres in 3D) |
| `MLINPHYSICS_RECTANGLE_TEXTURE` | Rectangle obstacles (boxes in 3D) |

The styles are `flat`, `matte` (the default), `glossy` and `glass`. For example:

```
MLINPHYSICS_BALL_TEXTURE=glossy MLINPHYSICS_RECTANGLE_TEXTURE=flat uv run main.py
```

In code, pass `SimulationConfig(textures=EntityTextures(ball="glossy"))`.

Balls with rotation enabled also get a two-tone pattern that turns with them, whatever
their style.

# Framework
The UI is built with [Kivy](https://kivy.org) (`kivy>=2.3.1`):
- `physics_sim/simulation/simulator.py` - `Simulator` (a `kivy.app.App`) owns the
  update loop (`kivy.clock.Clock`), input handling and data flow between the
  engine and the panels.
- `physics_sim/rendering/kivy_renderer.py` - `KivyRenderer` draws the grid,
  force field/overlays and entities with Kivy canvas instructions.
- `physics_sim/rendering/_force_flow.py`, `_force_arrows.py` and `_force_heat.py` - one
  force style each. `_force_glass.py` is the 3D part of `heat`.
- `physics_sim/rendering/_entity_batch.py` - draws all entities together with one
  shader. The texture styles it uses are defined in `physics_sim/textures.py`.
- `physics_sim/ui/sections/*` - one Kivy widget per panel. The viewport is a
  `StencilView`, so simulation drawing never paints over other panels. Panels with
  potentially long content (controls, entity editor, force editor, inventory cards)
  are scrollable, so every widget stays reachable at any window size.

All numeric values are displayed with two decimal places.

# Mouse & Keyboard
| Input | Action |
|-------|--------|
| Left click (Add Mode ON) | Place the entity configured in the Entity Editor |
| Left click (paused) | Select an entity and load it into the Entity Editor |
| Left click (selecting a scene) | Toggle the entity under the pointer |
| Left drag (selecting a scene) | Draw a circle that adds the entities inside it |
| `A` | Toggle Add Mode |
| `Tab` | Cycle entity type (Add Mode) |
| `G` | Toggle grid |
| `F` | Toggle the force field |
| `Space` | Pause / resume |
| Right drag (3D) | Orbit the camera |
| `Esc` | Close a scene dialog, leave scene selection, or leave Add Mode; otherwise quit |

Shortcuts are ignored while a text field has keyboard focus. Pressing `Enter` in an
Entity Editor field (edit mode) or a force parameter field saves the changes.
