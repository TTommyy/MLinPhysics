
![The app in 2D](./image/UI.png)

In 3D, with the `heat` force style:
![The app in 3D](./image/UI_3d.png)

# ViewPort (center)
- Main view on the simulation, in 2D or 3D
- `G` shows the grid, and `F` the force field with a legend for its strength

![View](./image/viewport.png)

# Control Panel (Left)
![View](./image/control_panel.png)

## Controls
- 2D or 3D
- Grid
- Forces
- Entities: hides balls, obstacles and shadows (`E`). They are drawn anyway in Add Mode and while selecting a scene, and a hidden ball can still be clicked while paused.
- Trails: the paths of balls. `OFF`, `ALL`, or `CHOSEN` for the balls whose Trail button is on (`T`).
  - Paths are always recorded, so a trail that is turned on late still shows the past.
  - Balls have a `Trail: ON` / `Trail: OFF` button on their card in the Inventory, and in the Entity Editor when you edit them. Turning one on while Trails is `OFF` switches to `CHOSEN`.
  - With `ALL` these buttons are disabled. Your choice comes back with `CHOSEN`.
- Trail style: `LINE` is the whole path, `DOTS` one dot every few steps, and `FADE` the last seconds, fainter with age
- Clear Trails: forgets the paths so far. Switching 2D/3D and loading a full scene do too, but a scene can bring its own (see [Scenes](#scenes)).
- Pause
- Speed: a bar with nine stops from 1/16x to 16x. It works while paused, and pausing doesn't change it.

## Debugs
- FPS
- Speed: `Speed: 16x`, or `Speed: 9.3x of 16x` when the computer can't keep up
- Entitys count

## Entity Editor
- Add Entity / Edit Parameters
- Place them by click on ViewPort
- `Trail` shows the path of the ball you edit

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
- `Trail` on a ball's card shows its path. Cards don't have it while selecting a scene, because a click selects the card.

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

Both save dialogs have an **Include trails** button if the paths of the saved balls were
recorded. It starts `OFF` each time and shows how much it adds before compression, for
example `(31 MB)`. The file then has the paths of the saved balls and which of them are
chosen. Full scenes also save the Trails mode.
- A full scene replaces the recorded paths, the choice and the mode. Without trails in the
  file, nothing is recorded or chosen any more, and the mode stays.
- A partial scene adds its paths so that they end now, and its choice. The mode stays.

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

# Styles
The grid, the force field and the entities can each be drawn in different styles. See
[Styles](./styles.md) for pictures of all of them and how to choose.

# Framework
The UI is built with [Kivy](https://kivy.org) (`kivy>=2.3.1`):
- `physics_sim/simulation/simulator.py` - `Simulator` (a `kivy.app.App`) owns the
  update loop (`kivy.clock.Clock`), input handling and data flow between the
  engine and the panels.
- `physics_sim/rendering/` - draws the simulation in the viewport. See
  [Rendering](./rendering.md) for how it is built.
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
| `E` | Toggle entities |
| `T` | Trails: off, all, chosen |
| `Space` | Pause / resume |
| `-` | One speed stop slower |
| `=` | One speed stop faster |
| Right drag (3D) | Orbit the camera |
| `Esc` | Close a scene dialog, leave scene selection, or leave Add Mode; otherwise quit |

Shortcuts are ignored while a text field has keyboard focus. Pressing `Enter` in an
Entity Editor field (edit mode) or a force parameter field saves the changes.
