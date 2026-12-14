# Control Panel Tabs: Design

## Intent

The Control Panel has grown to a long list that has to be scrolled. Split it into tabs, and
let every style be changed there instead of with environment variables and a restart.

## Approaches

- **Three tabs: Style, Speed, Scene (chosen).** The switch of each thing is next to its style.
- **Four tabs, with View for what is shown.** Tidier, but showing trails and changing their
  style takes two tabs.

## Decided by the user

- Three tabs, as in the clickable prototype: Style with textures and force styles, Speed with
  paused or running, and Scene.

## The panel

| Tab | Contents |
|---|---|
| Style (first) | `Grid: ON` + style, `Forces: OFF` + style, `Trails: OFF` + style, `Entities: ON` + Clear Trails, and the texture of each kind of entity |
| Speed | A large `RUNNING` or `PAUSED` button, and the speed bar |
| Scene | 2D/3D, because switching empties the scene. Save and load |

- A style button shows the current style and goes to the next one when pressed: `ruled ›`.
- Below the tabs, always visible: `72 FPS · 2x · 5 balls, 1 circle` and the mode.
- `Add: OFF` and the type move to the top of the Entity Editor, where the new entity is set
  up. They are hidden while selecting a scene.
- No tab needs scrolling at the usual window size. They still can be scrolled in small windows.
- Keys don't change. Environment variables set the styles at the start.

## Parts

- `Tabs` in `ui/widgets.py`: names and one page at a time.
- `DisplayControls` is replaced by `StyleControls` and `SpeedControls`. `SceneControls` gets
  2D/3D.
- `StyleController` in `simulation` connects all style buttons to the renderer, as
  `TrailController` does for trails.
- `Renderer` gets `set_grid_style`, `set_force_style` and `set_texture`, next to
  `set_trail_style`.

## Non-goals

- Remembering styles after a restart, or saving them in scenes.
