# Rendering
How the simulation gets on screen. For what the styles look like, see
[Styles](./styles.md).

# Design
The interfaces are in `physics_sim/core` and don't know about Kivy. The classes that
implement them with Kivy are in `physics_sim/rendering`.

```mermaid
flowchart TD
    Simulator -->|"entities, forces"| Renderer
    Renderer --> Viewport["Viewport<br>where things are on screen"]
    Renderer --> GridRenderer["GridRenderer<br>ruled, dots, minimal"]
    Renderer --> ForceRenderer["ForceRenderer<br>flow, arrows, heat"]
    Renderer --> EntityRenderer["EntityRenderer<br>textured"]
```

| In `core` | What it does |
|---|---|
| `Viewport` | Holds the screen region, the size of the simulation and the 3D camera. Converts between places in the simulation and on screen |
| `ForceField` | The force at any point right now, and how strong that is compared to the rest |
| `GridRenderer` | Draws the grid in one style |
| `ForceRenderer` | Draws a `ForceField` in one style |
| `EntityRenderer` | Draws balls and obstacles |
| `Renderer` | Has one of each, and decides what each one gets and when |

Rules that keep the parts independent:
- **Parts don't know each other.** They get everything they need as arguments.
- **All screen math is in `Viewport`.** Nothing else computes projections.
- **No object uses another one's private attributes.** `tests/test_renderer_design.py`
  fails if one does. The mixins of the physics engine still share private attributes with
  each other.

# A frame
`Renderer.render_frame(entities, sample_forces)` draws everything, in this order:

1. The **grid**. It only does something if `Viewport.revision` has changed.
2. The **forces**, if they are shown. `sample_forces` is the engine's
   `get_forces_render_data`, so the field is always the one of this frame.
3. The **entities**. They also get the force style's `tint_at`, which says what is drawn
   between the viewer and a point. This is how balls are tinted by the glass of the
   `heat` style without knowing about it. It is also why forces come first.

This is the order of the calls. What covers what on screen is decided by the layers.

# The Kivy part
```
physics_sim/rendering/
  kivy_renderer.py       creates the parts for the chosen styles
  layers.py              what to draw on, back to front
  background.py, selection_overlay.py
  grids/                 one class per style, based on ShaderGrid
  forces/                one class per style, based on KivyForceRenderer, which adds the
                         legend and the markers of forces
  entities/              all entities in one mesh
  shared/                QuadMesh, text and the colors for strength
```

Each part gets the `Layers` when it is created and adds its drawing to the ones it needs.
The `heat` style, for example, uses a layer below the grid for its map in 2D and one above
it for its glass in 3D.

Almost everything is drawn with `QuadMesh`: many quads with one shader, in as few draw
calls as possible. That is what keeps thousands of balls fast. Positions are computed for
all entities at once with NumPy, and shapes are cut out by the shader, so they are sharp at
any size.

# Adding a style
**A grid** is a class with a name and a piece of shader code that paints a surface:

```python
class ThickGrid(ShaderGrid):
    @classmethod
    def get_name(cls) -> str:
        return "thick"

    @classmethod
    def get_pattern_shader(cls) -> str:
        return """
void paint_grid(inout vec4 color, float strength) {
    paint(color, strength * 0.3 * lines(spacing, 3.0));
}
"""
```

**A force style** extends `KivyForceRenderer` with `draw_field`, `clear_field` and
`get_legend_colors`. `ArrowForces` is a short example.

Then, for both:
1. Add the class to the list in `grids/__init__.py` or `forces/__init__.py`.
2. Add its name to `GRID_STYLES` or `FORCE_STYLES` in `physics_sim/view_styles.py`, at the
   same position. The settings can't use the lists, because those need Kivy. A test checks
   that both agree.
3. Add it to `env.example` and [Styles](./styles.md), and run `docs/screenshots.py`.

The renderer and the simulator don't change.
