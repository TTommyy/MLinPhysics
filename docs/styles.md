# Styles
Choose styles with environment variables. [`env.example`](../env.example) lists them all
with their defaults. Copy it to `.env`, edit it, and start the app with:

```
uv run --env-file .env main.py
```

In code, use the config instead:

```python
SimulationConfig(
    view=ViewStyles(grid="dots", forces="heat", trails="fade"),
    trails=TrailSettings(fade_seconds=8.0),
    textures=EntityTextures(ball="glossy"),
)
```

Any grid works with any force style, any trail style and any texture. An unknown name or a
wrong number is logged and the default is used.

# Grid
`MLINPHYSICS_GRID_STYLE`. Press `G` to show or hide it.

| | 2D | 3D |
|---|---|---|
| `ruled` (default): fine, medium and strong lines, like engineering paper | ![](./image/grid_ruled_2d.png) | ![](./image/grid_ruled_3d.png) |
| `dots`: dots where lines would cross | ![](./image/grid_dots_2d.png) | ![](./image/grid_dots_3d.png) |
| `minimal`: a few thin lines | ![](./image/grid_minimal_2d.png) | ![](./image/grid_minimal_3d.png) |

# Forces
`MLINPHYSICS_FORCES_STYLE`. Press `F` to show or hide them.

| | 2D | 3D |
|---|---|---|
| `flow` (default): streaks that move along the force, faster where it is stronger | ![](./image/forces_flow_2d.png) | ![](./image/forces_flow_3d.png) |
| `arrows`: longer and darker where the force is stronger | ![](./image/forces_arrows_2d.png) | ![](./image/forces_arrows_3d.png) |
| `heat`: strength as color with contour lines in 2D, and as nested glass shells in 3D. Small arrows show the direction | ![](./image/forces_heat_2d.png) | ![](./image/forces_heat_3d.png) |

Forces are drawn as they are in each frame, for a 1 kg ball at rest. That leaves out drag,
which only acts on moving balls. The legend in the upper right corner shows the strength:
its dark end stands for the force written next to it, or more.

# Trails
`MLINPHYSICS_TRAIL_STYLE` is the style at the start. The `Trail style` button in the Control
Panel switches it while the app runs. Press `T` to show the trails of all balls, of chosen
ones, or none.

| | 2D | 3D |
|---|---|---|
| `line` (default): the whole path | ![](./image/trails_line_2d.png) | ![](./image/trails_line_3d.png) |
| `dots`: one dot every few steps, so they are farther apart where the ball was faster | ![](./image/trails_dots_2d.png) | ![](./image/trails_dots_3d.png) |
| `fade`: the last seconds, fainter with age | ![](./image/trails_fade_2d.png) | ![](./image/trails_fade_3d.png) |

A trail has the color of its ball, darker if it would be hard to see on white.

| Variable | Default | |
|----------|---------|---|
| `MLINPHYSICS_TRAIL_DOT_STEPS` | 6 | Steps between two dots |
| `MLINPHYSICS_TRAIL_FADE_SECONDS` | 4 | Length of the fading tail, in simulated time |
| `MLINPHYSICS_TRAIL_MEMORY_MB` | 256 | Memory for the recorded paths, shown or not. Above it, the oldest part is forgotten. The default is enough for 1,000 balls for about 9 minutes at 1x in 2D, and 6 in 3D |
| `MLINPHYSICS_TRAIL_MAX_PIECES` | 500000 | Most pieces drawn, the newest ones. A piece is the path of one ball in one step. While they are shown, 500,000 take about 500 MB of memory and 100 MB on the graphics card |

# Textures
Each kind of entity has its own setting:

| Variable | Applies to |
|----------|------------|
| `MLINPHYSICS_BALL_TEXTURE` | Balls without rotation |
| `MLINPHYSICS_ROTATING_BALL_TEXTURE` | Balls with rotation enabled |
| `MLINPHYSICS_CIRCLE_TEXTURE` | Circle obstacles (spheres in 3D) |
| `MLINPHYSICS_RECTANGLE_TEXTURE` | Rectangle obstacles (boxes in 3D) |

| | 2D | 3D |
|---|---|---|
| `flat` | ![](./image/texture_flat_2d.png) | ![](./image/texture_flat_3d.png) |
| `matte` (default) | ![](./image/texture_matte_2d.png) | ![](./image/texture_matte_3d.png) |
| `glossy` | ![](./image/texture_glossy_2d.png) | ![](./image/texture_glossy_3d.png) |
| `glass` | ![](./image/texture_glass_2d.png) | ![](./image/texture_glass_3d.png) |

Balls with rotation enabled also get a two-tone pattern that turns with them, whatever
their style.

# Updating the pictures
All pictures in these docs are taken by a script. Run it after changing how something
looks. It opens the app for a few seconds:

```
uv run python docs/screenshots.py
```
