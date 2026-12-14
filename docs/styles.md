# Styles
Choose styles with environment variables. [`env.example`](../env.example) lists them all
with their defaults. Copy it to `.env`, edit it, and start the app with:

```
uv run --env-file .env main.py
```

In code, use the config instead:

```python
SimulationConfig(
    view=ViewStyles(grid="dots", forces="heat"),
    textures=EntityTextures(ball="glossy"),
)
```

Any grid works with any force style and any texture. An unknown name is logged and the
default is used.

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
