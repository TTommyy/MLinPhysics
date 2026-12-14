"""Take all screenshots used in the docs, with the app's own code.

Run this after changing how something looks. It opens the app for a few seconds:
    uv run python docs/screenshots.py
"""

import os
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

# Show the defaults, not personal settings
for name in [n for n in os.environ if n.startswith("MLINPHYSICS_")]:
    del os.environ[name]
os.environ["MLINPHYSICS_HOME"] = tempfile.mkdtemp(prefix="mlinphysics-docs-")

from physics_sim.ui.utils import get_display_size  # noqa: E402

DISPLAY_SIZE = get_display_size()  # has to come before anything opens a window

import numpy as np  # noqa: E402
from kivy.clock import Clock  # noqa: E402
from kivy.core.window import Window  # noqa: E402
from kivy.graphics import ClearBuffers, ClearColor, Fbo  # noqa: E402
from PIL import Image  # noqa: E402

from physics_sim import (  # noqa: E402
    Ball,
    CentralGravityForce,
    CircleObstacle,
    DragForce,
    KivyRenderer,
    LinearGravityForce,
    NumpyPhysicsEngine,
    RectangleObstacle,
    SimulationConfig,
    Simulator,
    VortexForce,
)
from physics_sim.core import LayoutRegion, ShownTrails, Viewport  # noqa: E402
from physics_sim.simulation.trail_recorder import TrailRecorder  # noqa: E402
from physics_sim.textures import TEXTURE_STYLES, EntityTextures  # noqa: E402
from physics_sim.view_styles import (  # noqa: E402
    FORCE_STYLES,
    GRID_STYLES,
    TRAIL_STYLES,
    ViewStyles,
)

IMAGES = Path(__file__).parent / "image"
COLORS = [(214, 64, 69), (245, 166, 35), (46, 160, 110), (52, 120, 212), (240, 240, 245)]
STYLE_SIZE = (900, 520)
STYLE_BOUNDS = (14.0, 8.0, 7.0)
TRAIL_STEPS = 600
TIMESTEP = 1.0 / 60.0
APP_WIDTH = 1800  # pixels of the screenshot of the whole app
SECONDS_BEFORE_SCREENSHOT = 8.0


def add_entities(engine: NumpyPhysicsEngine, balls: int, speed: float = 0.0) -> None:
    random = np.random.default_rng(4)
    dims = engine.dimensions
    bounds = np.array(engine.bounds)
    depth = {"depth": 1.6} if dims == 3 else {}
    obstacles = [
        RectangleObstacle(
            position=(bounds * (0.80, 0.30, 0.12)[:dims]), width=2.2, height=1.2,
            color=(96, 112, 140), entity_id="box", **depth,
        ),
        CircleObstacle(
            position=(bounds * (0.22, 0.30, 0.13)[:dims]), radius=0.9, color=(150, 110, 70),
            entity_id="circle",
        ),
    ]  # fmt: skip
    for obstacle in obstacles:
        engine.add_entity(obstacle)
    placed = [(obstacle.position, 1.6) for obstacle in obstacles]
    while len(placed) < balls + len(obstacles):
        i = len(placed)
        radius = float(random.uniform(0.2, 0.42))
        position = random.uniform(radius + 0.1, bounds - radius - 0.1)
        if any(np.linalg.norm(position - p) < radius + r for p, r in placed):
            continue
        placed.append((position, radius))
        angle = random.uniform(-3.0, 3.0, 3)
        engine.add_entity(
            Ball(
                position,
                random.uniform(-speed, speed, dims),
                radius=radius,
                color=COLORS[i % len(COLORS)],
                enable_rotation=i % 2 == 0,
                orientation=angle if dims == 3 else float(angle[0]),
                entity_id=f"ball{i}",
            )
        )


# ------------------------------------------------------------------ styles
def record_trails(engine: NumpyPhysicsEngine) -> ShownTrails:
    """Run the scene for a while, and show the trails of all balls."""
    recorder = TrailRecorder(memory_limit=256_000_000)
    before = engine.get_ball_states()
    for _ in range(TRAIL_STEPS):
        engine.step(TIMESTEP)
        after = engine.get_ball_states()
        recorder.record(before, after)
        before = after
    colors = {data["id"]: data["color"] for data in engine.get_render_data()}
    return ShownTrails(recorder, colors, recorder.step, TIMESTEP)


def save_style(
    name: str,
    dims: int,
    view: ViewStyles | None = None,
    textures: EntityTextures | None = None,
    show_forces: bool = False,
    show_trails: bool = False,
) -> None:
    """Draw one scene without the rest of the app."""
    engine = NumpyPhysicsEngine(bounds=STYLE_BOUNDS[:dims])
    add_entities(engine, balls=14)
    middle = np.array(engine.bounds) / 2
    engine.add_force(CentralGravityForce(center=middle * (0.5, 1.2, 1.1)[:dims]))
    engine.add_force(VortexForce(center=middle * (1.4, 1.0, 1.0)[:dims]))
    trails = record_trails(engine) if show_trails else None

    seconds = iter(np.arange(0.0, 60.0, 1.0 / 60.0))
    viewport = Viewport(LayoutRegion(0, 0, *STYLE_SIZE), engine.bounds)
    if dims == 3:
        viewport.zoom_by(1.1)
    renderer = KivyRenderer(viewport, textures, view, clock=lambda: float(next(seconds)))
    renderer.show_forces = show_forces
    for _ in range(90):  # so that streaks have their full length
        renderer.render_frame(engine.get_render_data(), engine.get_forces_render_data, trails)

    canvas = Fbo(size=STYLE_SIZE, with_stencilbuffer=True)
    with canvas:
        ClearColor(1, 1, 1, 1)
        ClearBuffers()
    canvas.add(renderer.layers.root)
    canvas.draw()
    image = Image.frombytes("RGBA", STYLE_SIZE, canvas.pixels).convert("RGB")
    image = image.transpose(Image.Transpose.FLIP_TOP_BOTTOM)
    image.save(IMAGES / f"{name}_{dims}d.png", optimize=True)


def save_styles() -> None:
    for dims in (2, 3):
        for style in GRID_STYLES:
            save_style(f"grid_{style}", dims, view=ViewStyles(grid=style))
        for style in FORCE_STYLES:
            save_style(f"forces_{style}", dims, view=ViewStyles(forces=style), show_forces=True)
        for style in TRAIL_STYLES:
            save_style(f"trails_{style}", dims, view=ViewStyles(trails=style), show_trails=True)
        for style in TEXTURE_STYLES:
            save_style(f"texture_{style}", dims, textures=EntityTextures(*[style] * 4))


# ------------------------------------------------------------------ app
def window_image() -> Image.Image:
    with tempfile.TemporaryDirectory() as folder:
        path = Window.screenshot(name=str(Path(folder) / "app.png"))
        return Image.open(path).convert("RGB")


def save_app(dims: int) -> None:
    """Run the app for a while, then save the window and, in 2D, each panel."""
    config = SimulationConfig.from_screen_size(*DISPLAY_SIZE)
    bounds = (config.sim_width, config.sim_height, config.sim_depth)[:dims]
    engine = NumpyPhysicsEngine(bounds=bounds)
    add_entities(engine, balls=24, speed=5.0)
    middle = np.array(bounds) / 2
    if dims == 3:
        config.view = ViewStyles(forces="heat")
        engine.add_force(CentralGravityForce(center=middle * (0.6, 1.0, 1.1)))
        engine.add_force(VortexForce(center=middle * (1.4, 1.0, 1.0)))
    else:
        engine.add_force(LinearGravityForce())
        engine.add_force(VortexForce(center=middle * (1.2, 1.1)))
    engine.add_force(DragForce())
    simulator = Simulator(config, engine)

    def take(_dt: float) -> None:
        image = window_image()
        scale = APP_WIDTH / image.width
        small = image.resize((APP_WIDTH, round(image.height * scale)), Image.Resampling.LANCZOS)
        small.save(IMAGES / ("UI.png" if dims == 2 else "UI_3d.png"), optimize=True)
        if dims == 2:
            panels = {
                "viewport": simulator.viewport_section,
                "control_panel": simulator.control_section,
                "force_manager": simulator.force_manager_section,
                "energy_manager": simulator.energy_manager_section,
                "inventory_panel": simulator.inventory_section,
            }
            for name, panel in panels.items():
                left, bottom = panel.to_window(panel.x, panel.y)
                box = (left, image.height - bottom - panel.height, left + panel.width, image.height - bottom)
                image.crop([round(edge) for edge in box]).save(
                    IMAGES / f"{name}.png", optimize=True
                )
        simulator.stop()

    Clock.schedule_once(lambda _dt: simulator.on_key_press("f"), 0.5)
    Clock.schedule_once(take, SECONDS_BEFORE_SCREENSHOT)
    simulator.run()


if __name__ == "__main__":
    # Kivy can only run one app per process
    if len(sys.argv) > 1:
        {"styles": save_styles, "2d": lambda: save_app(2), "3d": lambda: save_app(3)}[sys.argv[1]]()
    else:
        for part in ("styles", "2d", "3d"):
            subprocess.run([sys.executable, __file__, part], check=True)
        print(f"Saved {len(list(IMAGES.glob('*.png')))} images in {IMAGES}")
