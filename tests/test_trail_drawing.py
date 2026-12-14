"""What trails look like on screen, checked on the rendered pixels."""

import pytest
from scene_ui_support import check_names, run_checks

SCRIPT = r"""
import numpy as np
from kivy.graphics import ClearBuffers, ClearColor, Fbo

from physics_sim import KivyRenderer, NumpyPhysicsEngine, SimulationConfig, Simulator
from physics_sim.core import LayoutRegion, ShownTrails, TrailBlock, TrailHistory, Viewport
from physics_sim.trail_settings import TrailSettings
from physics_sim.view_styles import TRAIL_STYLES, ViewStyles

SIZE = (480, 360)
BOUNDS = (12.0, 8.0, 6.0)
RED = (180, 0, 60)  # without green, so that green shows the opacity on white
BLUE = (0, 0, 200)
LARGEST_MESH = 16384


class FakeHistory(TrailHistory):
    def __init__(self, *blocks):
        self.recorded = list(blocks)
        self.changes = 0

    @property
    def revision(self):
        return self.changes

    def blocks(self):
        return list(self.recorded)


def _renderer(dims, style="line", **settings):
    viewport = Viewport(LayoutRegion(0, 0, *SIZE), BOUNDS[:dims])
    return KivyRenderer(viewport, view=ViewStyles(trails=style), trails=TrailSettings(**settings))


def _no_forces(points):
    return {"vector_field": np.zeros_like(points), "overlays": []}


def _render(renderer, history, step, colors=None, timestep=1 / 60):
    colors = {"a": RED} if colors is None else colors
    renderer.render_frame([], _no_forces, ShownTrails(history, colors, step, timestep))


def _pixels(renderer):
    fbo = Fbo(size=SIZE, with_stencilbuffer=True)
    with fbo:
        ClearColor(1, 1, 1, 1)
        ClearBuffers()
    fbo.add(renderer.layers.trails)
    fbo.draw()
    pixels = np.frombuffer(fbo.pixels, dtype=np.uint8).reshape(SIZE[1], SIZE[0], 4)
    fbo.remove(renderer.layers.trails)
    return pixels[..., :3].astype(int)


def _draw(dims, history, step, style="line", colors=None, timestep=1 / 60, **settings):
    renderer = _renderer(dims, style, **settings)
    _render(renderer, history, step, colors, timestep)
    return renderer, _pixels(renderer)


def _at(pixels, places):
    x, y = np.floor(places).astype(int).T
    return pixels[y, x]


def _opacity(renderer, pixels, points):
    "Of a red trail, at points of the simulation"
    return 1.0 - _at(pixels, renderer.viewport.to_screen(points))[:, 1] / 255.0


def _straight(steps, dims):
    "Places at these steps, or parts of steps, of a ball that moves about 25 px per step"
    start = np.array((0.8, 1.0, 0.7))[:dims]
    per_step = np.array((0.68, 0.37, 0.24))[:dims]
    return start + np.asarray(steps, dtype=float)[:, None] * per_step


def _curve(steps, dims):
    "A spiral that looks different when it is mirrored, turned or swapped"
    angle = 0.22 * np.asarray(steps, dtype=float)
    radius = 0.9 + 0.1 * np.asarray(steps)
    places = (5.0 + radius * np.cos(angle), 3.2 + radius * np.sin(angle), 1.0 + 0.12 * steps)
    return np.stack(places[:dims], axis=-1)


def _block(key, first_step, *paths, ids="abcdefgh"):
    "One path (rows, dims) per ball"
    positions = np.stack(paths, axis=1).astype(np.float32)
    return TrailBlock(key, first_step, list(ids[: len(paths)]), positions)


def check_line_follows_the_path():
    for dims in (2, 3):
        points = _curve(np.arange(25), dims)
        renderer, pixels = _draw(dims, FakeHistory(_block(0, 0, points)), 24.0)
        assert (_at(pixels, renderer.viewport.to_screen(points[:-1])) == RED).all(), dims
        between = (points[:-1] + points[1:]) / 2
        assert (_at(pixels, renderer.viewport.to_screen(between)) == RED).all(), dims
        places = renderer.viewport.to_screen(points)
        along = places[1:] - places[:-1]
        across = np.stack([-along[:, 1], along[:, 0]], axis=1)
        across *= 10.0 / np.linalg.norm(across, axis=1, keepdims=True)
        for side in (-1, 1):
            beside = places[:-1] + side * across
            from_path = np.linalg.norm(beside[:, None] - places[None], axis=2).min(axis=1)
            clear = from_path > 8.0  # the 3D view squeezes the spiral together in places
            assert clear.sum() >= 12, (dims, side, from_path)
            assert (_at(pixels, beside[clear]) == 255).all(), (dims, side)


def check_line_width():
    # 1.5 dp, with a soft edge
    from kivy.metrics import dp

    path = np.array([(1.0, 4.0), (11.0, 4.0)])
    renderer, pixels = _draw(2, FakeHistory(_block(0, 0, path)), 1.0)
    x, _ = renderer.viewport.to_screen(np.array((6.0, 4.0)))
    covered = (1.0 - pixels[:, int(x), 1] / 255.0).sum()
    assert abs(covered - dp(1.5)) < 0.15, covered


def check_gap_between_blocks():
    for dims in (2, 3):
        history = FakeHistory(
            _block(0, 0, _straight(np.arange(5), dims)),
            _block(1, 4, _straight(np.arange(9, 14), dims)),
        )
        renderer, pixels = _draw(dims, history, 8.0)
        drawn = _opacity(renderer, pixels, _straight([1.5, 3.5, 9.5, 12.5], dims))
        assert (drawn == 1.0).all(), (dims, drawn)
        gap = _opacity(renderer, pixels, _straight(np.arange(4.3, 8.8, 0.2), dims))
        assert (gap == 0.0).all(), (dims, gap)


def check_trail_ends_at_the_shown_step():
    # Steps too large for a 32-bit float too
    for dims in (2, 3):
        for first in (0, 7, -20, 30_000_000):
            history = FakeHistory(_block(0, first, _straight(np.arange(15), dims)))
            renderer, pixels = _draw(dims, history, first + 10.5)
            drawn = _opacity(renderer, pixels, _straight([0.1, 5.5, 9.6, 10.4], dims))
            assert (drawn == 1.0).all(), (dims, first, drawn)
            hidden = _opacity(renderer, pixels, _straight([10.8, 11.5, 13.0], dims))
            assert (hidden == 0.0).all(), (dims, first, hidden)
            # It moves on without new rows
            _render(renderer, history, first + 12.0)
            drawn = _opacity(renderer, _pixels(renderer), _straight([10.8, 11.8, 12.4], dims))
            assert drawn.tolist() == [1.0, 1.0, 0.0], (dims, first, drawn)


def check_dots():
    for dims in (2, 3):
        # A block that starts between two dots keeps to the same steps
        for first, every, settings in (
            (0, 6, {}), (3, 6, {}), (-20, 6, {}), (30_000_001, 6, {}), (0, 4, {"dot_steps": 4}),
            (0, 1, {"dot_steps": 1}),
        ):  # fmt: skip
            history = FakeHistory(_block(0, first, _straight(np.arange(15), dims)))
            renderer, pixels = _draw(dims, history, first + 13.5, "dots", **settings)
            rows = np.arange(14)
            opacity = _opacity(renderer, pixels, _straight(rows, dims))
            expected = (first + rows) % every == 0
            assert (opacity == expected).all(), (dims, first, every, opacity)
            between = _opacity(renderer, pixels, _straight(rows + 0.5, dims))
            assert (between == 0.0).all(), (dims, first, every, between)


def check_dot_size():
    # 1.6 dp is the radius
    from kivy.metrics import dp

    history = FakeHistory(_block(0, 0, _straight(np.arange(3), 2)))
    _, pixels = _draw(2, history, 1.5, "dots")
    area = (1.0 - pixels[..., 1] / 255.0).sum()
    assert abs(area / (np.pi * dp(1.6) ** 2) - 1.0) < 0.1, area


def check_fade():
    for dims in (2, 3):
        for seconds, timestep, length in ((0.2, 1 / 60, 12), (0.2, 1 / 40, 8), (0.1, 1 / 60, 6)):
            history = FakeHistory(_block(0, 5, _straight(np.arange(15), dims)))
            renderer, pixels = _draw(
                dims, history, 5 + 13.75, "fade", timestep=timestep, fade_seconds=seconds
            )
            rows = np.arange(13)
            opacity = _opacity(renderer, pixels, _straight(rows + 0.5, dims))
            expected = np.maximum(0.0, 1.0 - (13.75 - rows) / length)
            np.testing.assert_allclose(opacity, expected, atol=0.01, err_msg=f"{dims} {length}")
            assert (opacity[13.75 - rows >= length] == 0.0).all()


def check_fade_has_no_beads():
    for dims in (2, 3):
        viewport = _renderer(dims).viewport
        start, end = np.array((2.0, 2.0, 1.0))[:dims], np.array((10.0, 5.0, 4.0))[:dims]
        a, b = viewport.to_screen(np.stack([start, end]))
        steps = int(np.linalg.norm(b - a) / 3.0)  # 3 px each
        path = start + np.linspace(0.0, 1.0, steps + 1)[:, None] * (end - start)
        history = FakeHistory(_block(0, 0, path))
        _, pixels = _draw(dims, history, float(steps), "fade", fade_seconds=steps / 60)

        on_line = a + np.linspace(0.03, 0.97, 1500)[:, None] * (b - a)
        places = np.unique(np.floor(on_line), axis=0) + 0.5
        direction = (b - a) / np.linalg.norm(b - a)
        offset = places - a
        away = np.abs(offset[:, 0] * direction[1] - offset[:, 1] * direction[0])
        places = places[away < 0.8]
        places = places[np.argsort((places - a) @ direction)]
        green = _at(pixels, places)[:, 1]
        assert len(green) > 100 and green[0] > 240 and green[-1] < 15
        assert np.diff(green).max() <= 1, (dims, np.diff(green).max())


def check_only_chosen_balls():
    for dims in (2, 3):
        paths = [_straight(np.arange(10), dims) + offset for offset in (0.0, 1.0, 2.0)]
        history = FakeHistory(_block(0, 0, *paths, ids=["a", "", "c"]))
        colors = {"c": BLUE, "missing": RED}
        renderer, pixels = _draw(dims, history, 9.0, colors=colors)
        to_screen = renderer.viewport.to_screen
        assert (_at(pixels, to_screen(paths[2][1:-1])) == BLUE).all()
        for path in paths[:2]:
            assert (_at(pixels, to_screen(path[1:-1])) == 255).all()
        _render(renderer, history, 9.0, {"c": BLUE, "a": RED})
        pixels = _pixels(renderer)
        assert (_at(pixels, to_screen(paths[0][1:-1])) == RED).all()
        assert (_at(pixels, to_screen(paths[1][1:-1])) == 255).all()
        assert (_at(pixels, to_screen(paths[2][1:-1])) == BLUE).all()
        _render(renderer, history, 9.0, {})
        assert (_pixels(renderer) == 255).all()


def check_color_change():
    for dims in (2, 3):
        path = _straight(np.arange(10), dims)
        history = FakeHistory(_block(0, 0, path))
        colors = {"a": list(RED)}
        renderer = _renderer(dims)
        for color, shown in (
            (RED, RED),
            (BLUE, BLUE),
            ((255, 255, 255), (153, 153, 153)),  # light colors are darkened
            ((255, 255, 0), (173, 173, 0)),
            (None, (128, 128, 128)),
        ):
            if color is None:
                colors["a"] = None
            else:
                colors["a"][:] = color  # colors can change in place
            _render(renderer, history, 9.0, colors)
            drawn = _at(_pixels(renderer), renderer.viewport.to_screen(path[1:-1]))
            assert np.abs(drawn - shown).max() <= 1, (dims, color, drawn)


def _crowd(steps, first=0, balls=1000):
    "Balls in ten rows that all move right, 7 px per step"
    x = 0.3 + 0.175 * (first + np.arange(steps + 1))
    y = 1.0 + 0.6 * (np.arange(balls) % 10)
    positions = np.stack(np.broadcast_arrays(x[:, None], y[None]), axis=-1)
    return TrailBlock(0, first, [f"b{i}" for i in range(balls)], positions.astype(np.float32))


CROWD_COLORS = {f"b{i}": RED for i in range(1000)}


def _first_rows(block, rows):
    return TrailBlock(block.key, block.first_step, block.ids, block.positions[:rows])


def check_only_new_pieces_are_sent():
    for dims in (2, 3):
        block = _crowd(60)
        if dims == 3:
            positions = np.concatenate([block.positions, block.positions[..., :1] * 0.3], axis=2)
            block = TrailBlock(0, 0, block.ids, positions)
        for style in TRAIL_STYLES:
            renderer = _renderer(dims, style)
            history = FakeHistory(_first_rows(block, 21))
            _render(renderer, history, 20.0, CROWD_COLORS)
            assert renderer.trails.pieces_sent == 20_000
            for rows in range(22, 50):
                before = renderer.trails.pieces_sent
                history.recorded = [_first_rows(block, rows)]
                _render(renderer, history, rows - 1.0, CROWD_COLORS)
                sent = renderer.trails.pieces_sent - before
                # The part of a mesh that was free, and sometimes the start of the next one
                assert 1000 <= sent <= LARGEST_MESH + 1000, (dims, style, rows, sent)
                if rows == 22:
                    assert sent <= LARGEST_MESH
            before = renderer.trails.pieces_sent
            for step in (48.0, 48.3, 47.5):
                _render(renderer, history, step, CROWD_COLORS, timestep=1 / 30)
            assert renderer.trails.pieces_sent == before


def check_camera_and_resizing_send_nothing():
    for dims in (2, 3):
        history = FakeHistory(_block(0, 0, _curve(np.arange(25), dims)))
        for style in TRAIL_STYLES:
            renderer = _renderer(dims, style)
            _render(renderer, history, 23.5)
            sent = renderer.trails.pieces_sent
            before = _pixels(renderer)

            def assert_like_fresh():
                _render(renderer, history, 23.5)
                fresh = _renderer(dims, style)
                for name in ("azimuth", "elevation", "zoom"):
                    setattr(fresh.viewport, name, getattr(renderer.viewport, name))
                region = renderer.viewport.region
                fresh.set_region(region.left, region.bottom, region.width, region.height)
                _render(fresh, history, 23.5)
                assert (_pixels(renderer) == _pixels(fresh)).all(), (dims, style)

            renderer.viewport.orbit(0.8, 0.3)
            assert_like_fresh()
            renderer.viewport.zoom_by(0.7)
            assert_like_fresh()
            renderer.set_region(40, 30, 300, 200)
            assert_like_fresh()
            assert (_pixels(renderer) != before).any()
            renderer.set_region(0, 0, 0, 0)
            _render(renderer, history, 23.5)
            renderer.set_region(0, 0, *SIZE)
            assert_like_fresh()
            assert renderer.trails.pieces_sent == sent, (dims, style)


def _drawn_steps(renderer, block):
    "Which steps of _crowd have ink"
    middle = (block.positions[:-1, :10] + block.positions[1:, :10]) / 2
    pixels = _pixels(renderer)
    ink = [_opacity(renderer, pixels, row.astype(float)).min() == 1.0 for row in middle]
    return np.flatnonzero(ink)


def check_limit():
    block = _crowd(60)
    for rows_per_frame in (1, 7, 25, 60):
        renderer = _renderer(2, max_pieces=40_000)
        history = FakeHistory()
        rows = 1
        while rows < 61:
            rows = min(61, rows + rows_per_frame)
            history.recorded = [_first_rows(block, rows)]
            _render(renderer, history, rows - 1.0, CROWD_COLORS)
            steps = _drawn_steps(renderer, block)
            # 1,000 pieces per step, in four meshes of 10,000
            newest = np.arange(rows - 1 - len(steps), rows - 1)
            assert steps.tolist() == newest.tolist(), (rows_per_frame, rows, steps)
            assert min(rows - 1, 30) <= len(steps) <= 40, (rows_per_frame, rows, len(steps))
    fresh = _renderer(2, max_pieces=40_000)
    _render(fresh, history, 60.0, CROWD_COLORS)
    assert _drawn_steps(fresh, block).tolist() == list(range(20, 60))
    assert fresh.trails.pieces_sent == 40_000


def check_limit_below_one_step():
    paths = [_straight(np.arange(6), 2) + (0.0, 0.8 * i) for i in range(3)]
    history = FakeHistory(_block(0, 0, *paths))
    colors = dict.fromkeys("abc", RED)
    renderer, pixels = _draw(2, history, 5.0, colors=colors, max_pieces=2)
    ink = [_opacity(renderer, pixels, (path[:-1] + path[1:]) / 2) for path in paths]
    assert np.array(ink).sum() == 2.0
    assert np.array(ink)[:, -1].sum() == 2.0


def check_switching_styles():
    for dims in (2, 3):
        history = FakeHistory(_block(0, 0, _curve(np.arange(25), dims)))
        fresh = {style: _draw(dims, history, 23.5, style)[1] for style in TRAIL_STYLES}
        assert len({image.tobytes() for image in fresh.values()}) == len(TRAIL_STYLES)
        renderer = _renderer(dims)
        for style in ("line", "dots", "line", "fade", "dots", "line"):
            renderer.set_trail_style(style)
            assert renderer.trails.get_name() == style
            assert (_pixels(renderer) == 255).all()
            _render(renderer, history, 23.5)
            assert (_pixels(renderer) == fresh[style]).all(), (dims, style)


def _blocks_for_growing(dims):
    "Blocks with different balls, gaps, and several that end between two frames"
    blocks, step = [], 0
    for key, (rows, balls) in enumerate([(13, "ab"), (4, "abc"), (2, "bc"), (9, "cab"), (14, "a")]):
        steps = np.arange(step, step + rows)
        paths = [_curve(steps, dims) * 0.9 + 0.3 * "abc".index(ball) for ball in balls]
        blocks.append(_block(key, step, *paths, ids=balls))
        step += rows - 1
    return blocks


def _until(blocks, step):
    "What was recorded up to a step"
    return [_first_rows(b, step - b.first_step + 1) for b in blocks if b.first_step < step]


def check_every_frame_matches_a_fresh_renderer():
    colors = {"a": RED, "b": BLUE, "c": (20, 130, 40)}
    for dims in (2, 3):
        blocks = _blocks_for_growing(dims)
        last = blocks[-1].first_step + len(blocks[-1].positions) - 1
        for style in TRAIL_STYLES:
            for steps in (1, 3, 7, 16):
                # 72 pieces, in meshes of 25
                settings = {"max_pieces": 100, "dot_steps": 2, "fade_seconds": 0.4}
                renderer = _renderer(dims, style, **settings)
                history = FakeHistory()
                for step in [*range(1, last, steps), last]:
                    history.recorded = _until(blocks, step)
                    _render(renderer, history, step - 0.4, colors)
                    _, fresh = _draw(dims, history, step - 0.4, style, colors, **settings)
                    assert (fresh != 255).any()
                    assert (_pixels(renderer) == fresh).all(), (dims, style, steps, step)


def check_forgotten_and_dropped_blocks_disappear():
    for dims in (2, 3):
        steps = np.arange(14)
        blocks = [
            _block(key, first, _straight(steps[first : first + 5], dims), ids="a")
            for key, first in enumerate((0, 4, 8))
        ]
        middle = _straight(steps[:12] + 0.5, dims)
        history = FakeHistory(*blocks)
        renderer = _renderer(dims)
        _render(renderer, history, 12.0)
        assert (_opacity(renderer, _pixels(renderer), middle) == 1.0).all()
        sent = renderer.trails.pieces_sent

        del history.recorded[0]  # dropped by the limit, which isn't a new revision
        _render(renderer, history, 12.0)
        opacity = _opacity(renderer, _pixels(renderer), middle)
        assert opacity.tolist() == [0.0] * 4 + [1.0] * 8, (dims, opacity)
        assert renderer.trails.pieces_sent == sent

        history.recorded.clear()
        _render(renderer, history, 12.0)
        assert (_pixels(renderer) == 255).all()

        history.recorded = blocks[1:]
        history.changes += 1
        _render(renderer, history, 12.0)
        assert (_opacity(renderer, _pixels(renderer), middle)[4:] == 1.0).all()
        for block in blocks:
            block.ids[:] = [""]
        history.changes += 1
        _render(renderer, history, 12.0)
        assert (_pixels(renderer) == 255).all()


def check_no_trails_keeps_nothing():
    history = FakeHistory(_block(0, 0, _straight(np.arange(10), 2)))
    for style in TRAIL_STYLES:
        renderer = _renderer(2, style)

        def instructions(group):
            children = getattr(group, "children", [])
            return len(children) + sum(instructions(child) for child in children)

        empty = instructions(renderer.layers.trails)
        _render(renderer, history, 9.0)
        assert instructions(renderer.layers.trails) > empty
        shown = _pixels(renderer)
        renderer.render_frame([], _no_forces)
        assert instructions(renderer.layers.trails) == empty
        assert (_pixels(renderer) == 255).all()
        _render(renderer, history, 9.0)
        assert (_pixels(renderer) == shown).all()


def check_trails_are_directly_below_entities():
    layers = _renderer(2).layers
    order = layers.root.children
    assert order.index(layers.trails) + 1 == order.index(layers.entities)


def check_app_uses_the_settings():
    config = SimulationConfig(
        view=ViewStyles(trails="dots"), trails=TrailSettings(dot_steps=3), sim_width=12.0,
        sim_height=8.0,
    )  # fmt: skip
    engine = NumpyPhysicsEngine(bounds=(12.0, 8.0))
    renderer = Simulator(config, engine).viewport_section.renderer
    renderer.set_region(0, 0, *SIZE)
    history = FakeHistory(_block(0, 0, _straight(np.arange(15), 2)))
    _render(renderer, history, 13.5)
    opacity = _opacity(renderer, _pixels(renderer), _straight(np.arange(14), 2))
    assert np.flatnonzero(opacity).tolist() == [0, 3, 6, 9, 12]
"""


@pytest.fixture(scope="module")
def results():
    return run_checks(SCRIPT)


@pytest.mark.parametrize("name", check_names(SCRIPT))
def test_ui(results, name):
    assert results[name] == "", results[name]
