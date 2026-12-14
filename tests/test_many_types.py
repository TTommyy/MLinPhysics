"""The panels work with any number of forces and entity types."""

import pytest
from scene_ui_support import check_names, run_checks

SCRIPT = r"""
from dataclasses import fields

from kivy.base import EventLoop

EventLoop.ensure_window()

from kivy.metrics import dp
from kivy.tests.common import UnitTestTouch

from physics_sim.core import Force
from physics_sim.entities import Ball, CircleObstacle, RectangleObstacle
from physics_sim.forces import get_supported_forces
from physics_sim.scene.selection import SceneSelection
from physics_sim.textures import EntityTextures
from physics_sim.ui.control_panel import EntityEditorPanel, StyleControls
from physics_sim.ui.sections import ControlPanelSection, ForceManagerSection

COUNTS = (1, 2, 8, 9, 12, 40)


def _force(index, parameters=1):
    def describe(self):
        return {f"p{i}": {"type": "float", "default": 1.0, "label": f"Parameter {i}"} for i in range(parameters)}

    return type(f"Wind{index}", (Force,), {
        "__init__": lambda self: Force.__init__(self, f"Wind{index}"),
        "get_name": classmethod(lambda cls: f"Wind{index}Force"),
        "get_settable_parameters": describe,
    })


def _layout(*widgets, times=6):
    for _ in range(times):
        EventLoop.idle()
        for widget in widgets:
            widget.do_layout()


def _manager(count, parameters=1):
    manager = ForceManagerSection(forces=[_force(i, parameters) for i in range(count)])
    manager.size_hint = (None, None)
    manager.size = (dp(1058), dp(202))
    _layout(manager)
    return manager


def _wheel(root, scroll, steps, button="scrollup"):
    # Through the widget tree from the panel, as a real event arrives
    x, y = scroll.to_window(*scroll.center)
    for _ in range(steps):
        before = scroll.scroll_y
        touch = UnitTestTouch(x, y)
        touch.x = touch.px = touch.ox = x
        touch.y = touch.py = touch.oy = y
        touch.pos = (x, y)
        touch.profile = ["pos", "button"]
        touch.button = button
        root.dispatch("on_touch_down", touch)
        root.dispatch("on_touch_up", touch)
        _layout(root, times=1)
        if scroll.scroll_y == before:
            break  # at the end
    _layout(root, times=3)


def _is_visible(widget, scroll):
    bottom = widget.to_window(widget.x, widget.y)[1]
    low = scroll.to_window(scroll.x, scroll.y)[1]
    return bottom >= low - 1 and bottom + widget.height <= low + scroll.height + 1


def check_every_force_can_be_reached_with_the_wheel():
    for count in COUNTS:
        manager = _manager(count)
        scroll = manager.list_scroll
        rows = list(manager.switches.values())
        assert len(rows) == count and _is_visible(rows[0], scroll), count
        seen = {i for i, row in enumerate(rows) if _is_visible(row, scroll)}
        for _ in range(100):
            if len(seen) == count:
                break
            _wheel(manager, scroll, 1)
            seen |= {i for i, row in enumerate(rows) if _is_visible(row, scroll)}
        assert seen == set(range(count)), (count, sorted(seen))
        _wheel(manager, scroll, 100, "scrolldown")
        assert _is_visible(rows[0], scroll), count


def check_list_keeps_its_place():
    manager = _manager(40)
    last = [None]

    def toggle(force_class, enabled):
        last[0] = force_class()
        manager.update_active_forces([last[0]] if enabled else [])

    manager.on_force_toggle = toggle
    _wheel(manager, manager.list_scroll, 8)
    place = manager.list_scroll.scroll_y
    assert 0.0 < place < 1.0
    switch = next(s for s in manager.switches.values() if _is_visible(s, manager.list_scroll))
    switch.dispatch("on_release")
    _layout(manager)
    assert switch.text == "ON" and abs(manager.list_scroll.scroll_y - place) < 1e-6
    manager.update_active_forces([last[0]])
    _layout(manager)
    assert abs(manager.list_scroll.scroll_y - place) < 1e-6
    manager.set_selection_mode(SceneSelection())
    _layout(manager)
    row = next(r for r in manager.selection_rows.values() if not r.disabled)
    row.dispatch("on_release")
    _layout(manager)
    assert abs(manager.list_scroll.scroll_y - place) < 1e-6
    manager.set_selection_mode(None)
    _layout(manager)
    assert abs(manager.list_scroll.scroll_y - place) < 1e-6


def check_bar_does_not_cover_the_names():
    for count in (8, 40):
        manager = _manager(count)
        scroll = manager.list_scroll
        right = max(button.to_window(button.right, 0)[0] for button in manager.name_buttons.values())
        assert right <= scroll.to_window(scroll.right, 0)[0] - scroll.bar_width, count


def check_active_forces_are_always_named():
    manager = _manager(40)
    assert manager.active_label.text == "All off"
    manager.update_active_forces([manager._force_types[i]() for i in (0, 39)])
    assert manager.active_label.text == "On: Wind0, Wind39"
    assert manager.active_label.parent is not manager.list_scroll.content
    manager.update_active_forces([f() for f in manager._force_types])
    _layout(manager)
    assert manager.active_label.text.startswith("On (40): Wind0, Wind1")
    assert manager.active_label.height < dp(24)  # one line


def check_many_parameters_can_be_reached():
    manager = _manager(2, parameters=60)
    _wheel(manager, manager.editor_scroll, 100)
    last = list(manager.fields.fields.values())[-1].widget
    assert _is_visible(last, manager.editor_scroll)


# ---------------------------------------------------------------- entity types
def _control(count):
    section = ControlPanelSection()
    section.size_hint = (None, None)
    section.size = (dp(226), dp(920))
    names = ["Ball", "RectangleObstacle", "CircleObstacle", *(f"Polygon{i}" for i in range(3, 30))]
    types = [type(name, (Ball,), {}) for name in names[:count]]
    placement = section.placement_controls
    placement.set_available_entity_types(types)
    placement.on_object_type_change = section.entity_editor.set_entity_type
    _layout(section)
    return section


def check_every_type_can_be_reached():
    for count in (1, 3, 4, 6, 7, 20):
        section = _control(count)
        placement = section.placement_controls
        buttons = list(placement.type_buttons.values())
        scroll = placement.get_layout()
        assert len(buttons) == count and scroll.height <= dp(80), count
        _wheel(section, scroll, 60)
        assert _is_visible(buttons[-1], scroll), count
        _wheel(section, scroll, 60, "scrolldown")
        assert _is_visible(buttons[0], scroll), count
        for button in buttons:
            button.dispatch("on_release")
            assert placement.get_selected_entity_type().__name__.startswith(button.text.removeprefix("+ ")[:4])


def check_types_start_at_the_top_in_the_app():
    from physics_sim import NumpyPhysicsEngine, SimulationConfig, Simulator
    for size in ((1512, 920), (900, 650)):
        engine = NumpyPhysicsEngine(bounds=(12.0, 8.0))
        kinds = [type(f"Polygon{i}", (Ball,), {}) for i in range(20)]
        engine.get_supported_entity_types = lambda: kinds
        sim = Simulator(SimulationConfig(screen_width=size[0], screen_height=size[1]), engine)
        sim.setup()
        placement = sim.control_section.placement_controls
        scroll, buttons = placement.get_layout(), list(placement.type_buttons.values())
        root = sim.root_widget
        EventLoop.window.add_widget(root)
        try:
            _layout(root)
            assert _is_visible(buttons[0], scroll), (size, scroll.scroll_y)
            # A window that changes its size keeps it there
            root.size_hint = (None, None)
            for factor in (0.7, 1.0):
                root.size = (size[0] * dp(1) * factor, size[1] * dp(1) * factor)
                _layout(root)
                assert _is_visible(buttons[0], scroll), (size, factor, scroll.scroll_y)
            # The chosen one comes into view, also with the A key after scrolling away
            buttons[16].dispatch("on_release")
            _layout(root)
            assert _is_visible(buttons[16], scroll), (size, scroll.scroll_y)
            sim.on_key_press("a")
            scroll.scroll_y = 1.0
            _layout(root)
            assert not _is_visible(buttons[16], scroll)
            sim.on_key_press("a")
            _layout(root)
            assert sim.add_mode and _is_visible(buttons[16], scroll), (size, scroll.scroll_y)
        finally:
            EventLoop.window.remove_widget(root)


def check_names_are_not_cut_off():
    from kivy.core.text import Label
    for count in (3, 20):
        for button in _control(count).placement_controls.type_buttons.values():
            label = Label(text=button.text, font_size=button.font_size)
            label.refresh()
            assert label.texture.width <= button.text_size[0], (count, button.text)


def check_tab_key_shows_the_chosen_type():
    section = _control(20)
    placement = section.placement_controls
    for _ in range(15):
        placement.cycle_type()
        _layout(section)
    button = list(placement.type_buttons.values())[15]
    assert _is_visible(button, placement.get_layout())


def check_types_stay_visible_while_scrolling_values():
    section = _control(3)
    many = {f"p{i}": {"type": "float", "default": 1.0, "label": f"P{i}"} for i in range(40)}
    entity = type("Busy", (Ball,), {"get_default_parameters": classmethod(lambda cls, dimensions=2: many)})
    section.entity_editor.set_entity_type(entity)
    _layout(section)
    button = section.placement_controls.type_buttons["Ball"]
    place = button.to_window(*button.pos)
    _wheel(section, section.editor_scroll, 100)
    assert _is_visible(section.entity_editor.close_button, section.editor_scroll)
    assert button.to_window(*button.pos) == place


def check_unknown_parameters():
    parameters = {
        "length": {"type": "float", "default": 1.0, "label": "Length"},
        "color": {"type": "color", "default": (1, 2, 3), "label": "Color"},
        "angular_velocity": {"type": "float", "default": 0.0, "label": "Spin"},
        "velocity": {"type": "vector", "default": [1.0, 2.0], "label": "Velocity"},
    }
    entity = type("Capsule", (Ball,), {"get_default_parameters": classmethod(lambda cls, dimensions=2: parameters)})
    only_color = type("Dot", (Ball,), {
        "get_default_parameters": classmethod(lambda cls, dimensions=2: {"color": parameters["color"]})})
    nothing = type("Ghost", (Ball,), {"get_default_parameters": classmethod(lambda cls, dimensions=2: {})})
    editor = EntityEditorPanel()
    editor.set_entity_type(entity)
    assert list(editor.group_buttons) == ["Body", "Motion", "Look"] and list(editor.fields.fields) == ["length"]
    editor.group_buttons["Motion"].dispatch("on_release")
    assert list(editor.fields.fields) == ["angular_velocity", "velocity"]
    editor.set_entity_type(only_color)
    assert list(editor.group_buttons) == ["Look"] and list(editor.fields.fields) == ["color"]
    editor.set_entity_type(nothing)
    assert editor.group_buttons == {} and editor.fields.fields == {}


def check_textures_follow_the_settings():
    names = [field.name for field in fields(EntityTextures)]
    assert list(StyleControls().texture_buttons) == names
"""


@pytest.fixture(scope="module")
def results():
    return run_checks(SCRIPT)


@pytest.mark.parametrize("name", check_names(SCRIPT))
def test_ui(results, name):
    assert results[name] == "", results[name]
