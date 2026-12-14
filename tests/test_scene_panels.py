"""Selection modes of the inventory and the Force Manager."""

import pytest
from scene_ui_support import check_names, run_checks

SCRIPT = r"""
from kivy.base import EventLoop

EventLoop.ensure_window()

from physics_sim import DragForce, ExplosionImpulseForce, VortexForce
from physics_sim.forces import get_supported_forces
from physics_sim.scene.selection import SceneSelection
from physics_sim.ui.sections import ForceManagerSection, InventoryPanelSection
from physics_sim.ui.sections.inventory_panel_section import SelectableCard
from physics_sim.ui.utils import color_to_rgba
from physics_sim.ui.widgets import Panel

DRAG = DragForce.get_name()


def _items(n=2):
    items = [
        {"id": f"b{i}", "type": "BALL", "position": (1.0, 2.0), "mass": 1.0, "radius": 0.5, "velocity": (0.0, 0.0)}
        for i in range(n - 1)
    ]
    items.append({"id": "r1", "type": "RECTANGLE_OBSTACLE", "position": (3.0, 4.0), "width": 2.0, "height": 1.0})
    return items


def _texts(card):
    return " ".join(getattr(c, "text", "") for c in card.children)


def _inventory(items=None):
    calls = []
    section = InventoryPanelSection()
    selection = SceneSelection()
    section.set_selection_mode(selection, lambda: calls.append(1))
    section.render_with_data(items if items is not None else _items())
    return section, selection, calls


def _card(section, entity_id):
    return next(c for c in section.card_widgets if c.entity_id == entity_id)


def check_inventory_selection_lists_obstacles():
    section, _, _ = _inventory()
    assert len(section.card_widgets) == 2
    assert all(isinstance(c, SelectableCard) for c in section.card_widgets)
    assert "2.00" in _texts(_card(section, "r1"))


def check_card_release_toggles_selection():
    section, selection, calls = _inventory()
    _card(section, "r1").dispatch("on_release")
    assert selection.entity_ids == frozenset({"r1"})
    _card(section, "r1").dispatch("on_release")
    assert selection.entity_ids == frozenset()
    assert len(calls) == 2


def check_selected_card_is_highlighted():
    section, selection, _ = _inventory()
    plain = list(_card(section, "r1")._bg_color_instr.rgba)
    _card(section, "r1").dispatch("on_release")
    card = _card(section, "r1")
    assert list(card._bg_color_instr.rgba) == list(color_to_rgba((255, 246, 191)))
    assert list(card._bg_color_instr.rgba) != plain
    assert "[x]" in _texts(card)


def check_summary_counts_selection():
    section, _, _ = _inventory()
    _card(section, "r1").dispatch("on_release")
    assert section.summary_label.text == "All entities: 2 · selected: 1"


def check_selection_survives_page_change():
    section, selection, _ = _inventory(_items(7))
    _card(section, "b0").dispatch("on_release")
    section.go_to_page(1)
    assert selection.entity_ids == frozenset({"b0"})
    section.go_to_page(0)
    assert "[x]" in _texts(_card(section, "b0"))


def check_rebuild_keeps_highlight():
    section, _, _ = _inventory()
    _card(section, "b0").dispatch("on_release")
    section.render_with_data(_items())
    assert "[x]" in _texts(_card(section, "b0"))


def check_normal_inventory_unchanged():
    section, _, _ = _inventory()
    section.set_selection_mode(None)
    section.render_with_data(_items()[:1])
    assert type(section.card_widgets[0]) is Panel
    assert section.summary_label.text == "Entities: 1"


def _forces(*active, selecting=True):
    calls = []
    section = ForceManagerSection(forces=get_supported_forces())
    section.update_active_forces(list(active))
    selection = SceneSelection()
    if selecting:
        section.set_selection_mode(selection, lambda: calls.append(1))
    return section, selection, calls


def check_force_title_changes():
    section, _, _ = _forces(DragForce())
    assert section.title_label.text == "FORCE INVENTORY"
    section.set_selection_mode(None)
    assert section.title_label.text == "FORCE MANAGER"


def check_active_force_row_toggles():
    section, selection, calls = _forces(DragForce())
    section.selection_rows[DRAG].dispatch("on_release")
    assert selection.is_force_type_selected(DRAG)
    assert "[x]" in section.selection_rows[DRAG].text
    section.selection_rows[DRAG].dispatch("on_release")
    assert not selection.is_force_type_selected(DRAG)
    assert len(calls) == 2


def check_inactive_force_row_is_disabled():
    section, _, _ = _forces(DragForce())
    assert section.selection_rows["CentralGravity"].disabled
    assert not section.selection_rows[DRAG].disabled


def check_force_row_selects_all_explosions():
    one, two = ExplosionImpulseForce(center=(1.0, 1.0)), ExplosionImpulseForce(center=(2.0, 2.0))
    section, selection, _ = _forces(one, two)
    section.go_to_page(2)
    section.selection_rows["Explosion"].dispatch("on_release")
    assert selection.force_count == 2


def check_force_parameter_editor_closed_on_entry():
    drag = DragForce()
    section, _, _ = _forces(drag, selecting=False)
    section.set_force_for_editing(drag)
    section.set_selection_mode(SceneSelection())
    assert section.edited_force_instance is None


def check_forces_to_save_panel_lists_selection():
    section, _, _ = _forces(DragForce())
    text = " ".join(c.text for c in section.editor_scroll.content.children)
    assert "None yet" in text
    section.selection_rows[DRAG].dispatch("on_release")
    text = " ".join(c.text for c in section.editor_scroll.content.children)
    assert DRAG in text
    assert "None yet" not in text


def check_force_rows_cross_pages():
    section, selection, _ = _forces(DragForce(), VortexForce(center=(1.0, 1.0)))
    section.selection_rows[DRAG].dispatch("on_release")
    section.go_to_page(1)
    section.selection_rows["Vortex"].dispatch("on_release")
    section.go_to_page(0)
    assert "[x]" in section.selection_rows[DRAG].text
    assert selection.force_count == 2


def check_toggle_and_edit_restored_on_exit():
    section, _, _ = _forces(DragForce())
    assert section.force_checkboxes == {}
    section.set_selection_mode(None)
    assert section.selection_rows == {}
    assert DRAG in section.force_checkboxes
    assert DRAG in section.edit_buttons
"""


@pytest.fixture(scope="module")
def results():
    return run_checks(SCRIPT)


@pytest.mark.parametrize("name", check_names(SCRIPT))
def test_ui(results, name):
    assert results[name] == "", results[name]
