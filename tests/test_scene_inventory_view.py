"""The Entities/Scenes view of the inventory panel."""

import pytest
from scene_ui_support import check_names, run_checks

SCRIPT = r"""
import sys
from datetime import datetime

from kivy.base import EventLoop

EventLoop.ensure_window()

sys.path.insert(0, "tests")
from scene_fixtures import make_scene

from physics_sim.scene.records import ACTION_LOADED, record_from_scene
from physics_sim.scene.selection import SceneSelection
from physics_sim.ui.sections import InventoryPanelSection
from physics_sim.ui.sections.inventory_panel_section import SceneRecordCard

LOCAL = datetime(2026, 4, 11, 12, 28).astimezone()
ENTITY = {"id": "b0", "type": "BALL", "position": (1.0, 2.0), "mass": 1.0, "radius": 0.5}


def _scene():
    scene = make_scene(2)
    scene.saved_at = LOCAL.isoformat()
    return scene


def _records(n, name="part"):
    return [record_from_scene(ACTION_LOADED, f"/x/{name}{i}.pscene", _scene(), LOCAL) for i in range(n)]


def _section(records=2, entities=1):
    section = InventoryPanelSection()
    section.render_with_data([dict(ENTITY, id=f"b{i}") for i in range(entities)])
    section.set_scene_records(_records(records))
    return section


def _scenes(records=2):
    section = _section(records)
    section.set_view("scenes")
    return section


def check_starts_on_entities():
    section = _section()
    assert section.view == "entities"
    assert section.title_label.text == "INVENTORY"
    assert section.summary_label.text == "Entities: 1"


def check_toggle_shows_scenes():
    section = _section()
    section.scenes_button.dispatch("on_release")
    assert section.view == "scenes"
    assert section.title_label.text == "SCENES"
    assert section.summary_label.text == "Records: 2"
    assert len(section.card_widgets) == 2
    assert all(isinstance(c, SceneRecordCard) for c in section.card_widgets)


def check_toggle_back_shows_entities():
    section = _scenes()
    section.entities_button.dispatch("on_release")
    assert section.view == "entities"
    assert section.title_label.text == "INVENTORY"
    assert not any(isinstance(c, SceneRecordCard) for c in section.card_widgets)
    assert len(section.card_widgets) == 1


def check_empty_scenes_message():
    section = _scenes(0)
    texts = [c.text for c in section.cards_scroll.content.children]
    assert texts == ["No scenes saved or loaded yet."]


def check_card_shows_three_lines():
    card = _scenes().card_widgets[0]
    assert card.tag_label.text == "[LOADED] part0 12:28"
    assert card.contents_button.text == "[+] [SCENE] 4 entities, 2 forces"
    assert card.author_label.text == "[Author] John Doe 11 April 2026"
    assert card.detail_labels == []


def check_contents_click_expands():
    section = _scenes()
    section.card_widgets[0].contents_button.dispatch("on_release")
    card = section.card_widgets[0]
    assert card.contents_button.text == "[-] [SCENE] 4 entities, 2 forces"
    assert [l.text for l in card.detail_labels] == ["2 Balls", "1 Rectangle", "1 Circle", "Vortex", "Explosion"]
    assert section.card_widgets[1].detail_labels == []
    card.contents_button.dispatch("on_release")
    assert section.card_widgets[0].detail_labels == []


def check_expand_survives_paging():
    section = _scenes(7)
    section.card_widgets[0].contents_button.dispatch("on_release")
    section.go_to_page(1)
    section.go_to_page(0)
    assert len(section.card_widgets[0].detail_labels) == 5


def check_expand_survives_view_change():
    section = _scenes()
    section.card_widgets[0].contents_button.dispatch("on_release")
    section.set_view("entities")
    section.set_view("scenes")
    assert len(section.card_widgets[0].detail_labels) == 5


def check_same_named_records_expand_separately():
    section = InventoryPanelSection()
    same = [record_from_scene(ACTION_LOADED, "/x/same.pscene", _scene(), LOCAL) for _ in range(2)]
    section.set_scene_records(same)
    section.set_view("scenes")
    section.card_widgets[1].contents_button.dispatch("on_release")
    assert section.card_widgets[0].detail_labels == []
    assert len(section.card_widgets[1].detail_labels) == 5


def check_views_keep_their_own_pages():
    section = _section(records=7, entities=7)
    section.go_to_page(1)
    section.set_view("scenes")
    assert section.current_page == 0
    section.go_to_page(1)
    section.set_view("entities")
    assert section.current_page == 1
    section.set_view("scenes")
    assert section.current_page == 1


def check_prev_next_work_in_scenes():
    section = _scenes(7)
    assert section.page_label.text == "Page 1/2"
    assert len(section.card_widgets) == 5
    section.next_button.dispatch("on_release")
    assert section.page_label.text == "Page 2/2"
    assert len(section.card_widgets) == 2
    section.prev_button.dispatch("on_release")
    assert section.page_label.text == "Page 1/2"


def check_entity_refresh_does_not_rebuild_scenes():
    section = _scenes()
    before = list(section.card_widgets)
    section.render_with_data([dict(ENTITY, id="new1"), dict(ENTITY, id="new2")])
    assert section.card_widgets == before
    assert section.summary_label.text == "Records: 2"
    section.set_view("entities")
    assert section.summary_label.text == "Entities: 2"


def check_new_records_redraw_scenes_view():
    section = _scenes(1)
    section.set_scene_records(_records(3))
    assert section.summary_label.text == "Records: 3"


def check_new_records_do_not_disturb_entities_view():
    section = _section()
    before = list(section.card_widgets)
    section.set_scene_records(_records(3))
    assert section.card_widgets == before


def check_selection_forces_entities_and_locks():
    section = _scenes()
    section.set_selection_mode(SceneSelection())
    assert section.view == "entities"
    assert section.entities_button.disabled
    assert section.scenes_button.disabled


def check_selection_exit_restores_view():
    section = _scenes()
    section.set_selection_mode(SceneSelection())
    section.set_selection_mode(None)
    assert section.view == "scenes"
    assert not section.scenes_button.disabled
    assert not section.entities_button.disabled
    section = _section()
    section.set_selection_mode(SceneSelection())
    section.set_selection_mode(None)
    assert section.view == "entities"


def check_long_name_stays_inside_card():
    section = InventoryPanelSection()
    section.set_scene_records(_records(1, name="long-name-" * 30) + _records(1, name="s"))
    section.set_view("scenes")
    long_label = section.card_widgets[0].tag_label
    short_label = section.card_widgets[1].tag_label
    for label in (long_label, short_label):
        label.width = 200
        label._update_text_size()
        label.texture_update()
        assert label.text_size[0] == 200
        assert label.texture_size[0] <= 200
    assert long_label.height > short_label.height
"""


@pytest.fixture(scope="module")
def results():
    return run_checks(SCRIPT)


@pytest.mark.parametrize("name", check_names(SCRIPT))
def test_ui(results, name):
    assert results[name] == "", results[name]
