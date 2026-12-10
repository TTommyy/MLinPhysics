"""The Entities/Scenes view of the inventory panel."""

import pytest
from scene_ui_support import check_names, run_checks

SCRIPT = r"""
import sys
from datetime import datetime

from kivy.base import EventLoop
from kivy.graphics import Line

EventLoop.ensure_window()

sys.path.insert(0, "tests")
from scene_fixtures import make_scene

from physics_sim.scene.records import ACTION_LOADED, ACTION_SAVED, record_from_scene
from physics_sim.scene.selection import SceneSelection
from physics_sim.ui.sections import InventoryPanelSection
from physics_sim.ui.sections.inventory_panel_section import (
    LOADED_CARD_BG,
    SAVED_CARD_BG,
    SceneRecordCard,
)
from physics_sim.ui.utils import color_to_rgba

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
    assert card.contents_button.text == "[+] [FULL SCENE] 4 entities, 2 forces"
    assert card.author_label.text == "[Author] John Doe 11 April 2026"
    assert card.detail_labels == []


def _card_for(action, kind):
    scene = make_scene(2, kind)
    record = record_from_scene(action, "/x/a.pscene", scene, LOCAL)
    return SceneRecordCard(record, lambda card: None)


def check_saves_are_blue_and_loads_green():
    saved = _card_for(ACTION_SAVED, "full")._bg_color_instr.rgba
    loaded = _card_for(ACTION_LOADED, "full")._bg_color_instr.rgba
    assert list(saved) == list(color_to_rgba(SAVED_CARD_BG))
    assert list(loaded) == list(color_to_rgba(LOADED_CARD_BG))
    assert SAVED_CARD_BG[2] > SAVED_CARD_BG[0] and SAVED_CARD_BG[2] > SAVED_CARD_BG[1]
    assert LOADED_CARD_BG[1] > LOADED_CARD_BG[0] and LOADED_CARD_BG[1] > LOADED_CARD_BG[2]


def _border_lines(card):
    card.size = (200, 100)
    return [i for i in card.border_group.children if isinstance(i, Line)]


def check_full_scene_has_solid_border():
    card = _card_for(ACTION_SAVED, "full")
    assert card.border_style == "solid"
    assert len(_border_lines(card)) == 1


def check_partial_scene_has_dashed_border():
    card = _card_for(ACTION_SAVED, "partial")
    assert card.border_style == "dashed"
    assert len(_border_lines(card)) > 4


def check_border_follows_card_size():
    card = _card_for(ACTION_SAVED, "partial")
    small = len(_border_lines(card))
    card.size = (600, 300)
    assert len([i for i in card.border_group.children if isinstance(i, Line)]) > small


def check_dashed_border_matches_card_after_resizing():
    card = _card_for(ACTION_SAVED, "partial")
    for pos, size in (((10, 20), (200, 100)), ((10, 300), (200, 40)), ((30, 50), (400, 250))):
        card.pos = pos
        card.size = size
        points = [p for i in card.border_group.children if isinstance(i, Line) for p in i.points]
        xs, ys = points[0::2], points[1::2]
        assert (min(xs), max(xs)) == (pos[0], pos[0] + size[0]), (xs, pos, size)
        assert (min(ys), max(ys)) == (pos[1], pos[1] + size[1]), (ys, pos, size)


def check_dashed_border_matches_card_in_real_layout():
    from kivy.clock import Clock

    section = InventoryPanelSection()
    section.pos, section.size = (0, 0), (300, 1000)
    records = [record_from_scene(ACTION_LOADED, "/x/a.pscene", make_scene(2, "partial"), LOCAL) for _ in range(4)]
    section.set_scene_records(records)
    section.set_view("scenes")
    for _ in range(5):
        Clock.tick()
    section.card_widgets[1].contents_button.dispatch("on_release")
    for _ in range(5):
        Clock.tick()
    for card in section.card_widgets:
        points = [p for i in card.border_group.children if isinstance(i, Line) for p in i.points]
        ys = points[1::2]
        assert (min(ys), max(ys)) == (card.y, card.y + card.height), (ys[:4], card.y, card.height)


def check_kind_label_stays_on_contents_line():
    assert _card_for(ACTION_SAVED, "full").contents_button.text == "[+] [FULL SCENE] 4 entities, 2 forces"
    assert _card_for(ACTION_SAVED, "partial").contents_button.text == "[+] [PARTIAL SCENE] 4 entities, 2 forces"


def check_contents_click_expands():
    section = _scenes()
    section.card_widgets[0].contents_button.dispatch("on_release")
    card = section.card_widgets[0]
    assert card.contents_button.text == "[-] [FULL SCENE] 4 entities, 2 forces"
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
