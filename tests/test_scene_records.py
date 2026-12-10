"""Scene records: what the Scenes view shows for each save and load."""

from datetime import datetime

from scene_fixtures import make_scene

from physics_sim.scene.model import ForceRecord
from physics_sim.scene.records import (
    ACTION_LOADED,
    ACTION_SAVED,
    record_from_scene,
)

LOCAL = datetime(2026, 4, 11, 12, 28).astimezone()


def _record(scene=None, action=ACTION_LOADED, path="/x/part.pscene"):
    return record_from_scene(action, path, scene or make_scene(2), occurred_at=LOCAL)


def _balls_only(count=28):
    scene = make_scene(2)
    scene.groups = {"ball": {"id": [f"b{i}" for i in range(count)]}}
    scene.order = [f"b{i}" for i in range(count)]
    scene.forces = []
    return scene


def test_tag_line():
    assert _record().tag_line() == "[LOADED] part 12:28"
    assert _record(action=ACTION_SAVED).tag_line() == "[SAVED] part 12:28"


def test_name_drops_extension():
    assert _record(path="/x/a.b.pscene").name == "a.b"


def test_collapsed_by_default():
    record = _record()
    assert record.expanded is False
    assert record.contents_line() == "[+] [FULL SCENE] 4 entities, 2 forces"


def test_partial_scene_is_labelled():
    record = _record(make_scene(2, "partial"))
    assert record.kind == "partial"
    assert record.contents_line() == "[+] [PARTIAL SCENE] 4 entities, 2 forces"


def test_expanded_marker():
    record = _record()
    record.expanded = True
    assert record.contents_line() == "[-] [FULL SCENE] 4 entities, 2 forces"


def test_singular_summary():
    scene = _balls_only(1)
    scene.forces = [ForceRecord("Drag", {})]
    assert _record(scene).contents_line() == "[+] [FULL SCENE] 1 entity, 1 force"


def test_detail_lines():
    assert _record().detail_lines() == [
        "2 Balls",
        "1 Rectangle",
        "1 Circle",
        "Vortex",
        "Explosion",
    ]


def test_zero_counts_left_out():
    assert _record(_balls_only()).detail_lines() == ["28 Balls"]


def test_repeated_force_is_counted():
    scene = _balls_only(1)
    scene.forces = [
        ForceRecord("Explosion", {}),
        ForceRecord("Drag", {}),
        ForceRecord("Explosion", {}),
    ]
    assert _record(scene).detail_lines() == ["1 Ball", "2 Explosion", "Drag"]


def test_author_line():
    scene = make_scene(2)
    scene.saved_at = LOCAL.isoformat()
    assert _record(scene).author_line() == "[Author] John Doe 11 April 2026"


def test_no_author_line():
    scene = make_scene(2)
    scene.saved_at = LOCAL.isoformat()
    scene.author = ""
    assert _record(scene).author_line() == "[Saved] 11 April 2026"


def test_day_has_no_leading_zero():
    scene = make_scene(2)
    scene.saved_at = datetime(2026, 4, 5, 12, 0).astimezone().isoformat()
    assert _record(scene).author_line() == "[Author] John Doe 5 April 2026"


def test_empty_scene():
    scene = make_scene(2)
    scene.groups, scene.order, scene.forces = {}, [], []
    record = _record(scene)
    assert record.contents_line() == "[+] [FULL SCENE] 0 entities, 0 forces"
    assert record.detail_lines() == []


def test_records_are_distinct():
    assert _record() != _record()


def test_occurred_at_defaults_to_now():
    record = record_from_scene(ACTION_SAVED, "/x/a.pscene", make_scene(2))
    assert abs((datetime.now().astimezone() - record.occurred_at).total_seconds()) < 5.0
