"""Which trails the user wants to see."""

import subprocess
import sys

from physics_sim.scene.trail_choice import (
    TRAIL_MODES,
    TRAILS_ALL,
    TRAILS_CHOSEN,
    TRAILS_OFF,
    TrailChoice,
)


def _choice(mode=TRAILS_OFF, *chosen):
    choice = TrailChoice()
    choice.mode = mode
    choice.chosen.update(chosen)
    return choice


def test_modes_go_around():
    choice = TrailChoice()
    assert choice.mode == TRAILS_OFF and choice.chosen == set()
    seen = []
    for _ in range(4):
        choice.next_mode()
        seen.append(choice.mode)
    assert seen == [TRAILS_ALL, TRAILS_CHOSEN, TRAILS_OFF, TRAILS_ALL]
    assert TRAIL_MODES == ("off", "all", "chosen")


def test_turning_one_on_while_off_switches_to_chosen():
    choice = TrailChoice()
    choice.toggle("a")
    assert choice.mode == TRAILS_CHOSEN
    assert choice.is_on("a") and not choice.is_on("b")


def test_turning_one_off_keeps_the_mode():
    for mode in (TRAILS_OFF, TRAILS_CHOSEN):
        choice = _choice(mode, "a", "b")
        choice.toggle("a")
        assert choice.mode == mode
        assert choice.chosen == {"b"}


def test_all_keeps_the_choice_for_later():
    choice = _choice(TRAILS_ALL, "a")
    assert choice.is_on("b") and not choice.can_choose
    choice.toggle("a")
    choice.toggle("b")
    assert choice.mode == TRAILS_ALL
    choice.next_mode()
    assert choice.can_choose
    assert choice.is_on("a") and not choice.is_on("b")


def test_forget():
    choice = _choice(TRAILS_CHOSEN, "a", "b")
    choice.forget("a")
    choice.forget("unknown")
    assert choice.chosen == {"b"}
    assert choice.mode == TRAILS_CHOSEN


def test_no_kivy():
    code = (
        "import sys, physics_sim.scene.trail_choice; sys.exit(1 if 'kivy' in sys.modules else 0)"
    )
    assert subprocess.run([sys.executable, "-c", code]).returncode == 0
