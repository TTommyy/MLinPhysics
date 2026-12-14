"""Drive Kivy UI checks in one subprocess, as tests/test_3d_support.py does.

A script defines ``check_<name>()`` functions. ``run_checks`` runs them all in a
single process, because starting Kivy for each one would be slow, and reports a
result per check so that each still shows up as its own pytest case.
"""

import re
import shutil
import subprocess
import sys
from pathlib import Path

PRELUDE = r"""
class FakeTouch:
    def __init__(self, x, y, button="left"):
        self.button = button
        self.move(x, y)

    def move(self, x, y):
        self.x, self.y = float(x), float(y)
        self.pos = (self.x, self.y)

    def grab(self, widget):
        pass

    def ungrab(self, widget):
        pass


# Every drawing instruction inside ``group``, including nested groups
def leaves(group):
    from kivy.graphics import InstructionGroup

    for item in group.children:
        if isinstance(item, InstructionGroup):
            yield from leaves(item)
        else:
            yield item
"""

_RUNNER = r"""
import traceback

for _name, _check in sorted(
    (k, v) for k, v in list(globals().items()) if k.startswith("check_")
):
    try:
        _check()
        print(f"@@PASS {_name}", flush=True)
    except BaseException:
        _text = traceback.format_exc().replace("\n", "\\n")
        print(f"@@FAIL {_name} {_text}", flush=True)
"""


def check_names(script: str) -> list[str]:
    return sorted(re.findall(r"^def (check_\w+)\(", script, flags=re.MULTILINE))


def run_checks(script: str, timeout: float = 240.0) -> dict[str, str]:
    """Return ``{check name: ""}`` on success or the failure text."""
    xvfb = shutil.which("xvfb-run")
    venv_py = Path(__file__).resolve().parent.parent / ".venv" / "bin" / "python"
    python = str(venv_py) if venv_py.exists() else sys.executable
    cmd = ([xvfb, "-a"] if xvfb else []) + [python, "-c", PRELUDE + script + _RUNNER]
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    results: dict[str, str] = {}
    for line in res.stdout.splitlines():
        if line.startswith("@@PASS "):
            results[line.split()[1]] = ""
        elif line.startswith("@@FAIL "):
            _, name, text = line.split(" ", 2)
            results[name] = text.replace("\\n", "\n")
    for name in check_names(script):
        results.setdefault(
            name, f"did not run (exit {res.returncode})\n{res.stderr[-3000:]}"
        )
    return results
