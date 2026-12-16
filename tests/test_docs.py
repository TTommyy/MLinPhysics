"""Links in the docs lead somewhere, and every style is shown."""

import re
from pathlib import Path

import pytest

from physics_sim.textures import TEXTURE_STYLES
from physics_sim.view_styles import FORCE_STYLES, GRID_STYLES, TRAIL_STYLES

ROOT = Path(__file__).resolve().parent.parent
PAGES = [ROOT / "README.md", *sorted((ROOT / "docs").glob("*.md"))]


def _links(page: Path) -> list[str]:
    links = re.findall(r"\]\(([^)#]+)\)", page.read_text())
    return [link for link in links if not link.startswith("http")]


@pytest.mark.parametrize("page", PAGES, ids=lambda p: p.name)
def test_links_and_images_exist(page):
    missing = [link for link in _links(page) if not (page.parent / link).exists()]
    assert missing == []


def test_every_style_is_shown_in_2d_and_3d():
    names = [f"grid_{s}" for s in GRID_STYLES]
    names += [f"forces_{s}" for s in FORCE_STYLES]
    names += [f"trails_{s}" for s in TRAIL_STYLES]
    names += [f"texture_{s}" for s in TEXTURE_STYLES]
    shown = _links(ROOT / "docs" / "styles.md")
    for name in names:
        for dims in (2, 3):
            assert f"./image/{name}_{dims}d.png" in shown


def test_every_image_is_used():
    used = {(page.parent / link).resolve() for page in PAGES for link in _links(page)}
    images = {path.resolve() for path in (ROOT / "docs" / "image").glob("*.png")}
    assert images - used == set()
