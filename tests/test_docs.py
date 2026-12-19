"""Documentation pages (docs/pages) run headless, every object renders and describes itself,
and every page installs the current wheel and links to existing pages."""

import importlib.util
import sys
from pathlib import Path

import pytest

import mathillustrator as mi

DOCS = Path(__file__).parent.parent / "docs"
PAGES = sorted((DOCS / "pages").glob("*.py"))
KINDS = (mi.MathObject, mi.Atlas, mi.Animation, mi.ContactSheet, mi.Compare, mi.Overlay, mi.Projection,
         mi.PoincareSection)


def test_pages_are_consistent():
    sys.path.insert(0, str(DOCS))
    try:
        import build
    finally:
        sys.path.pop(0)
    build.check_pages()  # raises SystemExit on a stale wheel name, a broken link or a wrong navigation line
    assert {p.stem for p in (DOCS.parent / "course").glob("*.py")} == {n for n, _, _ in build.COURSE}
    assert {p.stem for p in PAGES} == {n for n, _, _ in build.NAV}


@pytest.mark.parametrize("path", PAGES, ids=lambda p: p.stem)
def test_page_runs(path):
    spec = importlib.util.spec_from_file_location(f"docs_{path.stem.replace('-', '_')}", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    outputs, _ = mod.app.run()
    for o in [o for o in outputs if isinstance(o, KINDS)]:
        assert o.render(size=(48, 48), quality=0.5).layers
        o._display_()
        assert "unavailable" not in o.describe()
