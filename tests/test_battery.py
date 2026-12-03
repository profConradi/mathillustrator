"""SPEC §5 acceptance: every battery notebook is <= 5 library lines, has no plotting/UI code,
and runs headless with every output rendering."""

import json
import ast
import importlib.util
import re
from pathlib import Path

import pytest

import mathillustrator as mi

BATTERY = Path(__file__).parent.parent / "battery"
NOTEBOOKS = sorted(BATTERY.glob("[0-9][0-9]_*.py"))
PHASE1 = {"01", "03", "10", "11", "12", "29"}
PHASE2 = {"02", "05", "06", "07", "08", "09", "14", "16", "17", "18", "19", "20"}
PHASE3 = {"04", "13", "15", "21", "22", "23", "24", "25", "26", "27", "28", "30"}
LIMIT = 5
FORBIDDEN = re.compile(r"\bplt\.|matplotlib|\bmo\.ui\b|mo\.(hstack|vstack|sidebar|accordion|tabs|image)\b")


def battery_cells(path: Path) -> list[list[str]]:
    """Source lines of the cells marked '# battery' (comments, blanks and returns dropped)."""
    src = path.read_text().splitlines()
    out = []
    for node in ast.parse(path.read_text()).body:
        if isinstance(node, ast.FunctionDef) and any(
            isinstance(d, ast.Attribute) and d.attr == "cell" for d in node.decorator_list
        ):
            body = src[node.lineno : node.end_lineno]
            if any(line.strip() == "# battery" for line in body):
                out.append([ln for ln in body if ln.strip() and not ln.strip().startswith(("#", "return"))])
    return out


def test_phase_notebooks_exist():
    assert PHASE1 | PHASE2 | PHASE3 <= {p.name[:2] for p in NOTEBOOKS}


@pytest.mark.parametrize("path", NOTEBOOKS, ids=lambda p: p.stem)
def test_line_count_and_no_ui(path):
    cells = battery_cells(path)
    assert cells, "no cell marked # battery"
    lines = [ln for c in cells for ln in c]
    assert len(lines) <= LIMIT, f"{len(lines)} library lines:\n" + "\n".join(lines)
    bad = [ln for ln in lines if FORBIDDEN.search(ln)]
    assert not bad, f"plotting/UI code in the battery cells: {bad}"


@pytest.mark.parametrize("path", NOTEBOOKS, ids=lambda p: p.stem)
def test_runs_headless_and_renders(path):
    spec = importlib.util.spec_from_file_location(f"battery_{path.stem}", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    outputs, defs = mod.app.run()
    kinds = (mi.MathObject, mi.Atlas, mi.Animation, mi.ContactSheet, mi.Compare, mi.Overlay, mi.Projection,
             mi.PoincareSection)
    shown = [o for o in outputs if isinstance(o, kinds)]
    assert shown, "no MathIllustrator object is displayed"
    for o in shown:
        layers = o.render(size=(64, 64), quality=0.5)
        assert layers.layers
        o._display_()  # full display path, outside the browser
        d = o.describe()  # phase 4: every displayed object describes itself, completely
        assert isinstance(d, str) and "unavailable" not in d, d
        json.loads(d.json())
