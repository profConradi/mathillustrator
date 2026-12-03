"""Example notebooks run headless and every displayed object renders."""

import importlib.util
from pathlib import Path

import pytest

import mathillustrator as mi

EXAMPLES = sorted((Path(__file__).parent.parent / "examples").glob("*.py"))


@pytest.mark.parametrize("path", EXAMPLES, ids=lambda p: p.stem)
def test_example_runs(path):
    spec = importlib.util.spec_from_file_location(f"example_{path.stem}", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    outputs, _ = mod.app.run()
    kinds = (mi.MathObject, mi.Atlas, mi.Animation, mi.ContactSheet, mi.Compare, mi.Overlay, mi.Projection,
             mi.PoincareSection)
    shown = [o for o in outputs if isinstance(o, kinds)]
    assert shown
    for o in shown:
        assert o.render(size=(48, 48), quality=0.5).layers
