"""Feigenbaum's universal function: the example is right, and functions that overflow draw cleanly."""

import importlib.util
import warnings
from pathlib import Path

import numpy as np

import mathillustrator as mi

PATH = Path(__file__).parent.parent / "examples" / "feigenbaum.py"
spec = importlib.util.spec_from_file_location("feigenbaum", PATH)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
g = mod.g


def test_g_solves_the_functional_equation():
    alpha = 1 / g(1.0, 8)
    assert abs(alpha + 2.502907875) < 1e-6
    z = np.linspace(-1, 1, 50) + 0.3j
    assert np.abs(g(z, 8) - alpha * g(g(z / alpha, 8), 8)).max() < 1e-6


def test_overflow_draws_without_warnings():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        for o in (mi.map(g, n=8, on=mi.plane(-30, 30)), mi.iterate(lambda z: g(z), on=mi.plane(-4, 4))):
            o.render(size=(64, 64))


def test_fast_escape_is_never_undecided():
    # g grows far faster than z^2: the smooth escape time used to be negative, and was drawn as "undecided"
    f = mi.iterate(lambda z: g(z), on=mi.plane(-4, 4)).fate((-4, 4, -4, 4), (64, 64))
    e = f["escape"]
    assert np.isfinite(e[0, 0]) and np.nanmin(e) >= 0


def test_describe_invents_no_poles():
    # every approximation of g is a polynomial; aliasing of its argument near the edge used to give "poles"
    s = mi.map(g, n=6, on=mi.plane(-6, 6)).describe().facts["summary"]
    assert s["poles"] == [] and len(s["zeros"]) > 8
    assert any(k.startswith("unresolved") for k in s)


def test_a_zero_on_the_edge_of_a_grid_cell_is_found_once():
    s = mi.map(lambda z: z * (z - 1), on=mi.plane(-2, 2)).describe().facts["summary"]
    assert len(s["zeros"]) == 2 and s["poles"] == [] and not any(k.startswith("unresolved") for k in s)
