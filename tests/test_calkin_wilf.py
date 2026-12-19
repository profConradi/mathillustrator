"""The Calkin-Wilf tree: Newman's sequence is its row-by-row reading."""

from fractions import Fraction
import importlib.util
from pathlib import Path

import numpy as np

import mathillustrator as mi

spec = importlib.util.spec_from_file_location(
    "calkin_wilf", Path(__file__).parent.parent / "examples" / "calkin_wilf.py")
cw = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cw)


def test_sequence_is_the_tree_row_by_row():
    row, tree = [Fraction(1)], []
    for _ in range(8):
        tree += row
        row = [c for q in row for c in (q / (1 + q), 1 + q)]
    assert cw.rationals(255) == tree and len(set(tree)) == 255


def test_drawn_relation_is_a_tree():
    R = mi.relation(lambda q: [q / (1 + q), 1 + q], on=cw.rationals(63))
    i, j, t = R.edges()
    assert sorted(j) == list(range(1, 63))  # every node but the root has exactly one parent
    assert (j == 2 * i + 1 + t).all()


def test_float_orbit_follows_the_exact_one():
    it = mi.iterate(lambda q: 1 / (2 * np.floor(q + 1e-9) - q + 1), seeds=[1.0], steps=254, on=mi.interval(0, 8))
    orbit = np.ravel(it.data()["orbits"] if "orbits" in it.data() else it.data()["tracks"][0])
    assert np.allclose(orbit, [float(q) for q in cw.rationals(255)], rtol=1e-9)
