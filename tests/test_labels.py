"""Labels on the nodes of mi.relation."""

from fractions import Fraction

import numpy as np
import pytest

import mathillustrator as mi
from mathillustrator._layers import Texts
from mathillustrator._raster import draw
from mathillustrator._relation import _label


def ring(n, **kw):
    return mi.relation(lambda k: (k + 1) % n, on=mi.integers(0, n - 1), **kw)


def texts(obj, size=None):
    return [t for L in obj.render(size=size).layers if isinstance(L, Texts) for t in L.text]


def test_automatic_labels_only_on_small_graphs():
    assert texts(ring(5)) == ["0", "1", "2", "3", "4"]
    assert len(texts(ring(63))) == 63 and texts(ring(64)) == []
    assert texts(ring(5), size=(120, 120)) == []  # a thumbnail
    assert texts(mi.relation(lambda w: w, on=["a", "a long sentence"])) == []


def test_labels_can_be_removed_or_forced():
    assert texts(ring(5, labels=False)) == []
    assert len(texts(ring(64, labels=True))) == 64
    with pytest.raises(TypeError, match="labels="):
        ring(5, labels="no")


def test_sets_with_positions_have_no_automatic_labels():
    pts = np.array([0, 1, 1j])
    near = lambda p, q: abs(p - q) < 1.1  # noqa: E731
    assert texts(mi.relation(near, on=pts)) == []
    assert len(texts(mi.relation(near, on=pts, labels=True))) == 3
    assert texts(mi.relation(lambda k: 2 * k, on=mi.cycle(7))) == []
    assert texts(mi.relation(lambda k: 2 * k, on=mi.cycle(7), labels=True)) == list("0123456")


@pytest.mark.parametrize("x, text", [
    (Fraction(3, 2), "3/2"), (7, "7"), (0.25, "0.25"), ("ab", "ab"), ((2, 1, 3, 0), "2130"), ((10, 2), "10,2"),
    (np.array([[1, 2], [0, 1]]), "[1 2; 0 1]"), (frozenset({2, 1}), "{1,2}"), ((), "()")])
def test_label_text(x, text):
    assert _label(x) == text


def test_labels_reach_the_viewer_and_the_png():
    L = ring(5).render()
    spec, blobs = L.to_wire()
    t = spec["layers"][-1]
    assert t["type"] == "texts" and t["text"] == list("01234") and len(blobs[t["blob"]]) == 5 * 2 * 4
    assert (draw(L, (300, 300)) != draw(ring(5, labels=False).render(), (300, 300))).any()
