"""Phase 2: implicit and generative modes, new parameter kinds, contact_sheet, compare,
overlay, project, section. Known values wherever there are any."""

import numpy as np
import pytest

import mathillustrator as mi
from mathillustrator._generate import broadcast_nested, parse_rules
from mathillustrator._region import count_components

# -- parameters ----------------------------------------------------------------------


def test_array_param_round_trip():
    A = mi.param(np.eye(2))
    assert A.kind == "array" and np.allclose(A.value, np.eye(2))
    stack = mi.param(np.zeros((4, 2, 3)))
    assert stack.value.shape == (4, 2, 3)
    assert stack.encode(np.ones((4, 2, 3)))[3][1][2] == 1.0
    with pytest.raises(NotImplementedError):
        mi.param(np.eye(2) * 1j)


def test_point_set():
    s = mi.points([(1, 2), 0.5j])
    assert s.kind == "pointset" and np.allclose(s.value, [1 + 2j, 0.5j])
    assert mi.points([]).value.size == 0


def test_entry_of_an_array_parameter():
    m = mi.map(lambda x, A: A[0] * x, A=np.array([1.0, 2.0]), on=mi.interval(0, 1))
    m2 = m.at(**{"A[0]": 5.0})
    assert m2.values()["A"][0] == 5.0 and m.values()["A"][0] == 1.0


# -- implicit mode -----------------------------------------------------------------------


def test_region_kinds():
    assert mi.region(lambda x, y: x * x + y * y < 1).kind() == "set"
    assert mi.region(lambda x, y: x * x + y * y - 1).kind() == "level"
    assert mi.region(lambda z: np.argmin(np.abs(z[..., None] - np.array([0, 1])), -1)).kind() == "partition"


def test_area_of_the_unit_disc():
    disc = mi.region(lambda x, y: x * x + y * y < 1, on=mi.plane(-1.5, 1.5))
    assert abs(mi.area(disc, resolution=400)[0] - np.pi) < 0.02


def test_components_follow_the_discriminant():
    # y^2 = x^3 + a x + b has two real components iff -4a^3 - 27b^2 > 0
    E = mi.region(lambda x, y, a, b: y**2 - x**3 - a * x - b, a=0.0, b=0.0, on=mi.plane(-3, 3))
    rng = np.random.default_rng(1)
    a, b = rng.uniform(-3, 3, 400), rng.uniform(-3, 3, 400)
    n = mi.components(E.sweep(a=a, b=b))
    disc = -4 * a**3 - 27 * b**2
    clear = np.abs(disc) > 2  # away from the singular curves
    assert np.all((n[clear] == 2) == (disc[clear] > 0))


def test_count_components_batch():
    m = np.zeros((2, 9, 9), bool)
    m[0, 1, 1] = m[0, 7, 7] = True  # two isolated pixels
    m[1, 2:7, 4] = True  # a segment ...
    m[1, 7, 5] = True  # ... with a diagonal neighbour (8-connected)
    assert list(count_components(m)) == [2, 1]


def test_section_turns_a_coordinate_into_a_parameter():
    def stable(a, b, c):
        a, b, c = np.broadcast_arrays(a, b, c)
        C = np.zeros(a.shape + (3, 3))
        C[..., 0, 0], C[..., 0, 1], C[..., 0, 2] = -a, -b, -c
        C[..., 1, 0] = C[..., 2, 1] = 1
        return np.all(np.abs(np.linalg.eigvals(C)) < 1, axis=-1)

    R = mi.region(stable, on=mi.plane(-3, 3))
    with pytest.raises(ValueError, match="mi.section"):
        R.render()
    S = mi.section(R, c=0.0)
    assert S.state_names == ["a", "b"] and "c" in S.params
    # at c = 0: x (x^2 + a x + b), stable iff the quadratic is: the triangle |a| - 1 < b < 1, area 4
    assert abs(mi.area(S, resolution=300)[0] - 4.0) < 0.08
    # composition (problem 30 shape): an atlas over the section's parameter
    at = mi.atlas(mi.section(R, c=mi.param(0.0, (-1, 1))), mi.area, over="c")
    assert at.evaluate((-0.5, 0.5), (5,)).shape == (5,)


# -- generative mode ------------------------------------------------------------------------


def test_broadcast_nested():
    mu = np.array([1.0, 2.0, 3.0])
    G = broadcast_nested([[[1, 2], [0, 1]], [[1, 0], [mu, 1]]])
    assert G.shape == (3, 2, 2, 2) and G[2, 1, 1, 0] == 3.0 and G[0, 0, 0, 1] == 2


def test_rules_and_turtle():
    assert parse_rules("F -> F+F; X → FX") == {"F": "F+F", "X": "FX"}
    koch = mi.generate("F -> F+F-F-F+F", start="F", depth=2, angle=90)
    assert koch.word().count("F") == 25
    xy = koch.turtle()
    assert np.allclose(xy[-1], [0, 9])  # the quadratic Koch curve ends 3^2 steps up the y axis (heading up)


def test_cellular_automaton_rule_90_is_pascal_mod_2():
    ca = mi.generate(lambda l, c, r, rule: (rule >> (4 * l + 2 * c + r)) & 1, rule=90, depth=16)
    rows = ca.spacetime()
    from math import comb

    centre = rows.shape[1] // 2
    for n in range(16):
        expect = [comb(n, k) % 2 for k in range(n + 1)]
        got = rows[n, centre - n : centre + n + 1 : 2]
        assert list(got) == expect


def test_ifs_attractor_lies_in_the_unit_square():
    sierpinski = np.array([[[0.5, 0, 0], [0, 0.5, 0]], [[0.5, 0, 0.5], [0, 0.5, 0]], [[0.5, 0, 0.25], [0, 0.5, 0.5]]])
    S = mi.generate(sierpinski, on=mi.plane(0, 1))
    z, which = S.limit_points()
    assert z.real.min() > -1e-6 and z.real.max() < 1 + 1e-6 and set(np.unique(which)) == {0, 1, 2}
    # points of the Sierpinski triangle avoid the central removed triangle
    centre = (np.abs(z - (0.5 + 0.25j)) < 0.08)
    assert centre.mean() < 1e-3


def test_moebius_group_limit_set_is_invariant():
    G = mi.generate(lambda mu: [[[1, 2], [0, 1]], [[1, 0], [mu, 1]]], mu=3j)
    assert G.is_group and G.generators().shape == (1, 2, 2, 2)
    z, _ = G.limit_points()
    assert np.isfinite(z).all() and len(z) > 1000


def test_reflection_group_images_alternate():
    T = mi.generate([lambda z: np.conj(z), lambda z: -np.conj(z), lambda z: 2 - np.conj(z)],
                    start=np.array([0.1 + 0.1j, 0.9 + 0.1j, 0.5 + 0.8j]), depth=3)
    imgs, lev, first = T.images()
    assert T._involutions() and len(imgs) == len(np.unique(np.round(imgs.mean(1), 6)))


# -- operators -----------------------------------------------------------------------------------


def test_contact_sheet_cells_and_targets():
    rule = mi.param(30, (0, 255), integer=True)
    ca = mi.generate(lambda l, c, r, rule: (rule >> (4 * l + 2 * c + r)) & 1, rule=rule, depth=8)
    sheet = mi.contact_sheet(ca, over={"rule": range(256)})
    assert len(sheet.cells) == 256 and sheet.cols * sheet.rows >= 256
    assert sheet.cell(110).values()["rule"] == 110
    from mathillustrator._display import _sheet_selected, _sheet_targets

    assert _sheet_selected(sheet) == 30
    assert _sheet_targets(sheet)[0]["values"][7] == 7


def test_contact_sheet_over_an_entry_and_of_an_atlas():
    A = mi.param(np.array([[[0.5, 0, 0], [0, 0.5, 0]], [[0.5, 0, 0.5], [0, 0.5, 0]]]))
    F = mi.generate(A, on=mi.plane(0, 1))
    sheet = mi.contact_sheet(F, over={"generators[1, 0, 2]": [0.2, 0.4]})
    assert sheet.cell(1).values()["generators"][1, 0, 2] == 0.4
    L = mi.iterate(lambda x, r: r * x * (1 - x), r=mi.param(3.0, (2.5, 4)), on=mi.interval(0, 1))
    s2 = mi.contact_sheet(mi.atlas(L, mi.attractor, over="r"), over={"r": [3.0, 3.5]})
    assert s2.render_cell(0).layers


def test_project_overlay_compare():
    seeds = mi.points([(0.1, 0.2)])
    B = mi.iterate(lambda x, y: ((x + 0.3) % 1, y), seeds=seeds, steps=10, on=mi.plane(0, 1))
    P = mi.project(B, lambda x, y: np.exp(2j * np.pi * x) * (1 + y), join=True)
    tr = P.data()["tracks"]
    assert len(tr) == 1 and tr[0].shape == (11, 2) and np.allclose(np.hypot(*tr[0].T), 1.2)
    circle = mi.map(lambda t: np.exp(1j * t), on=mi.interval(0, 2 * np.pi))
    O = mi.overlay(circle, P)
    assert len(O.render(size=(64, 64)).layers) == 2
    C = mi.compare(B, O)
    assert C.controls() == [seeds]
