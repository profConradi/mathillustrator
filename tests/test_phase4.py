"""Phase 4: obj.describe(), text descriptions for agents."""

import json

import numpy as np
import pytest

import mathillustrator as mi


def summary(obj):
    return obj.describe().facts["summary"]


def test_a_description_is_text_with_facts():
    c = mi.param(-0.75 + 0.1j)
    f = mi.map(lambda z, c: (z**3 - 1) / (z**2 + c), c=c, on=mi.plane(-2, 2))
    d = f.describe()
    assert isinstance(d, str) and isinstance(d, mi.Description)
    assert "definition: lambda z, c: (z**3 - 1) / (z**2 + c)" in d
    assert d.facts["parameters"]["c"]["control"].startswith("complex, draggable")
    assert json.loads(d.json())["parameters"]["c"]["value"] == "-0.75+0.1j"


def test_zeros_and_poles_of_a_complex_map():
    s = summary(mi.map(lambda z: (z**3 - 1) / (z**2 + 0.5), on=mi.plane(-2, 2)))
    zeros, poles = np.array(s["zeros"], complex), np.array(s["poles"], complex)
    assert len(zeros) == 3 and len(poles) == 2
    assert np.allclose(np.sort_complex(zeros), np.sort_complex(np.roots([1, 0, 0, -1])), atol=0.04)
    assert np.allclose(np.sort(np.abs(poles.imag)), np.sqrt(0.5), atol=0.04)


def test_equilibria_of_a_vector_field():
    s = summary(mi.map(lambda x, y: (y, x - x**3), on=mi.plane(-2.1, 2.1)))  # saddle at 0, centres at +-1
    plus = np.array(s["equilibria of index +1 (nodes, foci, centres)"], complex)
    minus = np.array(s["equilibria of index -1 (saddles)"], complex)
    assert np.allclose(np.sort(plus.real), [-1, 1], atol=0.05) and np.allclose(minus, 0, atol=0.05)


def test_newton_basins_find_the_roots():
    roots = np.array([1, -0.5 + 0.8j, -0.5 - 0.8j])
    N = mi.iterate(lambda z, r: z - np.polyval(np.poly(r), z) / np.polyval(np.polyder(np.poly(r)), z),
                   r=roots, on=mi.plane(-2, 2))
    s = summary(N)
    found = np.array([b["attractor near"] for b in s["attractors (bounded, converging)"]], complex)
    assert len(found) == 3 and all(np.min(np.abs(found - r)) < 1e-6 for r in roots)
    assert s["escaping fraction"] == 0


def test_bifurcation_regimes():
    L = mi.iterate(lambda x, r: r * x * (1 - x), r=mi.param(3.5, (2.5, 4.0)), on=mi.interval(0, 1))
    s = mi.atlas(L, mi.attractor, over="r").describe().facts["summary"]
    values = [g["values"] for g in s["regimes (at most 16 distinct values, 'many' otherwise)"]]
    assert values[:4] == [1, 2, 4, 8] and 3 in values and "many" in values


def test_atlas_of_a_piecewise_constant_invariant():
    L = mi.iterate(lambda x, r: r * x * (1 - x), r=mi.param(3.2, (2.8, 3.5)), seeds=[0.3])
    s = mi.atlas(L, mi.period, over="r").describe().facts["summary"]
    runs = s["piecewise constant"]
    assert [r["value"] for r in runs] == [1, 2, 4]
    assert runs[1]["r"][0] == pytest.approx(3.0, abs=0.02)  # period doubling at r = 3
    assert s["value at the marker"] == 2


def test_collatz_cycles_are_described():
    C = mi.iterate(lambda n: np.where(n % 2 == 1, (3 * n + 1) // 2, n // 2), on=mi.integers(1, 100))
    s = summary(C)
    assert s["cycles"] == [{"smallest element": 1, "period": 2, "integers reaching it": 100}]
    assert s["longest transient"] == {"n": 97, "steps": 74}  # checked by hand-iterating T


def test_region_area_and_components():
    s = summary(mi.region(lambda x, y: (np.hypot(x - 1, y) < 0.5) | (np.hypot(x + 1, y) < 0.5), on=mi.plane(-2, 2)))
    assert s["components"] == 2 and s["area"] == pytest.approx(2 * np.pi * 0.25, rel=0.05)


def test_relation_and_sample_and_process():
    def compose(p, q):
        return tuple(p[i] for i in q)

    S4 = mi.relation(lambda g: [compose(g, (1, 0, 2, 3)), compose(g, (1, 2, 3, 0))], start=(0, 1, 2, 3))
    s = summary(S4)
    assert s["elements"] == 24 and s["components"] == 1
    gauss = summary(mi.sample(lambda rng: rng.standard_normal(10_000), size=50_000))
    assert gauss["mean"] == pytest.approx(0, abs=0.02) and gauss["sd"] == pytest.approx(1, abs=0.02)

    def walk(rng):
        z = 0j
        pts = [z]
        while True:
            z += rng.choice([1, -1, 1j, -1j])
            pts.append(z)
            yield np.array(pts)

    assert summary(mi.sample(walk, steps=30))["points"] == 31


def test_descriptions_follow_the_parameters():
    R = mi.region(lambda x, y, r: x**2 + y**2 < r**2, r=0.5, on=mi.plane(-2, 2))
    a, b = summary(R)["area"], summary(R.at(r=1.0))["area"]
    assert b / a == pytest.approx(4, rel=0.05)


def test_composites_describe_their_parts_once():
    H = mi.iterate(lambda x, y: (y, -x), flow=True, seeds=[(1.0, 0.0)], dt=0.05, steps=200)
    d = mi.compare(H, mi.overlay(H, mi.project(H, lambda x, y: (x, -y)))).describe()
    assert d.count("definition: lambda x, y: (y, -x)") == 1 and "same as: described above" in d
    A = mi.animate(mi.map(lambda z, c: z**2 + c, c=0.1, on=mi.plane(-1, 1)), "c", (0.0, 1.0), frames=10)
    assert A.describe().facts["frames"] == 10


def test_lambda_definition_is_extracted_from_a_call_with_several_lambdas():
    f = mi.map(lambda x, y: (x, y), on=mi.plane(-1, 1)); g = mi.map(lambda u, v: (v, -u), on=mi.plane(-1, 1))  # noqa: E702
    assert f.describe().facts["definition"] == "lambda x, y: (x, y)"
    assert g.describe().facts["definition"] == "lambda u, v: (v, -u)"


def test_a_failing_statistic_does_not_raise():
    bad = mi.map(lambda z: z, on=mi.plane(-1, 1))
    bad.output = lambda: 1 / 0  # a broken object still answers
    assert "unavailable: ZeroDivisionError" in bad.describe()
