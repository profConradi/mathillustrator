"""Core numerics and object model, headless (no browser, no marimo runtime)."""

import numpy as np
import pytest

import mathillustrator as mi
from mathillustrator._fingerprint import CACHE, fingerprint
from mathillustrator._layers import Lines, Raster


# -- parameters ----------------------------------------------------------------------


def test_param_kinds_and_typed_values():
    assert mi.param(0.5, (0, 1)).value == 0.5 and mi.param(0.5, (0, 1)).kind == "real"
    p = mi.param(3, (2, 12), integer=True)
    assert p.value == 3 and isinstance(p.value, int) and p.range == (2, 12)
    z = mi.param(0.3 + 0.2j)
    assert z.value == 0.3 + 0.2j and z.kind == "complex"
    pts = mi.param(np.array([1, 1j, -1]))
    assert pts.kind == "points" and np.allclose(pts.value, [1, 1j, -1])
    assert mi.param("AABAB").value == "AABAB"
    assert mi.param("p4m", choices=["p1", "p4m"]).value == "p4m"
    assert mi.param(np.eye(2)).kind == "array"  # phase 2: real vectors and matrices
    with pytest.raises(ValueError):
        mi.param(5.0, (0, 1))


def test_param_value_follows_widget():
    c = mi.param(0.1 + 0j)
    c.widget.value = [0.5, -0.25]  # what a drag in the browser does
    assert c.value == 0.5 - 0.25j


# -- object model --------------------------------------------------------------------


def test_state_and_params_from_signature():
    c = mi.param(-0.75 + 0.1j)
    f = mi.map(lambda z, c: (z**3 - 1) / (z**2 + c), c=c, on=mi.plane(-2, 2))
    assert f.state_names == ["z"] and f.input == "complex" and f.output() == "complex"
    assert c.widget.label == "c"
    with pytest.raises(TypeError, match="no argument"):
        mi.map(lambda z: z, c=1)


def test_at_substitutes_without_touching_control():
    c = mi.param(0.0 + 0j)
    J = mi.iterate(lambda z, c: z**2 + c, c=c, on=mi.plane(-2, 2))
    J2 = J.at(c=-1 + 0j)
    assert J2.values()["c"] == -1 and J.values()["c"] == 0 and c.value == 0


def test_render_map_domain_colouring():
    L = mi.map(lambda z: z, on=mi.plane(-1, 1)).render(size=(32, 32))
    (r,) = L.rasters()
    assert r.rgba.shape == (32, 32, 4) and r.rgba.dtype == np.uint8


def test_vector_field_gives_streamlines():
    vdp = mi.map(lambda x, y, mu: (y, mu * (1 - x**2) * y - x), mu=1.0, on=mi.plane(-4, 4, -6, 6))
    assert vdp.output() == "vector"
    L = vdp.render()
    assert all(isinstance(layer, Lines) for layer in L.layers)
    assert np.isfinite(L.layers[0].xy).any()


def test_streamlines_are_evenly_spaced():
    """No cell of the spacing grid is crossed by two lines, and the lines cover the picture."""
    from mathillustrator._geometry import streamlines

    extent, density = (-2.0, 2.0, -2.0, 2.0), 24
    lines, _ = streamlines(lambda x, y: (y, 0.5 - x**2), extent, density=density)
    xy = lines.xy
    breaks = np.flatnonzero(np.isnan(xy[:, 0]))
    polys = [p for p in np.split(xy, breaks) if len(p[np.isfinite(p[:, 0])])]
    cell = 4.0 / density
    owner = {}
    for i, p in enumerate(polys):
        p = p[np.isfinite(p[:, 0])]
        for c in {(int((x + 2) / cell), int((y + 2) / cell)) for x, y in p}:
            assert owner.setdefault(c, i) == i
    assert len(owner) > 0.6 * density**2  # few holes


def test_graph_and_parametric_curve():
    g = mi.map(lambda x: np.sin(x), on=mi.interval(0, 6))
    assert g.output() == "scalar" and g.render().aspect == "auto"
    a = np.array([1, 0.5j, 0.2])
    curve = mi.map(lambda t, a: sum(ak * np.exp(1j * k * t) for k, ak in enumerate(a)), a=a, on=mi.interval(0, 2 * np.pi))
    assert curve.output() == "complex" and isinstance(curve.render().layers[0], Lines)


# -- iterative mode ------------------------------------------------------------------


def newton(z, roots):
    p = np.poly(roots)
    return z - np.polyval(p, z) / np.polyval(np.polyder(p), z)


def test_newton_basins_label_the_roots():
    roots = np.array([1, -0.5 + 0.8j, -0.5 - 0.8j])
    N = mi.iterate(newton, roots=roots, on=mi.plane(-2, 2))
    assert N.render_kind() == "fate"
    f = N.fate(N.on.extent, (64, 64))
    labels = f["label"]
    assert set(np.unique(labels)) <= {-1, 0, 1, 2}
    assert (labels >= 0).mean() > 0.95
    # the pixel nearest each root converges to that root
    z = f["final"][0]
    for r in roots:
        X, Y = N.on.grid(64, 64)
        i = np.unravel_index(np.argmin(np.abs(X + 1j * Y - r)), X.shape)
        assert abs(z[i] - r) < 1e-6


def test_julia_escape_and_interior():
    J = mi.iterate(lambda z, c: z**2 + c, c=-0.12 + 0.75j, on=mi.plane(-1.6, 1.6))
    f = J.fate(J.on.extent, (64, 64))
    assert np.isfinite(f["escape"]).mean() > 0.3  # outside escapes
    assert np.isnan(f["escape"][32, 32])  # the centre is in the filled Julia set


def test_period_of_van_der_pol_mu_1():
    vdp = mi.map(lambda x, y, mu: (y, mu * (1 - x**2) * y - x), mu=1.0, on=mi.plane(-4, 4, -6, 6))
    flow = mi.iterate(vdp, seeds=[(2, 0)])
    assert flow.flow and flow.render_kind() == "flow"
    T = mi.period(flow.sweep(mu=[1.0]))
    assert abs(T[0] - 6.6633) < 0.02  # known value for mu = 1


def test_logistic_attractor_and_lyapunov():
    L = mi.iterate(lambda x, r: r * x * (1 - x), r=3.5, on=mi.interval(0, 1))
    assert L.render_kind() == "cobweb"
    A = mi.attractor(L.sweep(r=[3.2]))
    assert A.shape[0] == 1 and np.allclose(np.unique(np.round(A, 4)), [0.513, 0.7995], atol=2e-3)
    lam = mi.lyapunov(L.sweep(r=[4.0, 3.2]))
    assert abs(lam[0] - np.log(2)) < 0.05 and lam[1] < 0
    p = mi.period(L.sweep(r=[2.8, 3.2, 3.5]))
    assert list(p) == [1, 2, 4]


def test_markus_lyapunov_uses_step_index():
    def markus(x, a, b, seq, n):
        r = a if seq[n % len(seq)] == "A" else b
        return r * x * (1 - x)

    L = mi.iterate(markus, a=3.4, b=3.8, seq="AB", seeds=[0.5])
    assert L.uses_index and L.render_kind() == "series"
    lam = mi.lyapunov(L.sweep(a=[3.4, 3.9], b=[3.4, 3.9]))
    assert lam.shape == (2,) and lam[0] < 0 < lam[1]


# -- operators -----------------------------------------------------------------------


def test_atlas_1d_scalar_and_set_valued():
    r = mi.param(3.5, (2.5, 4))
    L = mi.iterate(lambda x, r: r * x * (1 - x), r=r, on=mi.interval(0, 1))
    bif = mi.atlas(L, mi.attractor, over="r")
    lay = bif.render(size=(120, 80))
    assert isinstance(lay.layers[0], Raster) and lay.layers[0].rgba.shape == (80, 120, 4)
    per = mi.atlas(L, mi.period, over={"r": (2.5, 3.4)})
    v = per.evaluate((2.5, 3.4), (50,))
    assert v.shape == (50,) and set(np.unique(v[np.isfinite(v)])) <= {1.0, 2.0}


def test_atlas_2d_and_complex_and_cache():
    J = mi.iterate(lambda z, c: z**2 + c, c=0j, on=mi.plane(-2, 2))
    M = mi.atlas(J, mi.escape_time(seed=0), over={"c": mi.plane(-2.2, 0.8, -1.5, 1.5)})
    v = M.evaluate(M.home(), (40, 40))
    assert v.shape == (40, 40) and np.isnan(v[20, 25]) and np.isfinite(v[0, 0])  # c≈-0.1 inside, corner outside
    before = CACHE.hits
    M.at(c=0.3 + 0j).evaluate(M.home(), (40, 40))  # moving the swept parameter must not recompute
    assert CACHE.hits == before + 1
    assert M.object_at((-1.0, 0.0)).values()["c"] == -1 + 0j


def test_animate_frames():
    J = mi.iterate(lambda z, c: z**2 + c, c=mi.param(-0.8 + 0.156j), on=mi.plane(-1.6, 1.6))
    A = mi.animate(J, "c", lambda t: 0.5 * np.exp(2j * np.pi * t) - 0.25 * np.exp(4j * np.pi * t), frames=8)
    assert len(A.values()) == 8 and A.values()[0] == 0.25 + 0j
    assert A.frame(3).render(size=(16, 16)).rasters()
    assert mi.animate(J, "c", (0, 1j), frames=4).values()[2] == 1j


def test_fingerprint_stable_for_same_source_lambdas():
    f1 = lambda z, c: z**2 + c  # noqa: E731
    f2 = lambda z, c: z**2 + c  # noqa: E731
    f3 = lambda z, c: z**3 + c  # noqa: E731
    assert fingerprint(f1) == fingerprint(f2) != fingerprint(f3)
    assert fingerprint(mi.plane(-1, 1)) == fingerprint(mi.plane(-1, 1))
