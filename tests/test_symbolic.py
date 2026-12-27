"""Definitions written as SymPy expressions give the same objects as the equivalent lambdas."""

import subprocess
import sys
import warnings

import numpy as np
import pytest

sp = pytest.importorskip("sympy")

import mathillustrator as mi  # noqa: E402
from mathillustrator._display import caption  # noqa: E402
from mathillustrator._fingerprint import fingerprint  # noqa: E402

z, x, y, k, s, t, n = sp.symbols("z x y k s t n")


def same(A, B, **kw):
    """The arrays of A.data() and B.data() are equal."""
    da, db = A.data(**kw), B.data(**kw)
    assert da.keys() == db.keys()

    def eq(p, q):
        if isinstance(p, (tuple, list)):
            assert len(p) == len(q)
            for u, v in zip(p, q):
                eq(u, v)
        elif isinstance(p, np.ndarray) or isinstance(q, np.ndarray):
            assert np.allclose(np.asarray(p), np.asarray(q), equal_nan=True)

    for key in da:
        eq(da[key], db[key])


@pytest.fixture
def c():
    return mi.param(-0.75 + 0.1j)


@pytest.fixture
def a():
    return mi.param(1.0, (-2, 2))


def test_import_does_not_load_sympy():
    out = subprocess.run([sys.executable, "-c", "import sys, mathillustrator; print('sympy' in sys.modules)"],
                         capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "False"


def test_julia(c):
    J = mi.iterate(z**2 + c, on=mi.plane(-2, 2))
    assert J.state_names == ["z"] and J.params["c"] is c
    same(J, mi.iterate(lambda z, c: z**2 + c, c=c, on=mi.plane(-2, 2)))


def test_henon_state_of_two_variables(a):
    H = mi.iterate((1 - a*x**2 + y, 3*x/10), on=mi.plane(-2, 2))
    assert H.state_names == ["x", "y"]
    same(H, mi.iterate(lambda x, y, a: (1 - a*x**2 + y, 0.3*x), a=a, on=mi.plane(-2, 2)))


def test_newton_with_derivative():
    f = z**3 - 1
    same(mi.iterate(z - f / f.diff(z)), mi.iterate(lambda z: z - (z**3 - 1) / (3*z**2)))


def test_flow(a):
    F = mi.iterate((y, -x + a*(1 - x**2)*y), flow=True, seeds=[0.1 + 0j], steps=300)
    G = mi.iterate(lambda x, y, a: (y, -x + a*(1 - x**2)*y), a=a, flow=True, seeds=[0.1 + 0j], steps=300)
    same(F, G)


def test_step_index_goes_last():
    T = mi.iterate((x + n, y))  # n is the step index, not a coordinate
    assert T.state_names == ["x", "y"] and T.uses_index


def test_regions(a):
    same(mi.region(sp.Eq(y**2, x**3 - a*x)), mi.region(lambda x, y, a: y**2 - (x**3 - a*x), a=a))
    same(mi.region(sp.And(x**2 + y**2 < 1, y > x**2 - a)),
         mi.region(lambda x, y, a: (x**2 + y**2 < 1) & (y > x**2 - a), a=a))


def test_relation():
    m = mi.param(3, (2, 20), integer=True)
    same(mi.relation(sp.Mod(m*k, 50), on=mi.cycle(50)), mi.relation(lambda k, m: m*k % 50, on=mi.cycle(50), m=m))


def test_map_and_constant():
    same(mi.map(sp.sin(z) / z), mi.map(lambda z: np.sin(z) / z))
    C = mi.map(sp.Lambda(z, sp.Integer(2)))  # a constant, with its variable named
    assert np.all(C.data(size=(8, 8))["value"][0] == 2)
    u = mi.param(0.5)
    K = mi.map(u**2, on=mi.interval(0, 1))  # a constant on the domain: the variable is added
    assert K.state_names == ["x"] and np.allclose(K.data(size=(5,))["value"][0], 0.25)


def test_graph_axis_is_not_the_raw_formula():
    k_ = mi.param(3.0, (0.5, 8))
    g = mi.map(sp.exp(-x**2 / 4) * sp.cos(k_ * x), on=mi.interval(-5, 5))
    assert g.render(size=(60, 40)).ylabel == "f(x)"


def test_lambda_fixes_the_order():
    T = mi.map(sp.Lambda((y, x), x + 2*y))
    assert T.state_names == ["y", "x"] and T(1.0, 2.0) == 4.0


def test_start_matrix():
    A = np.array([[2.0, 1], [1, 3]])
    step = lambda X: (X + A @ np.linalg.inv(X)) / 2  # noqa: E731
    same(mi.iterate(step, start=sp.Matrix([[s, t], [t, 1]]), on=mi.plane(-3, 3)),
         mi.iterate(step, start=lambda s, t: [[s, t], [t, 1]], on=mi.plane(-3, 3)), size=(32, 32))


def test_controls_in_expressions(c, a):
    assert str(c**2) == "c**2" and str(2*a) == "2*a" and str(-a) == "-a" and str(1 - a) == "1 - a"
    assert c.widget.label == "c"
    J = mi.iterate(z**2 + c)
    assert J.values() == {"c": c.value}
    assert J.at(c=0.3).values() == {"c": 0.3}
    assert mi.iterate(z**2 + c, c=0.25).values() == {"c": 0.25}  # a value given by name wins


def test_two_controls_with_one_name_stay_apart():
    p, q = mi.param(1.0), mi.param(2.0)
    assert len((p + q).free_symbols) == 2 and p._sympy_() is p._sympy_()
    p._mi_name = q._mi_name = None
    p._mi_symbol = q._mi_symbol = None
    p.widget.label = q.widget.label = "u"
    P, Q = p._sympy_(), q._sympy_()  # one label, two controls
    assert str(P) == str(Q) == "u" and P != Q
    with pytest.raises(TypeError, match="more than one symbol or control"):
        mi.map(z + P + Q)


def test_label_names_the_symbol():
    a_coef = mi.param(-1.0, (-3, 3), label="a")
    assert str(x + a_coef) == "a + x"


def test_fingerprint_follows_the_formula():
    assert fingerprint(mi.map(z**2).fn) == fingerprint(mi.map(z**2).fn)
    assert fingerprint(mi.map(z**2).fn) != fingerprint(mi.map(z**3).fn)


def test_caption_and_describe(c, a):
    assert caption(mi.iterate(z**2 + c)) == r"z \mapsto c + z^{2}"
    assert caption(mi.region(x**2 + y**2 < a)).startswith(r"\left\{\left(x, y\right) :")
    assert caption(mi.iterate((y, -x), flow=True, seeds=[0.1j])).startswith(r"\left(\dot{x}, \dot{y}\right) =")
    assert caption(mi.iterate(lambda z, c: z**2 + c, c=c)) is None
    assert mi.iterate(z**2 + c).describe().facts["definition"] == "z ↦ c + z**2"
    assert mi.region(x**2 + y**2 < a).describe().facts["definition"] == "{(x, y) : x**2 + y**2 < a}"


def test_errors_name_the_symbol():
    with pytest.raises(TypeError, match="mi.param"):
        mi.map(x + y + sp.Symbol("b"))
    with pytest.raises(TypeError, match="neither a variable"):
        mi.map(sp.Lambda(x, x + y))
    u = mi.param(1.0)
    with pytest.raises(TypeError, match="more than one symbol or control"):
        mi.map(sp.Symbol("u") + u)


def test_special_function_without_scipy_warns(monkeypatch):
    import mathillustrator._symbolic as S

    monkeypatch.setattr(S, "_modules", lambda: ["numpy"])
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        Z = mi.map(sp.zeta(z))
    assert any("mpmath" in str(i.message) and "SciPy" in str(i.message) for i in w)
    assert abs(Z(2.0 + 0j) - np.pi**2 / 6) < 1e-12
