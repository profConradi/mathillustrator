"""Defects found in the review of 0.1.1: each test failed before its fix."""

import functools
import subprocess
import sys
import threading
import types

import numpy as np
import pytest

import mathillustrator as mi
from mathillustrator import _display, _theme
from mathillustrator._fingerprint import LRU, fingerprint


def define(src, **names):
    """The function ``f`` of a cell whose globals are ``names``."""
    ns = {"np": np, **names}
    exec(src, ns)
    return ns["f"]


# -- 1. cache keys ---------------------------------------------------------------------


@pytest.mark.parametrize("a, b", [
    ([1], [2]), ((1,), (2,)), ({0: 1}, {0: 2}), ([[1, 2]], [[1, 3]]), ({1}, {2}),
    (np.array([1]), np.array([2])), (np.arange(3), np.arange(3.0))])
def test_a_global_container_is_part_of_the_definition(a, b):
    src = "def f(z): return z + K"
    assert fingerprint(define(src, K=a)) != fingerprint(define(src, K=b))
    assert fingerprint(define(src, K=a)) == fingerprint(define(src, K=a))


def test_editing_a_global_list_changes_the_picture():
    src = "def f(z): return np.polyval(np.poly(roots), z)"
    a, b = (mi.map(define(src, roots=r)).render(size=(16, 16)).rasters()[0].rgba
            for r in ([1, 1j, -1], [0.5, 2j, -1]))
    assert not np.array_equal(a, b)


class Shift:
    def __init__(self, k):
        self.k = k

    def method(self, z):
        return z + self.k

    def __call__(self, z):
        return z + self.k


class Slotted:
    __slots__ = ("k",)

    def __init__(self, k):
        self.k = k


def test_callables_are_told_apart_by_what_they_compute():
    src = "def f(z): return K(z)"
    for make in (lambda k: Shift(k).method, Shift, lambda k: functools.partial(pow, k), lambda k: Slotted(k),
                 lambda k: np.vectorize(define(f"def f(z): return z + {k}")),
                 lambda k: type("C", (), {"g": define(f"def f(z): return z + {k}")})):
        assert fingerprint(define(src, K=make(1))) != fingerprint(define(src, K=make(2)))
        assert fingerprint(define(src, K=make(1))) == fingerprint(define(src, K=make(1)))
    assert fingerprint(Shift(1).method) != fingerprint(Shift(2).method)


def test_compiled_functions_are_told_apart():
    numba = pytest.importorskip("numba")
    a, b, c = (numba.njit(define(f"def f(z): return z + {k}")) for k in (1, 2, 1))
    assert fingerprint(a) != fingerprint(b) and fingerprint(a) == fingerprint(c)


def test_argument_names_are_part_of_the_definition():
    assert fingerprint(define("def f(z, a, b): return a*z + b")) != fingerprint(define("def f(z, b, a): return b*z + a"))


def test_a_long_chain_of_helpers_is_followed_to_the_end():
    def chain(k):
        return define(f"def h0(z): return z + {k}\n" + "".join(
            f"def h{i}(z): return h{i - 1}(z)\n" for i in range(1, 12)) + "f = h11")

    assert fingerprint(chain(1)) != fingerprint(chain(2)) and fingerprint(chain(1)) == fingerprint(chain(1))


def test_recursive_definitions_and_containers():
    src = "def g(n): return f(n - 1)\ndef f(n): return 1 if n < {k} else g(n)"
    assert fingerprint(define(src.format(k=1))) == fingerprint(define(src.format(k=1)))
    assert fingerprint(define(src.format(k=1))) != fingerprint(define(src.format(k=2)))
    loop = [1]
    loop.append(loop)
    assert fingerprint(loop) == fingerprint(loop)


def test_objects_that_cannot_be_read_never_share_a_key():
    keys = {fingerprint(iter([k])) for k in range(200)}  # each is freed at once: id() would be reused
    assert len(keys) == 200


def test_the_cache_survives_threads():
    cache, errors = LRU(maxsize=4), []

    def work(seed):
        rng = np.random.default_rng(seed)
        try:
            for k in rng.integers(0, 12, 4000):
                assert cache.get(str(k), lambda k=k: k) == k
        except Exception as e:
            errors.append(e)

    threads = [threading.Thread(target=work, args=(i,)) for i in range(8)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert not errors and len(cache._d) <= 4


# -- 2. keys of operators ----------------------------------------------------------------


def test_contact_sheets_of_different_values_differ():
    R = mi.iterate(lambda x, y, A: (A[0, 0] * x, A[1, 1] * y), A=np.eye(2), on=mi.plane(-1, 1))
    assert fingerprint(mi.contact_sheet(R, {"A": [np.eye(2)]})) != fingerprint(mi.contact_sheet(R, {"A": [5 * np.eye(2)]}))
    L = mi.iterate(lambda x, r: r * x * (1 - x), r=3.5, on=mi.interval(0, 1))
    assert fingerprint(mi.contact_sheet(L, {"r": [3.56991]})) != fingerprint(mi.contact_sheet(L, {"r": [3.57011]}))


def test_atlases_of_different_function_systems_differ():
    def key(k):
        g = mi.generate([lambda z, a: z / k + a, lambda z, a: z / 2 - a], a=0.3)
        return fingerprint(mi.atlas(g, np.size, {"a": (0, 1)}))

    assert key(2) != key(3)


# -- 3. one Möbius generator ----------------------------------------------------------------


def test_the_group_of_one_moebius_generator_ends():
    code = ("import numpy as np, mathillustrator as mi\n"
            "z, w = mi.generate(np.array([[[2, 0], [0, .5]]], complex)).limit_points()\n"
            "assert len(z) and np.isfinite(z).all()\n"
            "assert min(abs(z)) < 1e-6 and max(abs(z)) > 1e6")  # it accumulates at the fixed points 0 and infinity
    subprocess.run([sys.executable, "-c", code], check=True, timeout=30)


# -- 4, 9. sessions and themes ------------------------------------------------------------------


def test_sessions_do_not_share_viewers(monkeypatch):
    class Session:
        pass

    def slot(session):
        monkeypatch.setattr(_theme, "_session", lambda: session)
        monkeypatch.setattr(_display, "_session", lambda: session, raising=False)
        monkeypatch.setattr(_display, "_exec_context", lambda ec=types.SimpleNamespace(cell_id="Hbol"): ec)
        return _display.viewer_slot("object")

    a, b = Session(), Session()
    first = slot(a)
    assert slot(b) is not first and slot(a) is first  # a cell that runs again keeps its viewer


def test_a_plain_thread_can_use_the_theme_of_the_notebook(monkeypatch):
    local = threading.local()
    local.session = types.SimpleNamespace()
    dark = _theme.replace(_theme.DEFAULT, name="dark")
    setattr(local.session, _theme._SLOT, dark)
    monkeypatch.setattr(_theme, "_session", lambda: getattr(local, "session", None))
    seen = []

    def export(theme):
        with _theme.using(theme):
            seen.append(_theme.current().name)

    t = threading.Thread(target=export, args=(_theme.current(),))
    t.start()
    t.join()
    assert seen == ["dark"]


# -- 5. integers -----------------------------------------------------------------------------------


@pytest.mark.parametrize("T", [lambda n: n * n, lambda n: n**3, lambda n: n**2 * 2**20])
def test_overflow_is_an_escape_not_a_cycle(T):
    c = mi.iterate(T, on=mi.integers(0, 4)).cycles()
    assert c["cycle"][0] == 0 and c["transient"][0] == 0
    assert np.isnan(c["transient"][2:]).all() and np.isfinite(c["escape"][2:]).all()


def test_integer_maps_that_only_take_integers_still_work():
    c = mi.iterate(lambda n: (n ^ 5) & 7, on=mi.integers(0, 7)).cycles()
    assert (c["period"] == 2).all()
    collatz = mi.iterate(lambda n: np.where(n % 2 == 0, n // 2, 3 * n + 1), on=mi.integers(1, 30)).cycles()
    assert (collatz["cycle"] == 1).all() and collatz["transient"][26] == 109


# -- 6. a parameter written before a variable --------------------------------------------------------


def test_parameters_may_come_before_the_variables():
    x = np.array([0.1, 0.2])
    a, b = mi.map(lambda c, z: z**2 + c, c=0.1), mi.map(lambda z, c: z**2 + c, c=0.1)
    assert np.array_equal(a.evaluate((x,))[0], b.evaluate((x,))[0]) and np.array_equal(a(x), b(x))
    s = mi.section(mi.region(lambda a, x, y: x**2 + y**2 < a), a=1.0)
    t = mi.section(mi.region(lambda x, y, a: x**2 + y**2 < a), a=1.0)
    assert np.array_equal(s.data((16, 16))["value"], t.data((16, 16))["value"])
    o = mi.iterate(lambda x: x / 2, seeds=[0.5], on=mi.interval(0, 1))
    p = mi.project(o, lambda theta, x: (x * np.cos(theta), x * np.sin(theta)), theta=1.0)
    q = mi.project(o, lambda x, theta: (x * np.cos(theta), x * np.sin(theta)), theta=1.0)
    assert np.array_equal(p.tracks()[0], q.tracks()[0])
    g = mi.generate([lambda a, z: z / 2 + a, lambda a, z: z / 2 - a], a=0.3)
    h = mi.generate([lambda z, a: z / 2 + a, lambda z, a: z / 2 - a], a=0.3)
    assert np.array_equal(g.limit_points()[0], h.limit_points()[0])


# -- 7. integer axes ---------------------------------------------------------------------------------


def test_an_atlas_over_two_integers_sees_integers():
    n, m = (mi.param(3, (1, 4), integer=True) for _ in range(2))
    lattice = mi.sample(lambda rng, n, m: rng.random((n + 2, m + 2)) < 0.5, n=n, m=m, repeats=1)
    A = mi.atlas(lattice, mi.largest, over=["n", "m"])
    assert A.evaluate(A.home(), (4, 4)).shape == (4, 4)
    v = A.object_at((3.4, 2.6)).values()
    assert v == {"n": 3, "m": 3} and all(isinstance(x, int) for x in v.values())


def test_integer_atlas_data_gives_the_values_used():
    n = mi.param(3, (1, 8), integer=True)
    A = mi.atlas(mi.iterate(lambda x, n: x / n, n=n, on=mi.interval(0, 1)), mi.period, over="n")
    xs = A.data((6,))["n"]
    assert np.array_equal(xs, np.round(xs))


# -- 8. images ------------------------------------------------------------------------------------------


def test_images_with_the_same_centre_are_kept():
    square = np.array([1 + 1j, -1 + 1j, -1 - 1j, 1 - 1j])
    s = np.sqrt(0.5)
    g = mi.generate(np.array([[[s, -s, 0], [s, s, 0]]]), start=square, depth=5)
    assert len(g.images()[0]) == 2  # a rotation by 45 degrees; the next one gives the first square again


# -- smaller ones -------------------------------------------------------------------------------------------


def test_a_transient_of_zero_is_zero():
    it = mi.iterate(lambda x, n: np.where(n < 1000, -x, x), seeds=[0.5], on=mi.interval(-1, 1))
    assert mi.period(it) == 1 and mi.period(transient=0)(it) == 2


# -- found by reading the fixes again --------------------------------------------------------------------------


def test_an_unreadable_object_has_no_key_in_another_session():
    """Keys also name files on disk: a number that starts again from 0 would find those of another notebook."""
    code = ("import numpy as np\nfrom mathillustrator._fingerprint import fingerprint\n"
            "print(fingerprint(np.frompyfunc(lambda x: x + {}, 1, 1)))")
    a, b = (subprocess.run([sys.executable, "-c", code.format(k)], check=True, capture_output=True, text=True).stdout
            for k in (1, 2))
    assert a != b


def test_an_atlas_over_an_integer_allows_negative_powers():
    n = mi.param(2, (1, 6), integer=True)
    it = mi.iterate(lambda x, n: x * 2 ** (-n) + 0.1, n=n, on=mi.interval(0, 1))
    A = mi.atlas(it, mi.lyapunov, over="n")
    assert np.allclose(A.evaluate((1, 6), (6,)), -np.arange(1, 7) * np.log(2), atol=1e-4)
