"""Phase 3: random and relational modes, integers, Poincaré sections, projections, 3D, video."""

import shutil
import subprocess

import numpy as np
import pytest

import mathillustrator as mi
from mathillustrator._sample import component_stats
from mathillustrator._region import count_components
from mathillustrator._relation import stress_layout


def collatz(a=3, b=1, hi=100):
    return mi.iterate(lambda n, a, b: np.where(n % 2 == 1, (a * n + b) // 2, n // 2), a=a, b=b, on=mi.integers(1, hi))


# -- integers ------------------------------------------------------------------------


def test_collatz_cycles_and_transients():
    c = collatz().cycles()
    assert c["periods"] == {1: 2}
    # with the shortcut map T, 27 needs 70 steps to reach 1, so it enters the cycle {1, 2} at 2 after 69
    assert c["transient"][26] == 69
    assert c["transient"][0] == 0 and c["transient"][3] == 1  # 1 is on the cycle; 4 -> 2


def test_collatz_five_has_three_cycles_and_escapes():
    c = collatz(5, 1, 200).cycles()
    assert set(c["periods"]) == {1, 13, 17} and c["periods"][13] == 7
    assert np.isnan(c["transient"]).sum() > 0  # divergent orbits


def test_n_is_the_state_when_it_is_the_only_variable():
    it = collatz()
    assert it.state_names == ["n"] and not it.uses_index


def test_maps_on_integers_must_return_integers():
    it = mi.iterate(lambda n: n / 3, on=mi.integers(1, 10))
    with pytest.raises(TypeError, match="must return integers"):
        it.cycles()


def test_set_of_integers_and_its_projection():
    def isprime(n):
        p = n > 1
        for d in range(2, 201):
            p &= (n % d != 0) | (n == d)
        return p

    P = mi.region(isprime, on=mi.integers(1, 40000))
    assert len(P.elements()) == 4203
    S = mi.project(P, lambda n: np.sqrt(n) * np.exp(2j * np.pi * np.sqrt(n)))
    assert sum(len(t) for t in S.tracks()) == 4203


# -- flows: Poincaré sections, seeds from parameters ---------------------------------


def test_poincare_section_of_the_harmonic_oscillator():
    def seeds(r):
        return np.array([[-r, 0.0], [-2 * r, 0.0]])

    H = mi.iterate(lambda x, y: (y, -x), flow=True, seeds=seeds, r=0.5, dt=0.02, steps=2000)
    S = mi.section(H, x=0)
    pts = S.section_points()
    # x crosses 0 upwards where y = x' > 0: at y = +r on the circle of radius r
    assert len(pts) == 2 and len(pts[0]) >= 5
    assert np.allclose(pts[0][:, 0], 0.5, atol=1e-3) and np.allclose(pts[1][:, 0], 1.0, atol=1e-3)
    assert S.at(r=0.25).section_points()[0][0, 0] == pytest.approx(0.25, abs=1e-3)


def test_section_of_a_flow_projects_and_animates():
    H = mi.iterate(lambda x, y, z: (y, -x, 0 * z), flow=True, seeds=[(-1.0, 0.0, 0.3)], dt=0.05, steps=400)
    S = mi.section(H, x=0)
    assert S.render().space is None  # two remaining coordinates: a plane
    P = mi.project(S, lambda y, z: (z, y))
    assert np.allclose(P.tracks()[0][:, 1], 1.0, atol=1e-2)


# -- random mode -----------------------------------------------------------------------


def test_sampler_points_and_density():
    S = mi.sample(lambda rng, s: s * (rng.standard_normal(5000) + 1j * rng.standard_normal(5000)), s=1.0,
                  size=50_000, on=mi.plane(-4, 4))
    z = S.points()
    assert len(z) == 50_000 and S.kind() == "points"
    assert np.std(z.real) == pytest.approx(1.0, rel=0.05)
    assert S.render(size=(64, 64)).rasters()


def test_an_exhaustive_sampler_is_called_once():
    calls = []

    def all_signs(rng):
        calls.append(1)
        return np.array([1 + 1j, 1 - 1j, -1 + 1j, -1 - 1j])

    S = mi.sample(all_signs, size=10_000, exhaustive=True)
    assert len(S.points()) == 4 and len(calls) == 1


def test_a_seeded_random_sampler_is_not_taken_for_exhaustive():
    def seeded(rng):  # ignores rng, returns the same batch every call
        return np.random.default_rng(1).standard_normal(100) + 0j

    assert len(mi.sample(seeded, size=1000).points()) == 1000


def test_project_rejects_an_unknown_parameter():
    with pytest.raises(TypeError, match="no argument tt"):
        mi.project(mi.map(lambda u: (u, u), on=mi.interval(0, 1)), lambda x, y, t: x, tt=1)


def test_process_is_incremental():
    def walk(rng):
        z = 0j
        path = []
        while True:
            z += rng.choice([1, -1, 1j, -1j])
            path.append(z)
            yield np.array(path)

    D = mi.sample(walk, steps=50)
    a = D.state()
    assert len(a) == 50
    assert np.array_equal(D.state(20), a[:20])  # back: from a fresh, identical run
    assert np.array_equal(D.state(50), a)
    assert len(D.at(steps=80).state()) == 80


def test_largest_cluster_and_component_stats():
    rng = np.random.default_rng(0)
    m = rng.random((6, 40, 40)) < 0.5
    n8, _ = component_stats(m, 8)
    assert np.array_equal(n8, count_components(m))
    full = mi.sample(lambda rng, p: rng.random((32, 32)) < p, p=1.0)
    empty = full.at(p=0.0)
    assert np.allclose(mi.largest(full), 1.0) and np.allclose(mi.largest(empty), 0.0)
    assert mi.largest(full.sweep(p=[0.0, 1.0])).shape == (2, 8)


def test_atlas_of_a_random_object_shows_mean_and_spread():
    P = mi.sample(lambda rng, p: rng.random((48, 48)) < p, p=mi.param(0.5, (0.0, 1.0)), repeats=4)
    L = mi.atlas(P, mi.largest, over="p").render(size=(200, 120))
    assert "realisations" in L.title and len(L.layers) == 3


# -- relational mode -------------------------------------------------------------------


def test_spectrum_of_a_cycle_graph():
    n = 12
    G = mi.relation(lambda i, j: (i - j) % n in (1, n - 1) if np.isscalar(i) else np.isin((i - j) % n, (1, n - 1)),
                    on=mi.integers(0, n - 1))
    ev = np.sort(mi.spectrum(G)[0])
    assert np.allclose(ev, np.sort(2 * np.cos(2 * np.pi * np.arange(n) / n)))


def test_times_table_targets():
    T = mi.relation(lambda k, m: m * k, on=mi.cycle(10), m=2.5)
    i, j, _ = T.edges()
    assert np.allclose(j, np.mod(2.5 * i, 10))


def test_cayley_graph_closure():
    def compose(p, q):
        return tuple(p[i] for i in q)

    S4 = mi.relation(lambda g: [compose(g, (1, 0, 2, 3)), compose(g, (1, 2, 3, 0))], start=(0, 1, 2, 3))
    assert len(S4.elements()) == 24 and len(S4.edges()[0]) == 48
    Z2 = mi.relation(lambda g: [compose(g, (1, 0, 2, 3))], start=(0, 1, 2, 3))
    assert len(Z2.elements()) == 2


def test_stress_layout_of_a_square():
    A = np.array([[0, 1, 0, 1], [1, 0, 1, 0], [0, 1, 0, 1], [1, 0, 1, 0]], float)
    X = stress_layout(A)
    sides = [np.linalg.norm(X[i] - X[(i + 1) % 4]) for i in range(4)]
    assert np.allclose(sides, sides[0], rtol=1e-3)


def test_predicate_relation_on_points():
    pts = np.array([0, 0.1, 1.0, 1.05]) + 0j
    G = mi.relation(lambda p, q, r: np.abs(p - q) < r, on=pts, r=0.2)
    assert G.adjacency().sum() == 4  # two pairs, both directions


# -- curves and surfaces in R^n, 3D scenes ----------------------------------------------


def test_surface_in_space_is_a_3d_scene():
    T = mi.map(lambda u, v: (np.cos(u) * (2 + np.cos(v)), np.sin(u) * (2 + np.cos(v)), np.sin(v)),
               on=mi.plane(0, 2 * np.pi))
    L = T.render()
    assert L.space is not None and L.layers[0].xy.shape[1] == 3
    assert L.space["radius"] == pytest.approx(3.0, rel=0.15)
    assert len(L.to_png((80, 80))) > 100


def test_projection_of_a_surface_in_r4_with_its_own_parameter():
    C = mi.map(lambda u, v: (np.cos(u), np.sin(u), np.cos(v), np.sin(v)), on=mi.plane(0, 2 * np.pi))

    def stereo(x, y, z, w, theta):
        x, w = np.cos(theta) * x - np.sin(theta) * w, np.sin(theta) * x + np.cos(theta) * w
        r = np.sqrt(2)
        return x / (r - w), y / (r - w), z / (r - w)

    P = mi.project(C, stereo, theta=0.0)
    assert P.dim == 3 and "theta" in P.params
    a, b = P.tracks()[0], P.at(theta=1.0).tracks()[0]
    assert not np.allclose(a, b, equal_nan=True)
    # theta = 0: the Clifford torus projects onto a torus of revolution about the z axis
    rho = np.hypot(a[:, 0], a[:, 1])
    assert np.nanstd(rho) > 0 and np.allclose(np.nanmin(rho), np.sqrt(2) - 1, atol=0.02)


# -- video -----------------------------------------------------------------------------


@pytest.mark.skipif(shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None, reason="needs ffmpeg")
def test_animation_saves_an_mp4(tmp_path):
    T = mi.relation(lambda k, m: m * k, on=mi.cycle(60), m=2.0)
    A = mi.animate(T, "m", (2, 5), frames=6)
    path = A.save(tmp_path / "t.mp4", size=(120, 120))
    out = subprocess.run(["ffprobe", "-v", "error", "-count_frames", "-show_entries", "stream=nb_read_frames,width",
                          "-of", "csv=p=0", path], capture_output=True, text=True).stdout.strip()
    assert out == "120,6"


def test_animation_saves_a_gif(tmp_path):
    from PIL import Image

    J = mi.iterate(lambda z, c: z**2 + c, c=-0.7 + 0.2j, on=mi.plane(-1.6, 1.6))
    path = mi.animate(J, "c", [-0.7 + 0.2j, -0.8 + 0.1j, -0.75], frames=4).save(tmp_path / "j.gif", size=(48, 48))
    im = Image.open(path)
    assert im.n_frames == 4 and im.size == (48, 48)


# -- regressions found in the phase-3 review ----------------------------------------------


def test_map_relation_on_arbitrary_elements():
    import itertools

    el = list(itertools.permutations(range(3)))
    R = mi.relation(lambda g: (g[1], g[0], g[2]), on=el)
    i, j, _ = R.edges()
    assert len(i) == 6 and all(el[int(b)] == (el[a][1], el[a][0], el[a][2]) for a, b in zip(i, j))


def test_projection_to_space_without_join_draws_points():
    H = mi.iterate(lambda x, y, z: (-y, x, 0 * z), flow=True, seeds=[(1.0, 0.0, 0.0)], dt=0.05, steps=50)
    assert [type(L).__name__ for L in mi.project(H, lambda x, y, z: (x, y, z)).render().layers] == ["Points"]


def test_graph_distances_with_many_parallel_paths():
    from mathillustrator._relation import graph_distances

    n = 258  # 256 two-step paths from 0 to 257: a uint8 count would wrap to 0
    A = np.zeros((n, n))
    A[0, 1:257] = A[1:257, 0] = A[1:257, 257] = A[257, 1:257] = 1
    assert graph_distances(A)[0, 257] == 2


def test_integer_cycles_in_chunks_match():
    from mathillustrator._objects import integer_cycles

    C = collatz(hi=3000)
    a = integer_cycles(C, C.on.grid(), 300, 1e12)
    b = integer_cycles(C, C.on.grid(), 300, 1e12, budget=100_000)
    assert np.array_equal(a["transient"], b["transient"], equal_nan=True) and a["periods"] == b["periods"]


def test_space_scenes_are_not_linked_in_compare():
    T = mi.map(lambda u, v: (np.cos(u), np.sin(u), v), on=mi.plane(0, 6, -1, 1))
    S = mi.map(lambda u, v: (10 * np.cos(u), 10 * np.sin(u), v), on=mi.plane(0, 6, -1, 1))
    assert T.is_space() and S.is_space()
    mi.compare(T, S)._display_()  # no links: their windows are in different units (checked in the browser)
