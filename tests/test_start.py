"""mi.iterate(..., start=...): the initial state as a function of the point of the plane."""

import numpy as np
import pytest

import mathillustrator as mi

A = np.array([[1.0, 4.0], [0.0, 1.0]])  # Northshield, Square roots of 2 x 2 matrices: sqrt(A) = [[1, 2], [0, 1]]


def newton(X, A):
    return (X + A @ np.linalg.inv(X)) / 2


def test_complex_start_is_the_plain_fate():
    T = lambda z, c: z**2 + c  # noqa: E731
    plain = mi.iterate(T, c=-0.75 + 0.1j, on=mi.plane(-1.6, 1.6))
    started = mi.iterate(T, c=-0.75 + 0.1j, start=lambda z: z, on=mi.plane(-1.6, 1.6))
    a, b = plain.fate(plain.on.extent, (40, 40)), started.fate(started.on.extent, (40, 40))
    assert np.array_equal(np.isfinite(a["escape"]), np.isfinite(b["escape"]))


def test_tuple_start():
    # the Henon map started on the line y = 0 of the plane of (a, x0): 2 state variables, any plane
    o = mi.iterate(lambda x, y: (1 - 1.4 * x**2 + y, 0.3 * x), start=lambda a, b: (a, 0 * b), on=mi.plane(-2, 2))
    assert o.render_kind() == "fate"
    assert o.render(size=(32, 32)).xlabel == "a"


def test_matrix_start_and_the_papers_example():
    o = mi.iterate(newton, A=A, start=lambda s, t: [[s, t], [t, 1]], on=mi.plane(-100, 100), steps=20)
    f = o.data(size=(48, 48))
    assert f["escape"].shape == (48, 48) and len(f["final"]) == 4
    assert np.isfinite(f["size"]).mean() > 0.5  # most points neither escape nor converge
    # X0 = [[1, 0], [c, 2]]: X_n -> sqrt(A) for c just below 5/6, not just above (p. 296)
    near = mi.iterate(newton, A=A, start=lambda c, y: [[1, 0 * c], [c, 2 + 0 * c]], on=mi.plane(0.82, 0.85, -1, 1),
                      steps=200)
    g = near.fate(near.on.extent, (31, 3))
    c = np.linspace(0.82, 0.85, 31)
    assert (g["label"][1, c < 0.83] >= 0).all() and (g["label"][1, c > 0.84] < 0).all()
    assert np.allclose([np.nanmedian(x[1, c < 0.83]) for x in g["final"]], [1, 2, 0, 1], atol=1e-6)


def test_singular_matrices_stop_instead_of_raising():
    # X0 = [[s, t], [t, 1]] is singular on the curve s = t^2: the grid hits it exactly at (1, 1) and (0, 0)
    o = mi.iterate(newton, A=A, start=lambda s, t: [[s, t], [t, 1]], on=mi.plane(-1, 1), steps=5)
    f = o.fate((-1, 1, -1, 1), (3, 3))
    assert np.isfinite(f["escape"][1, 1])  # (0, 0): singular from the start


def test_describe_and_errors():
    o = mi.iterate(newton, A=A, start=lambda s, t: [[s, t], [t, 1]], on=mi.plane(-100, 100), steps=20)
    d = o.describe()
    assert "unavailable" not in d and "2×2 matrix" in d and "start: lambda s, t: [[s, t], [t, 1]]" in d
    with pytest.raises(ValueError):
        mi.iterate(newton, A=A, start=lambda s, t: [[s, t], [t, 1]], seeds=[1.0], on=mi.plane(-1, 1))
    with pytest.raises(ValueError):
        mi.iterate(newton, A=A, start=lambda s, t: [[s, t], [t, 1]], on=mi.interval(0, 1))
    with pytest.raises(TypeError):
        mi.iterate(lambda x, y: (y, x), start=lambda s, t: [[s, t], [t, 1]], on=mi.plane(-1, 1))


def test_points_where_the_map_is_undefined_are_found_whatever_the_cause():
    # inv(X - I) is singular at s = 1 although det X = 1 there: the points are found by bisection, not by det X
    T = lambda X: X / 2 + 0.1 * np.linalg.inv(X - np.eye(2))  # noqa: E731
    o = mi.iterate(T, start=lambda s, t: [[s, 0 * t], [0 * t, 0.5 + 0 * t]], on=mi.plane(0, 2), steps=5)
    f = o.fate((0, 2, 0, 2), (3, 3))  # the middle column is s = 1
    assert np.isfinite(f["escape"][:, 1]).all() and (f["escape"][:, 1] == 0).all()
    assert not np.isfinite(f["escape"][:, 0]).any()
