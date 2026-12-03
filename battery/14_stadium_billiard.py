# /// script
# requires-python = ">=3.11"
# dependencies = ["marimo>=0.25.2", "numpy", "mathillustrator"]
#
# [tool.uv.sources]
# mathillustrator = { path = "..", editable = true }
# ///

import marimo

__generated_with = "0.26.0"
app = marimo.App(width="medium")

with app.setup:
    import marimo as mo
    import numpy as np

    import mathillustrator as mi


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    # 14 · Stadium billiard: Birkhoff coordinates and the table

    Left: the billiard map in Birkhoff coordinates $(s, p)$ (arc length as a fraction of the
    perimeter, tangential velocity). Right: the same orbits drawn in the table. Click on the left to add
    an orbit; both views follow.
    """)


@app.function
def frame(u, a):
    """Point and unit tangent at arc length u, counter-clockwise from (-a, -1)."""
    u = np.mod(u, 4 * a + 2 * np.pi)
    x, y, tx, ty = (np.empty_like(u) for _ in range(4))
    s1, s2 = u < 2 * a, (u >= 2 * a) & (u < 2 * a + np.pi)
    s3, s4 = (u >= 2 * a + np.pi) & (u < 4 * a + np.pi), u >= 4 * a + np.pi
    x[s1], y[s1], tx[s1], ty[s1] = -a + u[s1], -1, 1, 0
    f = -np.pi / 2 + (u[s2] - 2 * a)
    x[s2], y[s2], tx[s2], ty[s2] = a + np.cos(f), np.sin(f), -np.sin(f), np.cos(f)
    x[s3], y[s3], tx[s3], ty[s3] = a - (u[s3] - 2 * a - np.pi), 1, -1, 0
    f = np.pi / 2 + (u[s4] - 4 * a - np.pi)
    x[s4], y[s4], tx[s4], ty[s4] = -a + np.cos(f), np.sin(f), -np.sin(f), np.cos(f)
    return x, y, tx, ty


@app.function
def boundary(s, a):
    """Point of the stadium at arc length s (a fraction of the perimeter)."""
    x, y, _, _ = frame(np.asarray(s, float) * (4 * a + 2 * np.pi), a)
    return x + 1j * y


@app.function
def stadium(s, p, a):
    """Billiard map of the stadium (half-length a, radius 1) in Birkhoff coordinates."""
    P = 4 * a + 2 * np.pi
    x, y, tx, ty = frame(np.asarray(s, float) * P, a)
    p = np.clip(p, -1, 1)
    vx, vy = p * tx - np.sqrt(1 - p * p) * ty, p * ty + np.sqrt(1 - p * p) * tx
    lam = np.full_like(x, np.inf)
    for side in (-1.0, 1.0):  # straight sides y = -1, y = 1
        with np.errstate(all="ignore"):
            t = (side - y) / vy
        ok = (side * vy > 1e-12) & (t > 1e-9) & (np.abs(x + t * vx) <= a)
        lam = np.where(ok & (t < lam), t, lam)
    for cx in (a, -a):  # half circles centred at (+-a, 0)
        B, C = vx * (x - cx) + vy * y, (x - cx) ** 2 + y**2 - 1
        t = -B + np.sqrt(np.maximum(B * B - C, 0))
        ok = (t > 1e-9) & ((x + t * vx - cx) * np.sign(cx) >= -1e-12)
        lam = np.where(ok & (t < lam), t, lam)
    hx, hy = x + lam * vx, y + lam * vy
    u = np.where(hx > a, 2 * a + np.arctan2(hy, hx - a) + np.pi / 2,
                 np.where(hx < -a, 4 * a + np.pi / 2 + np.mod(np.arctan2(hy, hx + a), 2 * np.pi),
                          np.where(hy < 0, hx + a, 2 * a + np.pi + a - hx)))
    _, _, ntx, nty = frame(u, a)
    return np.mod(u / P, 1.0), vx * ntx + vy * nty


@app.cell
def _():
    # battery
    a = mi.param(1.0, (0.0, 2.0))
    seeds = mi.points([(0.13, 0.31), (0.4, -0.62)], mi.plane(0, 1, -1, 1))
    return a, seeds


@app.cell
def _(a, seeds):
    # battery
    B = mi.iterate(stadium, a=a, seeds=seeds, steps=250, on=mi.plane(0, 1, -1, 1))
    mi.compare(B, mi.overlay(mi.map(boundary, a=a, on=mi.interval(0, 1)), mi.project(B, boundary, join=True)))


if __name__ == "__main__":
    app.run()
