"""Vector geometry: streamlines, trajectories, bounding boxes. Pure NumPy."""

from __future__ import annotations

import numpy as np

from . import _colour as col
from ._layers import Lines, Points


def bbox(xy: np.ndarray, equal: bool = False, pad: float = 0.08) -> tuple[float, float, float, float]:
    f = xy[np.all(np.isfinite(xy), axis=1)]
    if f.size == 0:
        return (-1.0, 1.0, -1.0, 1.0)
    x0, y0 = np.percentile(f, 0.2, axis=0)
    x1, y1 = np.percentile(f, 99.8, axis=0)
    if equal:
        cx, cy, r = (x0 + x1) / 2, (y0 + y1) / 2, max(x1 - x0, y1 - y0, 1e-9) / 2
        x0, x1, y0, y1 = cx - r, cx + r, cy - r, cy + r
    dx, dy = max(x1 - x0, 1e-9), max(y1 - y0, 1e-9)
    return (x0 - pad * dx, x1 + pad * dx, y0 - pad * dy, y1 + pad * dy)


def streamlines(field, extent, density: int = 22, steps: int = 100, alpha: int = 220, seed: int = 0,
                separation: float = 1.0):
    """Evenly spaced streamlines of a planar field, integrated both ways with unit-speed midpoint steps.

    Seeds lie on a jittered grid of ``density`` columns. The lines are traced together, then taken one by one in a
    random (but fixed) order: a line stops where it enters a cell of side ``separation`` grid steps already crossed
    by another line, and a line that stays too short is left out (Jobard and Lefer's idea, on a grid).
    Returns (lines, arrow_heads); colours encode the field speed at the seed.
    """
    x0, x1, y0, y1 = extent
    nx = density
    ny = max(4, int(round(density * (y1 - y0) / (x1 - x0))))
    dx, dy = (x1 - x0) / nx, (y1 - y0) / ny
    rng = np.random.default_rng(seed)
    gx, gy = np.meshgrid(x0 + (np.arange(nx) + 0.5) * dx, y0 + (np.arange(ny) + 0.5) * dy)
    sx = (gx + rng.uniform(-0.3, 0.3, gx.shape) * dx).ravel()
    sy = (gy + rng.uniform(-0.3, 0.3, gy.shape) * dy).ravel()
    h = 0.32 * min(dx, dy)

    def unit(px, py):
        with np.errstate(all="ignore"):
            u, v = field(px, py)
            u = np.broadcast_to(np.asarray(u, float), px.shape)
            v = np.broadcast_to(np.asarray(v, float), px.shape)
            s = np.hypot(u, v)
            ok = np.isfinite(s) & (s > 1e-12)
            return np.where(ok, u / np.where(ok, s, 1), 0), np.where(ok, v / np.where(ok, s, 1), 0), s, ok

    _, _, speed, _ = unit(sx, sy)

    def trace(sign):
        px, py = sx.copy(), sy.copy()
        alive = np.ones(px.shape, bool)
        out = np.full((steps, px.size, 2), np.nan)
        for i in range(steps):
            u, v, _, ok = unit(px, py)
            mx, my = px + 0.5 * sign * h * u, py + 0.5 * sign * h * v
            u2, v2, _, ok2 = unit(mx, my)
            px, py = px + sign * h * u2, py + sign * h * v2
            alive &= ok & ok2 & (px >= x0) & (px <= x1) & (py >= y0) & (py <= y1)
            out[i, alive, 0], out[i, alive, 1] = px[alive], py[alive]
        return out

    fwd, bwd = trace(1.0), trace(-1.0)

    cell = separation * min(dx, dy)
    gw, gh = max(1, int(np.ceil((x1 - x0) / cell))), max(1, int(np.ceil((y1 - y0) / cell)))
    owner = np.full((gh, gw), -1)

    def cells(pts):
        cx = np.clip(((pts[:, 0] - x0) / cell).astype(int), 0, gw - 1)
        cy = np.clip(((pts[:, 1] - y0) / cell).astype(int), 0, gh - 1)
        return cy, cx

    def until_taken(pts, i):
        """The points before the first one in a cell that another line has crossed."""
        pts = pts[np.isfinite(pts[:, 0])]
        o = owner[cells(pts)]
        taken = (o != -1) & (o != i)
        return pts[: int(np.argmax(taken))] if taken.any() else pts

    polys, arrows, kept = [], [], []
    for i in rng.permutation(sx.size):
        start = np.array([[sx[i], sy[i]]])
        if owner[cells(start)][0] != -1:
            continue
        f, b = until_taken(fwd[:, i], i), until_taken(bwd[:, i], i)
        pts = np.concatenate([b[::-1], start, f])
        if len(pts) < 6:  # a stub: leave the space to a longer line
            continue
        owner[cells(pts)] = i
        polys.append(pts)
        kept.append(i)
        arrow = np.zeros((0, 2))
        if len(f) >= 3 and speed[i] > 0:  # arrow head at the seed, pointing forward
            tip = f[2]
            d = tip - start[0]
            n = np.linalg.norm(d)
            if n > 0:
                d /= n
                perp = np.array([-d[1], d[0]])
                a = 0.9 * h
                arrow = np.array([tip - a * d + 0.6 * a * perp, tip, tip - a * d - 0.6 * a * perp])
        arrows.append(arrow)
    colours = col.speed_colours(speed[np.array(kept, int)], alpha)
    return (Lines.join(polys, colors=colours, width=1.0),
            Lines.join(arrows, colors=colours, width=1.0))


def trajectories(orb: np.ndarray) -> list:
    """Flow orbits (steps, dim, K) -> polylines in the first two coordinates plus seed markers."""
    xy = np.stack([orb[:, 0, :], orb[:, 1, :]], -1).astype(float)  # (steps, K, 2)
    K = xy.shape[1]
    rgba = np.concatenate([np.array([col.ink((190, 40, 40), 1)] * K, np.uint8), np.full((K, 1), 255, np.uint8)], 1)
    lines = Lines.join([xy[:, k] for k in range(K)], colors=rgba, width=1.8)
    seeds = Points(xy[0], color="#111111", size=4.0)
    return [lines, seeds]
