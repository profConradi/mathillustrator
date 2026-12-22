"""Random mode: ``mi.sample``.

The definition is a sampler ``s(rng, **params)`` (``rng`` is a NumPy Generator).
What it returns decides what the object is:

- complex numbers, or pairs (x, y) -- points of the plane, drawn as a density. The
  sampler is called again and again (the same generator continues) until ``size``
  points are gathered, so a sampler may return a batch of any length;
- real numbers -- values on a line, drawn as a histogram;
- a 2D array of bool or int -- one realisation of a lattice (percolation, ...).

A *generator function* is a sequential process: each ``yield`` is the next state,
and the reserved parameter ``steps`` says how many states to advance. Advancing is
incremental -- a later frame of an animation continues from the earlier one.

Invariants see every realisation: with ``repeats`` independent draws an atlas
shows the mean and the spread (error bars).
"""

from __future__ import annotations

import copy
import inspect
import threading
from typing import Any, Callable

import numpy as np

from . import _colour as col
from . import _geometry as geo
from ._domain import Plane
from ._fingerprint import CACHE, fingerprint
from ._layers import Layers, Lines, Points, Raster
from ._objects import GRAPH_SIZE, PLANE_SIZE, MathObject, _name, _scaled, call_in_order
from ._params import Param

MAX_CALLS = 4000


class _Run:
    """Accumulated draws of one sampler (or the live generator of one process)."""

    def __init__(self):
        self.lock = threading.Lock()
        self.chunks: list[np.ndarray] = []
        self.count = 0
        self.rng = None
        self.gen = None
        self.step = 0
        self.state = None
        self.snapshots: dict[int, Any] = {}
        self.order = None  # arrival order of points, for processes
        self.exhaustive = False
        self.calls = 0


class Sample(MathObject):
    """Random mode: samples, lattices or a sequential process drawn by a sampler."""

    mode = "sample"
    random = True

    def __init__(self, fn: Callable, /, on=None, size: int = 1_000_000, seed: int = 0, repeats: int = 8,
                 exhaustive: bool = False, **params):
        self.process = inspect.isgeneratorfunction(fn)
        if self.process:
            params.setdefault("steps", 1000)
        super().__init__(fn, params, on, extra=("steps",) if self.process else ())
        if len(self.state_names) != 1:
            raise TypeError(f"{_name(fn)}: a sampler takes the random generator first, s(rng, **params); "
                            f"found {self.state_names}")
        self.size, self.seed, self.repeats = int(size), int(seed), int(repeats)
        self.exhaustive = bool(exhaustive)  # one call returns every sample: call it once

    def _options(self):
        return {"size": self.size, "seed": self.seed, "repeats": self.repeats, "exhaustive": self.exhaustive}

    def handles(self) -> list[dict]:
        return []  # the picture shows the samples' space, not the parameters' (e.g. a set of matrix entries)

    # -- drawing samples ------------------------------------------------------------
    def _kw(self, values: dict) -> dict:
        return {k: v for k, v in values.items() if self._accepts is None or k in self._accepts}

    def draw(self, rng, values: dict | None = None):
        """One call of the sampler: one batch, or one realisation."""
        vals = self.values() if values is None else values
        with np.errstate(all="ignore"):
            return call_in_order(self.fn, self.state_names, (rng,), self._kw(vals), self._order)

    def kind(self) -> str:
        """'points', 'values' or 'lattice', from one draw."""
        if self.process:
            st = self.state()
            return "lattice" if _is_lattice(st) else "points"
        key = fingerprint("sample-kind", self.fn, self.probe_values())

        def probe():
            out = self.draw(np.random.default_rng(self.seed), self.probe_values())
            if _is_lattice(out):
                return "lattice"
            pts = _as_points(out)
            return "points" if pts is not None else "values"

        return CACHE.get(key, probe)

    def _run(self) -> _Run:
        return CACHE.get(fingerprint("sample-run", self.fn, {k: v for k, v in self.values().items() if k != "steps"},
                                     self.seed, self.exhaustive), _Run)

    def points(self, n: int | None = None) -> np.ndarray:
        """At least ``n`` (default ``size``) sampled points as complex numbers (or reals for values)."""
        n = self.size if n is None else int(n)
        run = self._run()
        with run.lock:
            if run.rng is None:
                run.rng = np.random.default_rng(self.seed)
            calls = 0
            while run.count < n and calls < MAX_CALLS and not run.exhaustive:
                out = self.draw(run.rng)
                pts = _as_points(out)
                if pts is None:
                    pts = np.asarray(out, float).ravel()
                pts = pts[np.isfinite(pts)]
                pts = pts.astype(np.complex64 if np.iscomplexobj(pts) else np.float32)
                run.calls += 1
                run.chunks.append(pts)
                run.exhaustive = self.exhaustive  # declared exhaustive: one call is everything
                run.count += len(pts)
                calls += 1
                if len(pts) == 0 and calls > 10:
                    break
            allp = np.concatenate(run.chunks) if len(run.chunks) > 1 else (run.chunks[0] if run.chunks else
                                                                           np.zeros(0, np.complex64))
            run.chunks = [allp]
        return allp[:n]

    def realisation(self, values: dict | None = None, r: int = 0):
        """One independent draw (repeat ``r``): a lattice, or one batch of points."""
        return self.draw(np.random.default_rng([self.seed, r]), values)

    def realisations(self):
        """Yield (m, r, draw) for every swept parameter value m and repeat r."""
        vals = self.values()
        M = len(vals[next(iter(self._swept))]) if self._swept else 1
        for m in range(M):
            v = {k: (vals[k][m] if k in self._swept else vals[k]) for k in vals}
            for r in range(self.repeats):
                yield m, r, self.realisation(v, r)

    # -- processes --------------------------------------------------------------------
    def state(self, steps: int | None = None):
        """State of the process after ``steps`` yields (incremental, snapshots kept)."""
        steps = int(self.values()["steps"] if steps is None else steps)
        run = self._run()
        with run.lock:
            if steps in run.snapshots:
                return run.snapshots[steps]
            if run.gen is None or steps < run.step:
                run.gen = self.draw(np.random.default_rng(self.seed))
                run.step, run.state = 0, None
            while run.step < steps:
                try:
                    run.state = next(run.gen)
                except StopIteration:
                    break
                except Exception:
                    run.gen = None  # a failed generator looks finished: start again, so that the error shows again
                    raise
                run.step += 1
            snap = np.array(run.state, copy=True) if run.state is not None else np.zeros(0, complex)
            if len(run.snapshots) > 400:
                run.snapshots.pop(next(iter(run.snapshots)))
            run.snapshots[steps] = snap
            return snap

    # -- MathObject protocol --------------------------------------------------------
    def data(self, size=None) -> dict:
        if self.process:
            return {"state": self.state()}
        k = self.kind()
        if k == "lattice":
            return {"lattice": self.realisation()}
        return {"points" if k == "points" else "values": self.points()}

    def home(self):
        if isinstance(self.on, Plane):
            return self.on.extent
        k = self.kind()
        if k == "lattice":
            arr = self.state() if self.process else self.realisation()
            h, w = np.shape(arr)
            return (0.0, float(w), 0.0, float(h))
        if k == "points":
            z = self.state() if self.process else self.points(min(self.size, 200_000))
            z = _as_points(z)
            return geo.bbox(np.stack([z.real, z.imag], -1).astype(float), equal=True)
        return None

    def default_size(self):
        return PLANE_SIZE if self.kind() != "values" or isinstance(self.on, Plane) else GRAPH_SIZE

    def render(self, extent=None, size=None, quality=1.0) -> Layers:
        size = size or self.default_size()
        k = self.kind()
        if k == "lattice":
            arr = np.asarray(self.state() if self.process else self.realisation())
            h, w = arr.shape
            ext = (0.0, float(w), 0.0, float(h))
            return Layers(tuple(extent or ext), [Raster(_lattice_rgba(arr), ext, smooth=False)], ydown=False)
        if k == "values":
            return self._render_values(extent, size, quality)
        if self.process:
            z = _as_points(self.state())
            extent = tuple(extent or self.home())
            xy = np.stack([z.real, z.imag], -1).astype(float)
            t = np.linspace(0, 1, len(xy)) if len(xy) else np.zeros(0)
            rgba = col.apply(col.current().values, t)
            return Layers(extent, [Points(xy, colors=rgba, size=max(1.5, 440 / max(1e-9, extent[1] - extent[0])))],
                          title=f"{len(xy)} points · step {int(self.values()['steps'])}")
        extent = tuple(extent or self.home())
        w, h = _scaled(size, quality)
        z = self.points(int(self.size * min(1.0, quality * quality)) if quality < 1 else self.size)
        if len(z) <= 20_000:
            return Layers(extent, [Points(np.stack([z.real, z.imag], -1), color=col.hexa(col.ink("#1d3a6e")), size=1.6)],
                          title=f"{len(z):,} points")
        x0, x1, y0, y1 = extent
        i = ((z.real - x0) / (x1 - x0) * w).astype(np.int64)
        j = ((y1 - z.imag) / (y1 - y0) * h).astype(np.int64)
        ok = (i >= 0) & (i < w) & (j >= 0) & (j < h)
        counts = np.bincount(j[ok] * w + i[ok], minlength=w * h).reshape(h, w)
        return Layers(extent, [Raster(col.density(counts), extent)], title=f"{len(z):,} points")

    def _render_values(self, extent, size, quality) -> Layers:
        v = np.real(self.points()).astype(float)
        a, b = (extent[0], extent[1]) if extent else col.robust_range(v, 0.1, 99.9)
        bins = max(16, int(size[0] * quality / 3))
        c, e = np.histogram(v, bins=bins, range=(a, b), density=True)
        x = np.repeat(e, 2)[1:-1]
        y = np.repeat(c, 2)
        top = float(c.max()) if c.size else 1.0
        fill = np.array([[*col.ink((78, 121, 167)), 150]], np.uint8)
        poly = np.concatenate([[[x[0], 0]], np.stack([x, y], -1), [[x[-1], 0]]])
        return Layers((a, b, 0.0, top * 1.08), [Lines(poly, color=col.hexa(col.ink("#2a4d8f")), width=1.2, fill=fill)], aspect="auto",
                      zoom="x", xlabel="value", ylabel="density")

    def __repr__(self) -> str:
        vals = ", ".join(f"{k}={v!r}" for k, v in self.values().items() if k not in self._swept)
        what = "process" if self.process else "sampler"
        return f"<mi.sample {what} {_name(self.fn)} {vals}>"


def _is_lattice(out) -> bool:
    a = np.asarray(out)
    return a.ndim == 2 and (a.dtype == bool or np.issubdtype(a.dtype, np.integer)) and min(a.shape) > 2


def _as_points(out) -> np.ndarray | None:
    """Complex points from complex numbers, (x, y) pairs or (N, 2) arrays; None for plain reals."""
    if isinstance(out, tuple) and len(out) == 2:
        x, y = (np.asarray(c, float).ravel() for c in out)
        return x + 1j * y
    a = np.asarray(out)
    if np.iscomplexobj(a) or (a.ndim == 1 and a.size == 0):
        return a.ravel().astype(complex)
    if a.ndim == 2 and a.shape[-1] == 2:
        return a[:, 0].astype(float) + 1j * a[:, 1].astype(float)
    return None


def _lattice_rgba(arr: np.ndarray) -> np.ndarray:
    a = np.asarray(arr)
    out = np.full(a.shape + (4,), 255, np.uint8)
    if a.dtype != bool and a.size and a.min() >= 0 and a.max() <= 1:  # 0/1 cells: a set
        a = a.astype(bool)
    if a.dtype == bool:
        out[a, :3] = col.ink((35, 55, 105))
        return out  # row 0 of the array at the top, like a matrix
    u, inv = np.unique(a, return_inverse=True)
    rgb = col.categorical(inv.reshape(a.shape))
    out[..., :3] = rgb
    out[a == 0, :3] = 255
    return out


def make_sample(s: Callable, /, on=None, size: int = 1_000_000, seed: int = 0, repeats: int = 8,
                exhaustive: bool = False, **params) -> Sample:
    """Random mode: ``mi.sample(lambda rng, n: roots(rng.choice([-1, 1], (5000, n + 1))), n=n)``.

    The sampler gets a NumPy random generator and the parameters by name. Points
    (complex numbers or (x, y)) are gathered up to ``size`` and drawn as a density; a
    2D array of bool / int is one realisation of a lattice. A generator function
    (with ``yield``) is a sequential process advanced ``steps`` times. ``exhaustive=True``
    says that one call returns every sample (an enumeration): the sampler is called once.
    """
    return Sample(s, on=on, size=size, seed=seed, repeats=repeats, exhaustive=exhaustive, **params)


# =====================================================================================
# invariants for random objects (and for regions)
# =====================================================================================


def component_stats(mask: np.ndarray, connectivity: int = 8) -> tuple[np.ndarray, np.ndarray]:
    """Per image of a batch (B, H, W): number of components and size of the largest one.

    Union-find on the set pixels only (vectorised hooking + pointer jumping), so thin
    sets such as curves cost little."""
    B, H, W = mask.shape
    m = np.ascontiguousarray(mask, bool)
    idx = np.flatnonzero(m)
    if idx.size == 0:
        return np.zeros(B, np.int64), np.zeros(B, np.int64)
    pos = np.full(m.size, -1, np.int64)
    pos[idx] = np.arange(idx.size)
    yy = (idx // W) % H
    xx = idx % W
    offsets = ((0, 1), (1, 0)) if connectivity == 4 else ((0, 1), (1, 0), (1, 1), (1, -1))
    us, vs = [], []
    flat = m.ravel()
    for dy, dx in offsets:
        ok = (yy + dy < H) & (xx + dx >= 0) & (xx + dx < W)
        src = idx[ok]
        dst = src + dy * W + dx
        hit = flat[dst]
        us.append(pos[src[hit]])
        vs.append(pos[dst[hit]])
    u, v = np.concatenate(us), np.concatenate(vs)
    lab = np.arange(idx.size)
    while True:
        lu, lv = lab[u], lab[v]
        ne = lu != lv
        if not ne.any():
            break
        u, v, lu, lv = u[ne], v[ne], lu[ne], lv[ne]
        lab[np.maximum(lu, lv)] = np.minimum(lu, lv)
        while True:
            nl = lab[lab]
            if np.array_equal(nl, lab):
                break
            lab = nl
    sizes = np.bincount(lab, minlength=idx.size)
    roots = np.flatnonzero(sizes > 0)
    img = idx[roots] // (H * W)
    count = np.bincount(img, minlength=B)
    largest = np.zeros(B, np.int64)
    np.maximum.at(largest, img, sizes[roots])
    return count, largest


def _largest(obj, connectivity=4, resolution=96):
    """Size of the largest connected component, as a fraction of the lattice (or of the domain).

    Random objects: one value per realisation, shape (M, repeats). Regions: shape (M,).
    """
    from ._region import Region, region_masks

    if isinstance(obj, Sample):
        M = len(obj.values()[next(iter(obj._swept))]) if obj._swept else 1
        out = np.full((M, obj.repeats), np.nan)
        batch, where = [], []

        def flush():
            if batch:
                arr = np.stack(batch)
                _, big = component_stats(arr, connectivity)
                for (m, r), b in zip(where, big):
                    out[m, r] = b / arr[0].size
                batch.clear()
                where.clear()

        for m, r, d in obj.realisations():
            a = np.asarray(d)
            if a.ndim != 2:
                raise TypeError("mi.largest of a random object needs a lattice (a 2D array of bool) per draw")
            if batch and batch[0].shape != a.shape:  # the size of the lattice is a parameter
                flush()
            batch.append(a.astype(bool))
            where.append((m, r))
            if len(batch) * a.size > 2_000_000:
                flush()
        flush()
        return out if obj.repeats > 1 else out[:, 0]
    if isinstance(obj, Region):
        parts = []
        for _, m in region_masks(obj, resolution):
            _, big = component_stats(m.astype(bool), connectivity)
            parts.append(big / m[0].size)
        return np.concatenate(parts)
    raise TypeError(f"mi.largest applies to lattices (mi.sample) and regions, not {getattr(obj, 'mode', obj)}")


def _invariants():
    from ._invariants import Invariant

    return Invariant("largest", _largest)


largest = _invariants()
