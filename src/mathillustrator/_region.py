"""Implicit mode (``mi.region``) and the ``mi.section`` operator.

A region is given by a function of the coordinates; its *output type* decides
what it describes:

- ``bool``    -- a set ``{p(x, y)}``: filled region with its boundary;
- ``int``     -- a partition into labelled cells (e.g. nearest site): cells and walls;
- ``float``   -- the level set ``g = 0``: the curve, with ``{g < 0}`` lightly shaded.

Objects in R^n with n >= 3 are shown through ``mi.section``, which fixes some
coordinates. A fixed coordinate becomes an ordinary parameter, so it gets a
control, and atlases, contact sheets and animations can sweep it.
"""

from __future__ import annotations

import copy
from typing import Any, Callable

import numpy as np

from . import _colour as col
from ._domain import Integers, Plane, plane
from ._fingerprint import CACHE, fingerprint
from ._layers import Layers, Raster
from ._objects import Map, MathObject, _name, _scaled
from ._params import Param

INSIDE = np.array((205, 220, 242), np.uint8)
WALL = np.array((35, 55, 105), np.uint8)
NEG_TINT = np.array((236, 241, 250), np.uint8)


class Region(MathObject):
    """``p(x, y, **params)`` -> bool (a set), int (a partition) or real (the curve g = 0)."""

    mode = "region"

    def __init__(self, fn: Callable, /, on=None, **params):
        super().__init__(fn, params, on if on is not None else plane(-2, 2))
        if not self.state_names:
            raise TypeError(f"{_name(fn)}: no coordinate left after the parameters")

    # -- coordinates -----------------------------------------------------------------
    @property
    def dim(self) -> int:
        return len(self.state_names)

    @property
    def input(self) -> str:
        if isinstance(self.on, Integers):
            return "integer"
        return "complex" if self.dim == 1 else "xy"

    def elements(self) -> np.ndarray:
        """The integers of the domain that belong to the set (a set of integers only)."""
        if self.input != "integer":
            raise TypeError("elements() lists the members of a set of integers (on=mi.integers(...))")
        n = self.on.grid()
        return CACHE.get(fingerprint("region-elements", self), lambda: n[np.broadcast_to(
            self.evaluate((n,)), n.shape).astype(bool)])

    def _need_planar(self):
        if self.input == "integer":
            if self.dim != 1:
                raise ValueError("a set of integers has one variable")
            return
        if self.dim > 2:
            names = ", ".join(self.state_names)
            raise ValueError(f"{_name(self.fn)} has {self.dim} coordinates ({names}); show a planar slice with "
                             f"mi.section(obj, {self.state_names[-1]}=...)")
        if not isinstance(self.on, Plane):
            raise TypeError("a region lives on a plane: on=mi.plane(...)")

    def _grid_state(self, extent, w, h) -> tuple:
        X, Y = Plane(*extent).grid(w, h)
        return (X + 1j * Y,) if self.input == "complex" else (X, Y)

    def evaluate(self, state: tuple, values: dict | None = None) -> np.ndarray:
        with np.errstate(all="ignore"):
            return np.asarray(self._call(state, self.values() if values is None else values)[0])

    def kind(self) -> str:
        """'set', 'partition' or 'level', from the output type at three points."""
        pv = self.probe_values()
        key = fingerprint("region-kind", self.fn, pv, self.dim)

        def probe():
            pts = (np.array([0.31, -0.72, 1.13]), np.array([0.23, 0.54, -0.41]), np.array([0.17, -0.36, 0.62]))
            st = (pts[0] + 1j * pts[1],) if self.input == "complex" else pts[: self.dim]
            if self.input == "integer":
                st = (np.array([2, 7, 12]),)
            out = self.evaluate(st, pv)
            if out.dtype == bool:
                return "set"
            if np.issubdtype(out.dtype, np.integer):
                return "partition"
            if np.iscomplexobj(out):
                raise TypeError(f"{_name(self.fn)} returns complex numbers; a region needs bool, int or real values")
            return "level"

        return CACHE.get(key, probe)

    def field(self, extent, size) -> np.ndarray:
        """The defining function on a pixel grid (row 0 at the top)."""
        self._need_planar()
        w, h = size
        return CACHE.get(fingerprint("region-field", self, tuple(extent), w, h),
                         lambda: np.broadcast_to(self.evaluate(self._grid_state(extent, w, h)), (h, w)))

    def data(self, size=(256, 256)) -> dict:
        self._need_planar()
        if self.input == "integer":
            return {"elements": self.elements()}
        return {"extent": self.on.extent, "value": self.field(self.on.extent, size), "kind": self.kind()}

    def home(self):
        return None if self.input == "integer" else super().home()

    def default_size(self):
        return (520, 90) if self.input == "integer" else super().default_size()

    def _render_integers(self, extent) -> Layers:
        lo, hi = self.on.lo, self.on.hi
        a, b = (extent[0], extent[1]) if extent else (lo - 0.5, hi + 0.5)
        n = self.on.grid()
        member = np.zeros(len(n), bool)
        member[np.searchsorted(n, self.elements())] = True
        i0, i1 = int(np.clip(np.floor(a + 0.5) - lo, 0, len(n))), int(np.clip(np.ceil(b - 0.5) - lo + 1, 0, len(n)))
        strip = member[i0:i1]
        rgba = np.full((1, max(len(strip), 1), 4), 255, np.uint8)
        rgba[0, strip, :3] = WALL
        ext = (lo + i0 - 0.5, lo + i1 - 0.5, 0.0, 1.0)
        title = f"{int(member.sum())} of {len(n)}"
        return Layers((a, b, 0.0, 1.0), [Raster(rgba, ext, smooth=False, paper=True)], aspect="auto", zoom="x",
                      xlabel=self.state_names[0], ylabel="", title=title)

    # -- rendering -----------------------------------------------------------------------
    def render(self, extent=None, size=None, quality=1.0) -> Layers:
        self._need_planar()
        if self.input == "integer":
            return self._render_integers(extent)
        size = size or self.default_size()
        extent = tuple(extent or self.on.extent)
        w, h = _scaled(size, quality)
        kind = self.kind()
        v = self.field(extent, (w, h))
        rgba = CACHE.get(fingerprint("region-rgba", col.current(), self, extent, w, h), lambda: paint(v, kind))
        labels = ("Re z", "Im z") if self.input == "complex" else tuple(self.state_names)
        return Layers(extent, [Raster(rgba, extent, paper=True)], xlabel=labels[0], ylabel=labels[1])


def paint(v: np.ndarray, kind: str) -> np.ndarray:
    h, w = v.shape
    out = np.empty((h, w, 4), np.uint8)
    out[..., 3] = 255
    if kind == "set":
        m = v.astype(bool)
        out[..., :3] = 255
        out[m, :3] = col.tint(INSIDE, 0.22)
        out[_edges(m), :3] = col.ink(WALL)
        return out
    if kind == "partition":
        lab = v.astype(np.int64)
        u, inv = np.unique(lab, return_inverse=True)
        rgb = col.categorical(inv.reshape(lab.shape)).astype(float)
        out[..., :3] = (0.45 * rgb + 0.55 * 255).astype(np.uint8)  # light tints, walls stand out
        out[_edges(lab), :3] = col.ink(WALL)
        return out
    g = np.asarray(v, float)
    out[..., :3] = 255
    out[g < 0, :3] = col.tint(NEG_TINT, 0.08)
    # anti-aliased curve: distance to g = 0 estimated as |g| / |grad g| (in pixels)
    gy, gx = np.gradient(g)
    with np.errstate(all="ignore"):
        d = np.abs(g) / np.hypot(gx, gy)
    a = np.clip(1.6 - np.nan_to_num(d, nan=9.0, posinf=9.0), 0, 1)[..., None]
    out[..., :3] = (out[..., :3] * (1 - a) + np.array(col.ink(WALL)) * a).astype(np.uint8)
    return out


def _edges(lab: np.ndarray) -> np.ndarray:
    e = np.zeros(lab.shape, bool)
    d = lab[:, 1:] != lab[:, :-1]
    e[:, 1:] |= d
    d = lab[1:, :] != lab[:-1, :]
    e[1:, :] |= d
    return e


def make_region(p: Callable, /, on=None, **params) -> Region:
    """Implicit mode.

    ``mi.region(lambda x, y: x**2 + y**2 < 1)`` a set; ``lambda x, y, a, b: y**2 - x**3 - a*x - b``
    the curve where it vanishes; a function returning integers (``np.argmin(...)``) a partition.
    """
    return Region(p, on=on, **params)


# =====================================================================================
# section
# =====================================================================================


def section(obj: MathObject, **fixed) -> MathObject:
    """Fix some coordinates of an object; they become parameters.

    ``mi.section(R, c=0.2)`` is the slice of a region of (a, b, c) at c = 0.2;
    pass a ``mi.param`` to get a control: ``mi.section(R, c=mi.param(0.0, (-1, 1)))``.
    For a flow, ``mi.section(H, x=0)`` is the Poincaré section: where the orbits of the
    seeds cross x = 0 upwards, in the remaining coordinates.
    """
    from ._objects import Iterate

    if isinstance(obj, Iterate) and obj.flow:
        from ._section import PoincareSection

        if len(fixed) != 1:
            raise TypeError("a Poincaré section fixes one coordinate: mi.section(flow, x=0)")
        (name, level), = fixed.items()
        return PoincareSection(obj, name, level)
    if not isinstance(obj, (Region, Map)):
        raise NotImplementedError(f"mi.section of a {obj.mode} object (sections apply to maps, regions and flows)")
    unknown = [k for k in fixed if k not in obj.state_names]
    if unknown:
        raise KeyError(f"{', '.join(unknown)} is not a coordinate of {obj!r}; coordinates are {obj.state_names}")
    if len(fixed) >= len(obj.state_names):
        raise ValueError("a section must leave at least one coordinate free")
    new = copy.copy(obj)
    new.params = {**obj.params, **fixed}
    new.state_names = [n for n in obj.state_names if n not in fixed]
    for k, v in fixed.items():
        if isinstance(v, Param) and not v.widget.label:
            v.widget.label = k
    return new


# =====================================================================================
# invariants of regions
# =====================================================================================


def region_masks(obj: Region, resolution: int, kind: str | None = None, chunk_pixels: int = 2_000_000):
    """Yield (slice of swept values, masks (B, G, G)) for every swept parameter value.

    The mask is the set itself, the zero set of a level function (pixels where the sign
    changes) or, for partitions, the label image.
    """
    obj._need_planar()
    kind = kind or obj.kind()
    G = int(resolution)
    vals = obj.values()
    M = 1
    for k in obj._swept:
        M = len(vals[k])
    st = obj._grid_state(obj.on.extent, G, G)
    st = tuple(s.ravel() for s in st)
    B = max(1, chunk_pixels // (G * G))
    for m0 in range(0, M, B):
        m1 = min(M, m0 + B)
        n = m1 - m0
        state = tuple(np.tile(s, n) for s in st)
        v = dict(vals)
        for k in obj._swept:
            v[k] = np.repeat(vals[k][m0:m1], G * G)
        out = np.broadcast_to(obj.evaluate(state, v), (n * G * G,)).reshape(n, G, G)
        if kind == "set":
            yield slice(m0, m1), out.astype(bool)
        elif kind == "partition":
            yield slice(m0, m1), out.astype(np.int64)
        else:
            s = np.signbit(np.asarray(out, float))
            z = np.zeros(s.shape, bool)
            z[:, :, :-1] |= s[:, :, 1:] != s[:, :, :-1]
            z[:, :-1, :] |= s[:, 1:, :] != s[:, :-1, :]
            yield slice(m0, m1), z


def count_components(mask: np.ndarray) -> np.ndarray:
    """Number of 8-connected components of each image of a batch (B, H, W) of booleans.

    Union-find on the set pixels only (vectorised hooking + pointer jumping), so thin
    sets such as curves cost little.
    """
    B, H, W = mask.shape
    m = np.ascontiguousarray(mask)
    idx = np.flatnonzero(m)
    if idx.size == 0:
        return np.zeros(B, np.int64)
    pos = np.full(m.size, -1, np.int64)
    pos[idx] = np.arange(idx.size)
    yy = (idx // W) % H
    xx = idx % W
    us, vs = [], []
    for dy, dx in ((0, 1), (1, 0), (1, 1), (1, -1)):
        ok = (yy + dy < H) & (xx + dx >= 0) & (xx + dx < W)
        src = idx[ok]
        dst = src + dy * W + dx
        hit = m.ravel()[dst]
        us.append(pos[src[hit]])
        vs.append(pos[dst[hit]])
    u, v = np.concatenate(us), np.concatenate(vs)
    lab = np.arange(idx.size)
    while True:
        lu, lv = lab[u], lab[v]
        ne = lu != lv
        if not ne.any():
            break
        u, v = u[ne], v[ne]  # edges inside one component never matter again
        lu, lv = lu[ne], lv[ne]
        lab[np.maximum(lu, lv)] = np.minimum(lu, lv)  # hook roots; lost races are retried
        while True:
            nl = lab[lab]
            if np.array_equal(nl, lab):
                break
            lab = nl
    roots = np.flatnonzero(lab == np.arange(idx.size))
    return np.bincount(idx[roots] // (H * W), minlength=B)


def _components(obj, resolution=48):
    """Number of connected components inside the domain: of the set, of the curve g = 0,
    or of the cells of a partition."""
    _need_region(obj, "components")
    kind = obj.kind()
    parts = []
    for _, m in region_masks(obj, resolution, kind):
        if kind == "partition":
            parts.append(sum(count_components(m == u) for u in np.unique(m)))
        else:
            parts.append(count_components(m))
    return np.concatenate(parts).astype(float)


def _area(obj, resolution=96):
    """Area of the set (or of {g < 0} for a level function) inside the domain."""
    _need_region(obj, "area")
    kind = obj.kind()
    if kind == "partition":
        raise TypeError("mi.area of a partition: use a predicate (bool) instead")
    x0, x1, y0, y1 = obj.on.extent
    total = (x1 - x0) * (y1 - y0)
    parts = []
    G = int(resolution)
    vals = obj.values()
    M = len(vals[next(iter(obj._swept))]) if obj._swept else 1
    st = tuple(s.ravel() for s in obj._grid_state(obj.on.extent, G, G))
    B = max(1, 2_000_000 // (G * G))
    for m0 in range(0, M, B):
        m1 = min(M, m0 + B)
        n = m1 - m0
        v = dict(vals)
        for k in obj._swept:
            v[k] = np.repeat(vals[k][m0:m1], G * G)
        out = np.broadcast_to(obj.evaluate(tuple(np.tile(s, n) for s in st), v), (n * G * G,)).reshape(n, G * G)
        inside = out.astype(bool) if kind == "set" else np.asarray(out, float) < 0
        parts.append(inside.mean(axis=1) * total)
    return np.concatenate(parts)


def _need_region(obj, name):
    if not isinstance(obj, Region):
        raise TypeError(f"mi.{name} applies to regions (mi.region), not {getattr(obj, 'mode', obj)}")


def _invariants():
    from ._invariants import Invariant

    return Invariant("components", _components), Invariant("area", _area)


components, area = _invariants()

__all__ = ["Region", "area", "components", "count_components", "make_region", "section"]
