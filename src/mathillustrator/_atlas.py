"""``mi.atlas``: an invariant drawn over parameter space; clicking selects the parameter."""

from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Any, Callable

import numpy as np

from . import _colour as col
from ._domain import Plane
from ._fingerprint import CACHE, DISK, fingerprint
from ._layers import Layers, Lines, Raster
from ._objects import GRAPH_SIZE, PLANE_SIZE, Iterate, Map, MathObject
from ._params import Param


RANDOM_COLUMNS = 100


@dataclass(frozen=True)
class Axis:
    name: str  # parameter name
    lo: float
    hi: float
    integer: bool = False

    def values(self, x: np.ndarray) -> np.ndarray:
        """The parameter values at positions x of the axis: the nearest integers for an integer parameter."""
        return np.round(x).astype(np.int64) if self.integer else x


def _range_of(obj: MathObject, name: str):
    p = obj.params.get(name)
    if isinstance(p, Param):
        return p.range
    raise ValueError(f"give a range for {name!r}: over={{{name!r}: (lo, hi)}} (it is not a mi.param with a range)")


def _is_integer(obj: MathObject, name: str) -> bool:
    p = obj.params.get(name)
    return isinstance(p, Param) and p.kind == "integer"


def parse_over(obj: MathObject, over: Any) -> tuple[list[Axis], str | None]:
    """-> (axes, complex_name). One real axis, two real axes, or one complex parameter (two axes)."""
    if isinstance(over, str):
        over = [over]
    if isinstance(over, (list, tuple)):
        over = {name: _range_of(obj, name) for name in over}
    if not isinstance(over, dict) or not over:
        raise TypeError("over= takes a parameter name, a list of names, or {name: range}")
    for name in over:
        if name not in obj.params:
            raise KeyError(f"{name!r} is not a parameter of {obj!r}")
    items = list(over.items())
    if len(items) == 1:
        name, rng = items[0]
        if isinstance(rng, Plane):
            return [Axis(f"Re {name}", rng.x0, rng.x1), Axis(f"Im {name}", rng.y0, rng.y1)], name
        return [Axis(name, float(rng[0]), float(rng[1]), _is_integer(obj, name))], None
    if len(items) == 2:
        axes = []
        for name, rng in items:
            if isinstance(rng, Plane):
                raise TypeError("a complex parameter must be the only axis of an atlas")
            axes.append(Axis(name, float(rng[0]), float(rng[1]), _is_integer(obj, name)))
        return axes, None
    raise NotImplementedError("atlases over more than two real parameters: use mi.section (phase 3)")


class Atlas:
    """Invariant over parameter space (1D curve or density, 2D map)."""

    mode = "atlas"

    def describe(self):
        """A compact text description for agents (``.facts`` holds the same as data)."""
        from ._describe import describe

        return describe(self)

    def __init__(self, obj: MathObject, invariant: Callable, over: Any):
        if not isinstance(obj, MathObject):
            raise TypeError("mi.atlas takes an object made with mi.map / mi.iterate")
        self.obj = obj
        self.invariant = invariant
        self.over = over
        self.axes, self.complex_name = parse_over(obj, over)
        self.names = [self.complex_name] if self.complex_name else [a.name for a in self.axes]
        # keep the ranges, so that obj.at(...) (contact sheets, compare) can drop the controls
        if self.complex_name:
            a, b = self.axes
            self.over = {self.complex_name: Plane(a.lo, a.hi, b.lo, b.hi)}
        else:
            self.over = {a.name: (a.lo, a.hi) for a in self.axes}

    # -- composition protocol -------------------------------------------------------
    def at(self, **values) -> Atlas:
        new = copy.copy(self)  # same axes (ranges, integer flags) even when the controls are replaced
        new.obj = self.obj.at(**values)
        return new

    def controls(self) -> list[Param]:
        return self.obj.controls()

    def values(self) -> dict:
        return self.obj.values()

    def __fingerprint__(self):
        fixed = {k: v for k, v in self.obj.values().items() if k not in self.names}
        return ("atlas", self.obj.mode, self.obj.fn, fixed, self.obj.on, self.obj._options(),
                self.invariant, self.axes, self.complex_name)

    @property
    def dim(self) -> int:
        return len(self.axes)

    def home(self):
        if self.dim == 2:
            return (self.axes[0].lo, self.axes[0].hi, self.axes[1].lo, self.axes[1].hi)
        return None

    def default_size(self):
        if self.dim == 2:
            a, b = self.axes
            r = (b.hi - b.lo) / (a.hi - a.lo)
            w = PLANE_SIZE[0]
            return (w, int(np.clip(w * r, 160, 640)))
        return GRAPH_SIZE

    # -- evaluation -------------------------------------------------------------------
    def selected(self) -> Any:
        """Current value of the swept parameter(s), from the object."""
        v = self.obj.values()
        if self.complex_name:
            return complex(v[self.complex_name])
        return tuple(float(np.real(v[n])) for n in self.names)

    def object_at(self, point) -> MathObject:
        """The object at a point of the atlas, in world (axis) coordinates."""
        if self.complex_name:
            return self.obj.at(**{self.complex_name: complex(point[0], point[1])})
        vals = {}
        for a, x in zip(self.axes, point):
            vals[a.name] = int(round(x)) if a.integer else float(x)
        return self.obj.at(**vals)

    def _grid(self, extent, size, quality=1.0):
        w, h = max(8, int(size[0] * quality)), max(8, int(size[1] * quality))
        if self.dim == 2:
            return tuple(extent or self.home()), (w, h)
        lo, hi = (extent[0], extent[1]) if extent else (self.axes[0].lo, self.axes[0].hi)
        if getattr(self.obj, "random", False):  # each value averages many realisations
            w = min(w, max(16, int(RANDOM_COLUMNS * quality)))
        return (lo, hi), (max(16, w),)

    def _key(self, extent, n) -> str:
        return fingerprint(self, tuple(map(float, extent)), tuple(n))

    def has_cached(self, extent, size) -> bool:
        ext, n = self._grid(extent, size or self.default_size())
        key = self._key(ext, n)
        return key in CACHE or key in DISK

    def _swept(self, axis: Axis, x: np.ndarray) -> np.ndarray:
        """The values to sweep. Definitions that see them all at once get whole numbers as floats
        (2**(-n) fails on arrays of integers); the others are called with one integer at a time."""
        from ._region import Region

        v = axis.values(x)
        return v.astype(float) if axis.integer and isinstance(self.obj, (Map, Iterate, Region)) else v

    def evaluate(self, extent, n: tuple[int, ...]) -> np.ndarray:
        """Invariant on a grid of the visible parameter window. 1D: (n,) or (n, S); 2D: (h, w)."""

        def compute():
            if self.dim == 1:
                xs = self._swept(self.axes[0], np.linspace(extent[0], extent[1], n[0]))
                res = np.asarray(self.invariant(self.obj.sweep(**{self.names[0]: xs})))
                return res
            w, h = n
            X, Y = Plane(*extent).grid(w, h)
            if self.complex_name:
                res = self.invariant(self.obj.sweep(**{self.complex_name: (X + 1j * Y).ravel()}))
            else:
                res = self.invariant(self.obj.sweep(**{a.name: self._swept(a, v.ravel()) for a, v in zip(self.axes, (X, Y))}))
            res = np.asarray(res)
            if res.ndim != 1:
                raise ValueError("a 2D atlas needs a scalar invariant (one number per parameter value)")
            return res.reshape(h, w)

        key = self._key(extent, n)
        return CACHE.get(key, lambda: DISK.get(key, compute))

    def data(self, n=None) -> dict:
        if self.dim == 1:
            n = n or (400,)
            ext = (self.axes[0].lo, self.axes[0].hi)
            return {self.names[0]: self.axes[0].values(np.linspace(*ext, n[0])), "value": self.evaluate(ext, n)}
        n = n or (128, 128)
        return {"extent": self.home(), "value": self.evaluate(self.home(), n)}

    # -- rendering --------------------------------------------------------------------
    def render(self, extent=None, size=None, quality: float = 1.0) -> Layers:
        size = size or self.default_size()
        h = max(8, int(size[1] * quality))
        label = getattr(self.invariant, "name", getattr(self.invariant, "__name__", "invariant"))
        ext, n = self._grid(extent, size, quality)
        if self.dim == 2:
            extent = ext
            v = np.asarray(self.evaluate(extent, n), float)
            return Layers(extent, [Raster(col.scalar_field(v), extent)], xlabel=self.axes[0].name,
                          ylabel=self.axes[1].name, title=label)
        (lo, hi), (n,) = ext, n
        v = self.evaluate((lo, hi), (n,))
        xs = np.linspace(lo, hi, n)
        if v.ndim == 1:  # scalar invariant: a curve
            y = np.asarray(np.real(v), float)
            a, b = col.robust_range(y, 0, 100)
            pad = 0.08 * (b - a)
            ext = (lo, hi, a - pad, b + pad)
            return Layers(ext, [Lines(np.stack([xs, y], -1), color=col.hexa(col.ink("#2a4d8f")), width=1.6)], aspect="auto",
                          xlabel=self.axes[0].name, ylabel=label, zoom="x")
        if getattr(self.obj, "random", False):  # realisations of a random object: mean and spread
            vals = np.real(v).astype(float)
            with np.errstate(all="ignore"):
                mean, sd = np.nanmean(vals, axis=1), np.nanstd(vals, axis=1)
            a, b = col.robust_range(np.r_[mean - sd, mean + sd], 0, 100)
            pad = 0.08 * (b - a)
            ext = (lo, hi, a - pad, b + pad)
            band = np.concatenate([np.stack([xs, mean + sd], -1), np.stack([xs, mean - sd], -1)[::-1]])
            bars = np.full((3 * n, 2), np.nan)
            bars[0::3] = np.stack([xs, mean - sd], -1)
            bars[1::3] = np.stack([xs, mean + sd], -1)
            layers = [Lines(band, color=col.hexa(col.ink("#2a4d8f")), width=0, fill=np.array([[*col.ink("#2a4d8f"), 40]], np.uint8)),
                      Lines(bars, color=col.hexa(col.ink("#2a4d8f")), width=1.0, alpha=0.6),
                      Lines(np.stack([xs, mean], -1), color=col.hexa(col.ink("#2a4d8f")), width=1.6)]
            return Layers(ext, layers, aspect="auto", xlabel=self.axes[0].name, ylabel=label, zoom="x",
                          title=f"mean ± sd of {vals.shape[1]} realisations")
        # set-valued: density of the values over each parameter column
        vals = np.real(v).astype(float)
        a, b = col.robust_range(vals, 0.05, 99.95)
        pad = 0.04 * (b - a)
        a, b = a - pad, b + pad
        bins = max(16, int(h))
        rows = np.clip(((b - vals) / (b - a) * bins).astype(np.int64), -1, bins)
        ok = (rows >= 0) & (rows < bins) & np.isfinite(vals)
        cols_ = np.broadcast_to(np.arange(n)[:, None], vals.shape)
        counts = np.bincount((rows[ok] * n + cols_[ok]), minlength=bins * n).reshape(bins, n)
        ext = (lo, hi, a, b)
        return Layers(ext, [Raster(col.density(counts), ext)], aspect="auto", xlabel=self.axes[0].name,
                      ylabel=label, zoom="x")

    def _display_(self):
        from ._display import show_atlas

        return show_atlas(self)

    def __repr__(self) -> str:
        return f"<mi.atlas {self.invariant!r} over {self.names} of {self.obj!r}>"


def atlas(obj: MathObject, invariant: Callable, over: Any) -> Atlas:
    """Draw ``invariant(obj)`` over parameter space.

    ``over`` is a parameter name (its ``mi.param`` range is used), a list of two
    names, or ``{name: (lo, hi)}`` / ``{name: mi.plane(...)}`` for a complex one.
    Clicking the map sets the parameter -- and, if it is a ``mi.param``, every
    cell that uses it -- and shows the object there.
    """
    return Atlas(obj, invariant, over)
