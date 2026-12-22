"""Operators that combine or re-present objects: ``contact_sheet``, ``compare``,
``overlay`` and ``project``.

All of them return objects with the same protocol as the modes (``render``,
``data``, ``at``, ``controls``, ``_display_``), so they compose: a contact sheet
of atlases, a comparison of a projection with an overlay, and so on.
"""

from __future__ import annotations

import inspect
from dataclasses import replace
from typing import Any, Callable

import numpy as np

from . import _colour as col
from . import _geometry as geo
from ._layers import Layers, Lines, Points, Raster
from ._objects import GRAPH_SIZE, PLANE_SIZE, Iterate, MathObject, _name, call_in_order, resolve, split_key
from ._params import Param

SHEET_WIDTH = 600


def _controls(objs) -> list[Param]:
    seen, out = set(), []
    for o in objs:
        for p in o.controls():
            if id(p) not in seen:
                seen.add(id(p))
                out.append(p)
    return out


def _union(extents) -> tuple | None:
    ex = [e for e in extents if e is not None]
    if not ex:
        return None
    a = np.array(ex, float)
    return (a[:, 0].min(), a[:, 1].max(), a[:, 2].min(), a[:, 3].max())


# =====================================================================================
# contact sheet
# =====================================================================================


def _values_of(obj, name: str, spec) -> list:
    if isinstance(spec, (range, list, np.ndarray)):
        return list(spec)
    if isinstance(spec, tuple) and len(spec) in (2, 3) and all(np.isscalar(v) for v in spec):
        n = int(spec[2]) if len(spec) == 3 else 12
        p = obj.params.get(split_key(name)[0]) if hasattr(obj, "params") else None
        vals = np.linspace(float(spec[0]), float(spec[1]), n)
        if isinstance(p, Param) and p.kind == "integer":
            return [int(round(v)) for v in vals]
        return list(vals)
    raise TypeError(f"over[{name!r}]: a list of values, a range, or (lo, hi[, n])")


class ContactSheet:
    """Thumbnails of an object over a grid of parameter values."""

    mode = "contact_sheet"

    def describe(self):
        """A compact text description for agents (``.facts`` holds the same as data)."""
        from ._describe import describe

        return describe(self)

    def __init__(self, obj, over: dict):
        if not isinstance(over, dict) or not 1 <= len(over) <= 2:
            raise TypeError("over= takes one or two parameters: {name: values}")
        self.obj, self.over = obj, over
        self.names = list(over)
        for n in self.names:
            base = split_key(n)[0]
            if base not in _params_of(obj):
                raise KeyError(f"{base!r} is not a parameter of {obj!r}")
        self.axes = [_values_of(obj, n, v) for n, v in over.items()]
        if len(self.axes) == 1:
            self.cells = [{self.names[0]: v} for v in self.axes[0]]
            n = len(self.cells)
            tw = int(np.clip(SHEET_WIDTH / np.ceil(np.sqrt(n)), 56, 150))
            self.cols = max(1, min(n, SHEET_WIDTH // (tw + 6)))
        else:
            self.cells = [{self.names[0]: a, self.names[1]: b} for b in self.axes[1] for a in self.axes[0]]
            self.cols = len(self.axes[0])
            tw = int(np.clip(SHEET_WIDTH / self.cols - 6, 40, 150))
        self.rows = int(np.ceil(len(self.cells) / self.cols))
        home = _home(obj)
        r = 1.0 if home is None else float(np.clip((home[3] - home[2]) / (home[1] - home[0]), 0.3, 2.5))
        if home is None:
            ds = obj.default_size()
            r = ds[1] / ds[0]
        self.thumb = (tw, max(24, int(tw * r)))

    def label(self, i: int) -> str:
        return " · ".join(_short(v) for v in self.cells[i].values())

    def cell(self, i: int):
        return self.obj.at(**self.cells[i])

    def render_cell(self, i: int, quality: float = 1.0) -> Layers:
        o = self.cell(i)
        w, h = self.thumb
        return o.render(None, (2 * w, 2 * h), quality)  # 2x: crisp on high-density screens

    def controls(self) -> list[Param]:
        """All controls, the swept ones included: like an atlas, a click on a thumbnail moves them."""
        return self.obj.controls()

    def at(self, **values) -> ContactSheet:
        return ContactSheet(self.obj.at(**values), self.over)

    def render(self, extent=None, size=None, quality=1.0) -> Layers:
        """The first thumbnail (the viewer streams the others)."""
        return self.render_cell(0, quality)

    def data(self) -> dict:
        return {"cells": self.cells}

    def home(self):
        return None

    def default_size(self):
        return self.thumb

    def __fingerprint__(self):
        return ("sheet", self.obj, self.cells)

    def _display_(self):
        from ._display import show_sheet

        return show_sheet(self)

    def __repr__(self) -> str:
        return f"<mi.contact_sheet {len(self.cells)} cells over {self.names} of {self.obj!r}>"


def _short(v) -> str:
    if isinstance(v, (float, np.floating)):
        return f"{v:.4g}"
    if isinstance(v, (complex, np.complexfloating)):
        return f"{v.real:.3g}{v.imag:+.3g}i"
    if isinstance(v, np.ndarray):
        return f"array{v.shape}"
    return str(v)


def _params_of(obj) -> dict:
    if hasattr(obj, "params"):
        return obj.params
    inner = getattr(obj, "obj", None)
    return _params_of(inner) if inner is not None else {}


def _home(obj):
    try:
        return obj.home()
    except Exception:
        return None


def contact_sheet(obj, over: dict) -> ContactSheet:
    """Grid of thumbnails of ``obj`` over parameter values; click one to open it.

    ``over={"rule": range(256)}``, ``{"seq": ["AB", "AABB"]}``, ``{"a": (0, 1, 8), "b": (0, 1, 8)}``
    or one entry of an array parameter: ``{"A[1, 0, 1]": np.linspace(-0.2, 0.2, 9)}``.
    """
    return ContactSheet(obj, over)


# =====================================================================================
# compare
# =====================================================================================


class Compare:
    """Several objects side by side. Shared parameters link them; views with the same
    domain also share pan and zoom."""

    mode = "compare"

    def describe(self):
        """A compact text description for agents (``.facts`` holds the same as data)."""
        from ._describe import describe

        return describe(self)

    def __init__(self, *objs):
        if len(objs) < 2:
            raise TypeError("mi.compare takes two or more objects")
        self.objs = list(objs)

    def controls(self):
        return _controls(self.objs)

    def at(self, **values):
        return Compare(*[o.at(**{k: v for k, v in values.items() if split_key(k)[0] in _params_of(o)})
                         for o in self.objs])

    def render(self, extent=None, size=None, quality=1.0) -> Layers:
        return self.objs[0].render(extent, size, quality)

    def data(self) -> list:
        return [o.data() for o in self.objs]

    def home(self):
        return _home(self.objs[0])

    def default_size(self):
        return self.objs[0].default_size()

    def __fingerprint__(self):
        return ("compare", self.objs)

    def _display_(self):
        from ._display import show_compare

        return show_compare(self)

    def __repr__(self) -> str:
        return f"<mi.compare {self.objs!r}>"


def compare(*objs) -> Compare:
    """Side-by-side views of objects (or of the same object rendered differently)."""
    return Compare(*objs)


# =====================================================================================
# overlay
# =====================================================================================


class Overlay:
    """Several objects drawn in one view.

    From the bottom: opaque pictures (maps, fates), pictures on white paper (regions, whose outside is
    transparent here), then curves and points. Within each group, the order of the arguments.
    """

    mode = "overlay"

    def describe(self):
        """A compact text description for agents (``.facts`` holds the same as data)."""
        from ._describe import describe

        return describe(self)

    def __init__(self, *objs):
        if not objs:
            raise TypeError("mi.overlay takes one or more objects")
        self.objs = list(objs)

    def controls(self):
        return _controls(self.objs)

    def handles(self):
        out = []
        for o in self.objs:
            out += o.handles() if hasattr(o, "handles") else []
        return out

    def at(self, **values):
        return Overlay(*[o.at(**{k: v for k, v in values.items() if split_key(k)[0] in _params_of(o)})
                         for o in self.objs])

    def home(self):
        return _union(_home(o) for o in self.objs)

    def default_size(self):
        return PLANE_SIZE if self.home() is not None else GRAPH_SIZE

    def render(self, extent=None, size=None, quality=1.0) -> Layers:
        extent = tuple(extent or self.home() or self.objs[0].render(None, size, quality).extent)
        parts = [o.render(extent, size, quality) for o in self.objs]
        rasters = [L for p in parts for L in p.layers if isinstance(L, Raster)]
        opaque = [L for L in rasters if not L.paper]
        rasters = opaque + [replace(L, rgba=col.off_white(L.rgba)) for L in rasters if L.paper]
        vectors = [L for p in parts for L in p.layers if not isinstance(L, Raster)]
        first = parts[0]
        return Layers(extent, rasters + vectors, aspect=first.aspect, xlabel=first.xlabel, ylabel=first.ylabel)

    def data(self) -> list:
        return [o.data() for o in self.objs]

    def __fingerprint__(self):
        return ("overlay", self.objs)

    def _display_(self):
        from ._display import show_object

        return show_object(self)

    def __repr__(self) -> str:
        return f"<mi.overlay {self.objs!r}>"


def overlay(*objs) -> Overlay:
    """Draw several objects in the same view: ``mi.overlay(table, orbit)``.

    Regions are transparent outside the set, so ``mi.overlay(f, region)`` shows the region on the map of ``f``.
    """
    return Overlay(*objs)


# =====================================================================================
# project
# =====================================================================================


class Projection:
    """The points of an object mapped to the plane (or to space) by ``f``.

    Orbits, generated points, members of a set of integers, sections of flows, and
    the image of a curve or surface in R^n. ``f`` names the coordinates it needs (and
    any parameter); a curve or surface has unnamed components, passed in order.
    ``f`` returns a complex number, a pair (x, y), or a triple (x, y, z) for a 3D view.
    """

    mode = "project"

    def describe(self):
        """A compact text description for agents (``.facts`` holds the same as data)."""
        from ._describe import describe

        return describe(self)

    def __init__(self, obj, f: Callable, join: bool = False, **params):
        self.obj, self.f, self.join = obj, f, bool(join)
        self.own = dict(params)  # parameters of f alone (e.g. a rotation angle)
        for k, v in self.own.items():
            if isinstance(v, Param) and not v.widget.label:
                v.widget.label = k
        if not hasattr(obj, "params"):
            raise TypeError("mi.project takes an object made with a mode (mi.iterate, mi.generate, ...)")
        sig = inspect.signature(f)
        self._args = [p.name for p in sig.parameters.values()
                      if p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD)]
        if not any(p.kind is p.VAR_KEYWORD for p in sig.parameters.values()):
            unknown = [k for k in self.own if k not in sig.parameters]
            if unknown:
                raise TypeError(f"{getattr(f, '__name__', 'f')}() has no argument {', '.join(unknown)}")

    @property
    def params(self) -> dict:
        return {**self.obj.params, **self.own}

    def values(self) -> dict:
        return {**self.obj.values(), **{k: resolve(v) for k, v in self.own.items()}}

    def controls(self):
        out = self.obj.controls()
        for v in self.own.values():
            if isinstance(v, Param) and all(p is not v for p in out):
                out.append(v)
        return out

    def handles(self):
        return []

    def at(self, **values):
        own = {k: v for k, v in values.items() if k in self.own}
        rest = {k: v for k, v in values.items() if k not in self.own}
        return Projection(self.obj.at(**rest) if rest else self.obj, self.f, self.join, **{**self.own, **own})

    def _coordinates(self) -> tuple[list, bool]:
        """-> (families, is_curve): each family is (names or None, list of arrays (lines, points) or (P, K))."""
        from ._objects import Map
        from ._region import Region

        o = self.obj
        if isinstance(o, Map):
            if o.output() != "space" and not (o.input == "real" and o.output() == "vector"):
                raise TypeError("mi.project of a map: a curve or surface given by its components")
            return [(None, fam) for fam in o.coordinate_lines()], True
        if isinstance(o, Iterate):
            orb = o.orbits()  # (steps + 1, dim, K)
            return [(o.state_names, [orb[:, j, :] for j in range(o.dim)])], False
        if isinstance(o, Region):
            e = o.elements()[:, None]
            return [(o.state_names, [e])], False
        if hasattr(o, "section_points"):
            pts = o.section_points()  # list over seeds of (P, d)
            n = max((len(p) for p in pts), default=0)
            arr = np.full((n, len(o.state_names), len(pts)), np.nan)
            for k, p in enumerate(pts):
                arr[: len(p), :, k] = p
            return [(o.state_names, [arr[:, j, :] for j in range(len(o.state_names))])], False
        if hasattr(o, "limit_points") and o.kind == "maps":
            z, _ = o.limit_points()
            comps = [z[:, None]] if len(o.state_names) == 1 else [z.real[:, None], z.imag[:, None]]
            return [(o.state_names, comps)], False
        raise NotImplementedError(f"mi.project of a {getattr(o, 'mode', o)} object")

    def _apply(self, names, comps):
        vals = self.values()
        args, variables, kw, free = [], [], {}, list(range(len(comps)))
        for a in self._args:
            if names is not None and a in names:
                args.append(comps[names.index(a)])
                variables.append(a)
            elif a in vals:
                kw[a] = vals[a]
            elif names is None and free:
                args.append(comps[free.pop(0)])
                variables.append(a)
            else:
                what = ", ".join(names) if names else f"{len(comps)} components"
                raise TypeError(f"{_name(self.f)}: {a!r} is neither a coordinate ({what}) nor a parameter")
        with np.errstate(all="ignore"):
            out = call_in_order(self.f, variables, tuple(args), kw, self._args)
        if isinstance(out, (tuple, list)):
            out = [np.asarray(c, float) for c in out]
        else:
            z = np.asarray(out)
            out = [z.real.astype(float), z.imag.astype(float)]
        if len(out) not in (2, 3):
            raise ValueError(f"{_name(self.f)} must return a complex number, (x, y) or (x, y, z)")
        shape = np.broadcast_shapes(*[c.shape for c in out])
        return np.stack([np.broadcast_to(c, shape) for c in out], -1)  # (..., 2|3)

    def _tracks(self) -> tuple[list[np.ndarray], bool]:
        """-> (tracks, is_curve): one array (points, 2|3) per polyline / orbit."""
        def compute():
            fams, curve = self._coordinates()
            tracks = []
            for names, comps in fams:
                xy = self._apply(names, comps)
                if xy.ndim == 2:
                    tracks.append(xy)
                elif curve:  # (lines, points, d): each line a track
                    tracks += list(xy)
                else:  # (P, K, d): each seed a track
                    tracks += [xy[:, k] for k in range(xy.shape[1])]
            return tracks, curve

        from ._fingerprint import CACHE, fingerprint

        return CACHE.get(fingerprint("project", self), compute)

    def tracks(self) -> list[np.ndarray]:
        return self._tracks()[0]

    @property
    def dim(self) -> int:
        tr = self.tracks()
        return tr[0].shape[-1] if tr else 2

    def data(self) -> dict:
        return {"tracks": self.tracks()}

    def is_space(self) -> bool:
        return self.dim == 3

    def home(self):
        if self.dim == 3:
            return (-1.0, 1.0, -1.0, 1.0)
        tr = [t for t in self.tracks() if len(t)]
        if not tr:
            return (-1.0, 1.0, -1.0, 1.0)
        return geo.bbox(np.concatenate(tr), equal=True)

    def default_size(self):
        return PLANE_SIZE

    def render(self, extent=None, size=None, quality=1.0) -> Layers:
        from ._objects import space_layers

        tracks, curve = self._tracks()
        if self.dim == 3:
            if curve:
                fams, _ = self._coordinates()
                per = [len(c[0]) if np.ndim(c[0]) == 2 else 1 for _, c in fams]
                out, i = [], 0
                for n in per:
                    out.append(np.stack(tracks[i:i + n]))
                    i += n
                return space_layers(out)
            if self.join:
                return space_layers([np.stack(tracks)])
            from ._layers import scene

            xyz = np.concatenate(tracks)
            rgb = col.categorical(np.repeat(np.arange(len(tracks)), [len(t) for t in tracks]))
            rgba = np.concatenate([rgb, np.full((len(rgb), 1), 255, np.uint8)], 1)
            sc = scene(xyz)
            r = sc["radius"]
            return Layers((-r, r, -r, r), [Points(xyz, colors=rgba, size=1.5)], space=sc)
        extent = tuple(extent or self.home())
        K = len(tracks)
        if curve:
            fams, _ = self._coordinates()
            layers, i = [], 0
            from ._objects import FAMILY

            for j, (_, comps) in enumerate(fams):
                n = len(comps[0]) if np.ndim(comps[0]) == 2 else 1
                layers.append(Lines.join(tracks[i:i + n], color=col.hexa(col.ink(FAMILY[j % 2], j % 2)), width=1.0, alpha=0.85))
                i += n
            return Layers(extent, layers, xlabel="x", ylabel="y")
        rgb = col.categorical(np.arange(K))
        if self.join:
            colours = np.concatenate([rgb, np.full((K, 1), 220, np.uint8)], 1)
            layers = [Lines.join(tracks, colors=colours, width=1.0)]
        else:
            n = [len(t) for t in tracks]
            xy = np.concatenate(tracks) if tracks else np.zeros((0, 2))
            if K == 1:
                layers = [Points(xy, color=col.hexa(col.ink("#1d3a6e")), size=1.8 if len(xy) < 20000 else 1.2)]
            else:
                colours = np.repeat(np.concatenate([rgb, np.full((K, 1), 255, np.uint8)], 1), n, axis=0)
                layers = [Points(xy, colors=colours, size=1.6)]
        return Layers(extent, layers, xlabel="x", ylabel="y")

    def __fingerprint__(self):
        return ("project", self.obj, self.f, self.join, {k: resolve(v) for k, v in self.own.items()})

    def _display_(self):
        from ._display import show_object

        return show_object(self)

    def __repr__(self) -> str:
        return f"<mi.project {_name(self.f)} of {self.obj!r}>"


def project(obj, f: Callable, join: bool = False, **params) -> Projection:
    """Map the points of an object to the plane or to space: ``mi.project(orbit, lambda s, p: table(s))``.

    ``f`` names the coordinates it needs and returns a complex number, a pair (x, y) or a
    triple (x, y, z) (a 3D scene). Its own parameters are passed as keywords
    (``mi.project(T, rotate, theta=theta)``). The source is an orbit (mi.iterate with
    seeds), a map (its components, in order), a set of integers, a Poincaré section or an
    IFS. ``join=True`` connects consecutive points of each orbit.
    """
    return Projection(obj, f, join, **params)


__all__ = ["Compare", "ContactSheet", "Overlay", "Projection", "compare", "contact_sheet", "overlay", "project",
           "resolve"]
