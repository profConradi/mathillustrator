"""Lazy mathematical objects: explicit (``mi.map``) and iterative (``mi.iterate``).

An object is (mode, definition, domain, parameters, options). Nothing is computed
until it is rendered or queried.

Parameters reach the definition as named arguments, so operators can substitute
them. A *swept* parameter (set by ``atlas``) holds a flat array of values; the
evaluation broadcasts it against the state, so one vectorised pass computes the
object for every parameter value at once.
"""

from __future__ import annotations

import copy
import inspect
import re
from typing import Any, Callable

import numpy as np

from . import _colour as col
from . import _geometry as geo
from ._domain import Integers, Interval, Plane, plane
from ._fingerprint import CACHE, fingerprint
from ._layers import Layers, Lines, Points, Raster, scene
from ._params import Param
from ._symbolic import adapt, definition, explain, is_symbolic

PLANE_SIZE = (440, 440)
GRAPH_SIZE = (520, 300)


def _signature(fn: Callable) -> inspect.Signature:
    try:
        return inspect.signature(fn)
    except (TypeError, ValueError) as e:  # builtins without signature
        raise TypeError(f"cannot read the arguments of {fn!r}; wrap it in a lambda") from e


def _name(fn) -> str:
    return getattr(fn, "__name__", repr(fn))


def argument_names(fn: Callable) -> list[str]:
    """Names of the arguments that can be given by position, in order."""
    return [p.name for p in _signature(fn).parameters.values() if p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD)]


def call_in_order(fn: Callable, names, state: tuple, kw: dict, order: list[str] | None = None):
    """``fn(*state, **kw)``, also when a parameter is written before a variable (``lambda c, z: ...``).

    ``names`` are the variables that ``state`` gives, in the order of the signature."""
    if kw and names and len(names) == len(state):
        order = argument_names(fn) if order is None else order
        head = order[: order.index(names[-1]) + 1]
        if len(head) > len(names):
            by_name = dict(zip(names, state))
            return fn(*(by_name[n] if n in by_name else kw[n] for n in head),
                      **{k: v for k, v in kw.items() if k not in head})
    return fn(*state, **kw)


_ENTRY = re.compile(r"\s*(\w+)\s*\[([\d,\s]+)\]\s*")


def split_key(key: str) -> tuple[str, tuple[int, ...] | None]:
    """'A' -> ('A', None); 'A[1, 0, 2]' -> ('A', (1, 0, 2)): one entry of an array parameter."""
    m = _ENTRY.fullmatch(key)
    if m is None:
        return key, None
    return m.group(1), tuple(int(i) for i in m.group(2).split(",") if i.strip())


def resolve(v):
    return v.value if isinstance(v, Param) else v


class MathObject:
    """Common behaviour: parameters, substitution, display, fingerprint."""

    mode = "object"

    def describe(self):
        """A compact text description for agents (``.facts`` holds the same as data)."""
        from ._describe import describe

        return describe(self)
    index_name: str | None = None  # reserved argument filled with the step index / time

    def __init__(self, fn: Callable, params: dict, on: Any, extra: tuple = ()):
        """``extra``: parameter names used elsewhere (e.g. by a seeds function), not by ``fn``."""
        self.fn = fn
        self.params = dict(params)
        self.on = on
        self._swept: frozenset[str] = frozenset()
        sig = _signature(fn)
        accepts_kw = any(p.kind is p.VAR_KEYWORD for p in sig.parameters.values())
        self._accepts = None if accepts_kw else frozenset(sig.parameters)
        self._order = argument_names(fn)
        unknown = [k for k in self.params if k not in sig.parameters and not accepts_kw and k not in extra]
        if unknown:
            raise TypeError(f"{_name(fn)}() has no argument {', '.join(unknown)}")
        positional = [
            p.name for p in sig.parameters.values()
            if p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD) and p.default is p.empty
        ]
        self.uses_index = self.index_name in sig.parameters and self.index_name not in self.params
        self.state_names = [n for n in positional if n not in self.params and n != self.index_name]
        if self.uses_index and not self.state_names and self.index_name in positional:
            # lambda n, a: ... -- the only variable is the state (an integer), not the step index
            self.uses_index, self.state_names = False, [self.index_name]
        missing = [p.name for p in sig.parameters.values() if p.kind is p.KEYWORD_ONLY
                   and p.default is p.empty and p.name not in self.params]
        if missing:
            raise TypeError(f"{_name(fn)}() needs a value for {', '.join(missing)}")
        for k, v in self.params.items():
            if isinstance(v, Param) and not v.widget.label:
                v.widget.label = k

    # -- parameters --------------------------------------------------------------
    def values(self) -> dict[str, Any]:
        """Current parameter values (controls resolved)."""
        return {k: (v.value if isinstance(v, Param) else v) for k, v in self.params.items()}

    def probe_values(self) -> dict[str, Any]:
        """Parameter values for a quick probe: a swept parameter contributes its first value."""
        v = self.values()
        for k in self._swept:
            v[k] = v[k][0]
        return v

    def at(self, **values) -> MathObject:
        """The same object with some parameters fixed to plain values.

        ``obj.at(A=...)`` replaces a parameter; ``obj.at(**{"A[1, 0]": 0.3})`` changes
        one entry of an array parameter.
        """
        plain, entries = {}, {}
        for k, v in values.items():
            name, idx = split_key(k)
            (plain if idx is None else entries)[k] = v
        unknown = [k for k in plain if k not in self.params] + [
            k for k in entries if split_key(k)[0] not in self.params]
        if unknown:
            raise KeyError(f"no parameter {', '.join(unknown)}; parameters are {sorted(self.params)}")
        new = copy.copy(self)
        new.params = {**self.params, **plain}
        for k, v in entries.items():
            name, idx = split_key(k)
            arr = np.array(resolve(new.params[name]), copy=True)
            arr[idx] = v
            new.params[name] = arr
        new._swept = self._swept - set(plain) - {split_key(k)[0] for k in entries}
        return new

    def sweep(self, **arrays) -> MathObject:
        """Fix parameters to flat arrays of values (used by operators)."""
        new = self.at(**{k: np.asarray(v).ravel() for k, v in arrays.items()})
        new._swept = self._swept | frozenset(arrays)
        return new

    def controls(self) -> list[Param]:
        seen, out = set(), []
        for v in self.params.values():
            if isinstance(v, Param) and id(v) not in seen:
                seen.add(id(v))
                out.append(v)
        return out

    def handles(self) -> list[dict]:
        """Complex parameters (and point sets) drawn as draggable points on a planar view."""
        if not isinstance(self.on, Plane):
            return []
        return [{"ref": p.ref, "kind": p.kind, "label": k} for k, p in self.params.items()
                if isinstance(p, Param) and p.kind in ("complex", "points", "pointset") and k not in self._swept]

    def _options(self) -> dict:
        return {}

    def __fingerprint__(self):
        return (self.mode, self.fn, self.values(), self.on, self._options(), sorted(self._swept))

    # -- evaluation ----------------------------------------------------------------
    def _call(self, state: tuple, values: dict, index=None) -> tuple:
        kw = dict(values) if self._accepts is None else {k: v for k, v in values.items() if k in self._accepts}
        if self.uses_index:
            kw[self.index_name] = index
        out = call_in_order(self.fn, self.state_names, state, kw, self._order)
        shape = np.shape(state[0])
        if isinstance(out, (tuple, list)):
            return tuple(np.broadcast_to(np.asarray(o), shape) for o in out)
        return (np.broadcast_to(np.asarray(out), shape),)

    # -- display -------------------------------------------------------------------
    def render(self, extent=None, size=None, quality: float = 1.0) -> Layers:  # pragma: no cover
        raise NotImplementedError

    def home(self) -> tuple[float, float, float, float] | None:
        return self.on.extent if isinstance(self.on, Plane) else None

    def default_size(self) -> tuple[int, int]:
        return PLANE_SIZE if isinstance(self.on, Plane) else GRAPH_SIZE

    def _display_(self):
        from ._display import show_object

        return show_object(self)

    def __repr__(self) -> str:
        vals = ", ".join(f"{k}={v!r}" for k, v in self.values().items() if k not in self._swept)
        return f"<mi.{self.mode} {_name(self.fn)}({', '.join(self.state_names)}) {vals}>"


def label_set(p: Param) -> bool:
    return bool(p.widget.label)


def _scaled(size, quality):
    w, h = size
    return max(8, int(w * quality)), max(8, int(h * quality))


# =================================================================================
# Explicit mode
# =================================================================================


class Map(MathObject):
    """f: D -> R^n or C. One variable on a plane is complex z; (x, y) are real."""

    mode = "map"

    def __init__(self, fn: Callable, /, on=None, **params):
        super().__init__(fn, params, on if on is not None else plane(-2, 2))
        k = len(self.state_names)
        if k not in (1, 2):
            raise TypeError(f"{_name(fn)}: a map takes one variable (z on a plane, t on an interval) or two (x, y); "
                            f"found {self.state_names}")
        if isinstance(self.on, Interval) and k != 1:
            raise TypeError("a map on an interval takes one variable")
        if isinstance(self.on, Integers) and k != 1:
            raise TypeError("a sequence on the integers takes one variable, n")

    @property
    def input(self) -> str:
        if isinstance(self.on, Interval):
            return "real"
        if isinstance(self.on, Integers):
            return "integer"  # a sequence: f(n) for the integers n of the domain
        return "complex" if len(self.state_names) == 1 else "xy"

    def __call__(self, *args):
        """Evaluate with the current parameter values."""
        return call_in_order(self.fn, self.state_names, args, self.values(), self._order)

    def _grid_state(self, extent, w, h) -> tuple:
        X, Y = Plane(*extent).grid(w, h)
        return (X + 1j * Y,) if self.input == "complex" else (X, Y)

    def evaluate(self, state: tuple, values: dict | None = None) -> tuple:
        with np.errstate(all="ignore"):
            return self._call(state, self.values() if values is None else values)

    def output(self) -> str:
        """'complex', 'scalar' or 'vector', found by evaluating at three points."""
        key = fingerprint("out", self.fn, self.values(), self.input)

        def probe():
            if self.input == "real":
                t = np.linspace(*self.on.extent, 3)
                s = (t,)
            elif self.input == "integer":
                s = (np.array([self.on.lo, (self.on.lo + self.on.hi) // 2, self.on.hi], np.int64),)
            elif self.input == "complex":
                s = (np.array([0.3 + 0.2j, -0.7 + 0.5j, 1.1 - 0.4j]),)
            else:
                s = (np.array([0.3, -0.7, 1.1]), np.array([0.2, 0.5, -0.4]))
            out = self.evaluate(s)
            if len(out) >= 3:
                return "space"  # a curve or surface in R^n (n >= 3)
            if len(out) == 2:
                return "vector"
            return "complex" if np.iscomplexobj(out[0]) else "scalar"

        return CACHE.get(key, probe)

    def field(self, x, y):
        """(u, v) for a vector field on the plane."""
        u, v = self.evaluate((x, y))[:2]
        return u, v

    def data(self, size=(256, 256)) -> dict:
        if self.input == "integer":
            n = self.on.grid()
            return {"n": n, "value": self.evaluate((n,))}
        if self.input == "real":
            t = self.on.grid(size[0])
            return {"t": t, "value": self.evaluate((t,))}
        w, h = size
        st = self._grid_state(self.on.extent, w, h)
        return {"grid": st, "value": self.evaluate(st)}

    def coordinate_lines(self, n_lines: int = 24, n_pts: int = 161) -> list[list[np.ndarray]]:
        """The image of a curve (one family) or of a grid of coordinate lines of a surface (two
        families): for each family, the output components as arrays (lines, points)."""
        def compute():
            if self.input == "real":
                t = self.on.grid(n_pts * 10)[None, :]
                fams = [(t,)]
            else:
                u0, u1, v0, v1 = self.on.extent
                a = np.linspace(u0, u1, n_lines)[:, None] * np.ones((1, n_pts))
                b = np.ones((n_lines, 1)) * np.linspace(v0, v1, n_pts)[None, :]
                c = np.ones((n_lines, 1)) * np.linspace(u0, u1, n_pts)[None, :]
                d = np.linspace(v0, v1, n_lines)[:, None] * np.ones((1, n_pts))
                fams = [(a, b), (c, d)]
                if self.input == "complex":
                    fams = [(x + 1j * y,) for x, y in fams]
            out = []
            for st in fams:
                comps = self.evaluate(st)
                if len(comps) == 1 and np.iscomplexobj(comps[0]):
                    comps = (comps[0].real, comps[0].imag)
                out.append([np.asarray(c, float) for c in comps])
            return out

        return CACHE.get(fingerprint("coordinate-lines", self, n_lines, n_pts), compute)

    def is_space(self) -> bool:
        return self.output() == "space"

    def _render_space(self) -> Layers:
        fams = self.coordinate_lines()
        k = len(fams[0])
        if k != 3:
            raise ValueError(f"{_name(self.fn)} has {k} components: a curve or surface in R^{k} needs "
                             f"mi.project(obj, f) with f giving 2 or 3 coordinates")
        return space_layers([np.stack(f, -1) for f in fams])

    def home(self):
        if self.output() == "space":
            return (-1.0, 1.0, -1.0, 1.0)
        if isinstance(self.on, Plane):
            return self.on.extent
        if self.output() != "scalar":  # a parametric curve lives in the plane: keep its aspect ratio
            return geo.bbox(self._curve(), equal=True)
        return None

    def render(self, extent=None, size=None, quality=1.0) -> Layers:
        size = size or self.default_size()
        if self.output() == "space":
            return self._render_space()
        if self.input == "real":
            return self._render_curve(extent, size)
        if self.input == "integer":
            return self._render_sequence(extent)
        extent = tuple(extent or self.on.extent)
        out = self.output()
        if out == "vector":
            lines, arrows = geo.streamlines(self.field, extent, density=max(10, int(24 * quality)))
            return Layers(extent, [lines, arrows], xlabel=self.state_names[0], ylabel=self.state_names[-1])
        w, h = _scaled(size, quality)

        def raster():
            val = self.evaluate(self._grid_state(extent, w, h))[0]
            if out == "complex":
                return col.domain_colouring(val)
            return col.scalar_field(np.asarray(val, float))

        rgba = CACHE.get(fingerprint("map-raster", col.current(), self, extent, w, h), raster)
        labels = ("Re z", "Im z") if self.input == "complex" else tuple(self.state_names)
        return Layers(extent, [Raster(rgba, extent)], xlabel=labels[0], ylabel=labels[1])

    def _render_curve(self, extent, size) -> Layers:
        out = self.output()
        if out == "scalar":  # graph of a real function
            lo, hi = (extent[0], extent[1]) if extent else self.on.extent
            t = np.linspace(lo, hi, 1500)
            y = np.asarray(self.evaluate((t,))[0], float)
            y = np.where(np.isfinite(y), y, np.nan)
            if extent:
                ext = tuple(extent)
            else:
                a, b = col.robust_range(y, 0.5, 99.5)
                pad = 0.08 * (b - a)
                ext = (lo, hi, a - pad, b + pad)
            fname = _name(self.fn)
            anonymous = fname == "<lambda>" or type(self.fn).__name__ == "SymbolicFunction"  # a formula is in the caption
            ylabel = f"f({self.state_names[0]})" if anonymous else fname
            return Layers(ext, [Lines(np.stack([t, y], -1), color=col.hexa(col.ink("#2a4d8f")), width=1.6)], aspect="auto",
                          xlabel=self.state_names[0], ylabel=ylabel)
        xy = self._curve()
        ext = tuple(extent) if extent else geo.bbox(xy, equal=True)
        return Layers(ext, [Lines(xy, color=col.hexa(col.ink("#2a4d8f")), width=1.6)], xlabel="x", ylabel="y")

    def _render_sequence(self, extent) -> Layers:
        """A sequence: the points (n, f(n)), or the points f(n) of the plane for complex or vector values."""
        lo, hi = self.on.lo, self.on.hi
        if extent and self.output() == "scalar":  # only the integers in view
            lo, hi = max(lo, int(np.ceil(extent[0]))), min(hi, int(np.floor(extent[1])))
        n = np.arange(lo, max(lo, hi) + 1, dtype=np.int64)
        size = 2.4 if len(n) <= 500 else 1.6 if len(n) <= 20000 else 1.1
        if self.output() != "scalar":
            xy = self._curve()
            ext = tuple(extent) if extent else geo.bbox(xy, equal=True)
            return Layers(ext, [Points(xy, color=col.hexa(col.ink("#2a4d8f")), size=size)], xlabel="x", ylabel="y")
        y = np.asarray(self.evaluate((n,))[0], float)
        y = np.where(np.isfinite(y), y, np.nan)
        if extent:
            ext = tuple(extent)
        else:
            a, b = col.robust_range(y, 0, 100)
            pad = 0.06 * (b - a)
            ext = (float(lo) - 0.01 * (hi - lo + 1), float(hi) + 0.01 * (hi - lo + 1), a - pad, b + pad)
        fname = _name(self.fn)
        anonymous = fname == "<lambda>" or type(self.fn).__name__ == "SymbolicFunction"
        v = self.state_names[0]
        return Layers(ext, [Points(np.stack([n.astype(float), y], -1), color=col.hexa(col.ink("#2a4d8f")), size=size)], aspect="auto",
                      xlabel=v, ylabel=f"f({v})" if anonymous else fname)

    def _curve(self) -> np.ndarray:
        def compute():
            t = self.on.grid(3000)
            o = self.evaluate((t,))
            pts = [o[0].real, o[0].imag] if self.output() == "complex" else [o[0], o[1]]
            return np.stack(pts, -1).astype(float)

        return CACHE.get(fingerprint("curve", self), compute)


FAMILY = ("#2a4d8f", "#c0532b")


def space_layers(families: list[np.ndarray]) -> Layers:
    """3D polylines: each family an array (lines, points, 3); far points (near infinity) are cut."""
    allp = np.concatenate([f.reshape(-1, 3) for f in families])
    sc = scene(allp)
    lines = []
    for i, f in enumerate(families):
        f = np.array(f, float)
        far = np.linalg.norm(f - np.asarray(sc["center"]), axis=-1) > 12 * sc["radius"]
        f[far] = np.nan
        lines.append(Lines.join(list(f), color=col.hexa(col.ink(FAMILY[i % 2], i % 2)), width=1.0, alpha=0.85))
    return Layers((-sc["radius"], sc["radius"], -sc["radius"], sc["radius"]), lines, space=sc, xlabel="", ylabel="")


def make_map(f: Callable, /, on=None, **params) -> Map:
    """Explicit mode: ``mi.map(lambda z, c: (z**3 - 1) / (z**2 + c), c=c, on=mi.plane(-2, 2))``.

    The definition may also be a SymPy formula, with the controls written in it:
    ``mi.map((z**3 - 1) / (z**2 + c), on=mi.plane(-2, 2))``. The other symbols are the variables, in
    alphabetical order; ``sp.Lambda((y, x), ...)`` gives another order. A tuple is a vector or a point
    in space. Needs ``mathillustrator[sympy]``.
    """
    f, params = adapt(f, params, constant="x" if isinstance(on, Interval) else "n" if isinstance(on, Integers) else "z")
    try:
        return Map(f, on=on, **params)
    except TypeError as e:
        raise explain(f, e) from None


# =================================================================================
# Iterative mode
# =================================================================================


class Iterate(MathObject):
    """A discrete map T or the flow of a field, with seeds or a domain of seeds."""

    mode = "iterate"

    def __init__(self, T, /, on=None, seeds=None, steps=None, flow=None, dt=0.01, start=None, **params):
        self.field_map = None
        if isinstance(T, Map):
            self.field_map = T
            params = {**T.params, **params}
            on = on if on is not None else T.on
            flow = True if flow is None else flow
            fn = T.fn
        else:
            fn = T
            flow = bool(flow)
        self.flow = flow
        self.index_name = "t" if flow else "n"
        self.dt = float(dt)
        self._seed_args: tuple = ()
        if callable(seeds) and not isinstance(seeds, Param):  # seeds as a function of the parameters
            sig = _signature(seeds)
            self._seed_args = tuple(n for n in sig.parameters if n in params)
        self.start = start
        self._start_args: tuple = ()  # parameters a start function declares
        self._start_coords: tuple = ()  # its variables: the coordinates of the plane
        self._matrix: tuple[int, int] | None = None  # (rows, columns) when the state is a matrix
        if start is not None:
            if not callable(start):
                raise TypeError("start= must be a function of the coordinates of the plane")
            sig = _signature(start)
            self._start_args = tuple(n for n in sig.parameters if n in params)
            self._start_coords = tuple(
                q.name for q in sig.parameters.values()
                if q.kind in (q.POSITIONAL_ONLY, q.POSITIONAL_OR_KEYWORD) and q.default is q.empty and q.name not in params)
        super().__init__(fn, params, on, extra=self._seed_args + self._start_args)
        self.seeds = seeds
        self._steps = steps  # a number, or a control (mi.param) for a steps slider
        if isinstance(steps, Param) and not label_set(steps):
            steps.widget.label = "steps"
        if not self.state_names:
            raise TypeError(f"{_name(fn)}: no state variable left after the parameters")
        if start is not None:
            self._check_start()
        if isinstance(seeds, Param) and not label_set(seeds):
            seeds.widget.label = "seeds"
        if isinstance(on, Interval) and len(self.state_names) != 1:
            raise TypeError("an iteration on an interval has one state variable")

    def _check_start(self) -> None:
        """start= gives the state at each point of a plane: only the fate of the plane uses it."""
        if not isinstance(self.on, Plane):
            raise ValueError("start= needs on=mi.plane(...): it gives the state at each point of the plane")
        if self.seeds is not None:
            raise ValueError("start= and seeds= exclude each other: start= gives a state to every point of the plane")
        if self.flow:
            raise ValueError("start= is for maps, not flows")
        if len(self._start_coords) not in (1, 2):
            raise TypeError(f"{_name(self.start)}: start takes one variable (a complex point) or two (x, y)")
        x, y = self.on.generic_point()
        probe = self._start_value(np.array([x]), np.array([y]))
        shape = probe[0]
        if len(shape) == 2:
            if self.dim != 1:
                raise TypeError(f"start gives a {shape[0]}×{shape[1]} matrix, so {_name(self.fn)} must have one "
                                f"state variable (it has {', '.join(self.state_names)})")
            self._matrix = shape
        elif len(shape) == 1 and shape[0] != self.dim:
            raise TypeError(f"start gives {shape[0]} coordinates, {_name(self.fn)} has {self.dim} "
                            f"({', '.join(self.state_names)})")
        elif len(shape) == 0 and self.dim != 1:
            raise TypeError(f"start gives a number, {_name(self.fn)} has {self.dim} state variables")
        elif len(shape) > 2:
            raise TypeError("start must give a number, a tuple of coordinates or a matrix")

    def _start_value(self, X: np.ndarray, Y: np.ndarray) -> tuple[tuple, tuple]:
        """(shape of one state, tuple of flat arrays) of the start function at the points (X, Y)."""
        vals = self.values()
        if any(k in self._swept for k in self._start_args):
            raise NotImplementedError("a start function that depends on a swept parameter")
        args = (X + 1j * Y,) if len(self._start_coords) == 1 else (X, Y)
        with np.errstate(all="ignore"):
            out = call_in_order(self.start, self._start_coords, args, {k: vals[k] for k in self._start_args})
        leaves: list[np.ndarray] = []

        def walk(v) -> tuple:
            if isinstance(v, (list, tuple)):
                shapes = [walk(u) for u in v]
                if len(set(shapes)) > 1:
                    raise TypeError("start: rows of different lengths")
                return (len(v),) + (shapes[0] if shapes else ())
            a = np.asarray(v)
            if a.shape == X.shape or a.ndim == 0:
                leaves.append(np.broadcast_to(a, X.shape).ravel().copy())
                return ()
            # an array of states, one per point: split its trailing axes
            a = np.broadcast_to(a, X.shape + a.shape[X.ndim:]) if a.shape[:X.ndim] != X.shape else a
            rest = a.shape[X.ndim:]
            flat = a.reshape(X.size, -1)
            leaves.extend(flat[:, j].copy() for j in range(flat.shape[1]))
            return rest

        shape = walk(out)
        return shape, tuple(leaves)

    def _call(self, state: tuple, values: dict, index=None) -> tuple:
        if self._matrix is None:
            return super()._call(state, values, index)
        r, c = self._matrix
        n = np.shape(state[0])
        X = np.stack(state, -1).reshape(n + (r, c))
        out = np.asarray(super()._call((X,), values, index)[0]).reshape(n + (r * c,))
        return tuple(out[..., j] for j in range(r * c))

    @property
    def steps(self):
        """The number of steps (a control's current value), or None for the default."""
        v = resolve(self._steps)
        return None if v is None else int(v)

    def seeds_value(self):
        """The seeds as plain values: a control's value, or the seeds function evaluated."""
        if self._seed_args or (callable(self.seeds) and not isinstance(self.seeds, Param)):
            vals = self.values()
            if any(k in self._swept for k in self._seed_args):
                raise NotImplementedError("seeds that depend on a swept parameter")
            return self.seeds(**{k: vals[k] for k in self._seed_args})
        return resolve(self.seeds)

    def _options(self):
        seeds = self.seeds_value()
        return {"flow": self.flow, "dt": self.dt, "steps": self.steps,
                "seeds": None if seeds is None else np.asarray(seeds), "start": self.start}

    def controls(self) -> list[Param]:
        out = super().controls()
        for p in (self.seeds, self._steps):
            if isinstance(p, Param) and all(q is not p for q in out):
                out.append(p)
        return out

    def handles(self) -> list[dict]:
        out = super().handles()
        if isinstance(self.seeds, Param) and isinstance(self.on, Plane) and self.dim <= 2:
            out.append({"ref": self.seeds.ref, "kind": self.seeds.kind, "label": "", "small": True})
        return out

    # -- state ---------------------------------------------------------------------
    @property
    def dim(self) -> int:
        return len(self.state_names)

    @property
    def complex_state(self) -> bool:
        if self.start is not None:  # the state is what start gives: a complex number only if it is one
            if self._matrix is not None or self.dim != 1:
                return False
            x, y = self.on.generic_point()
            return bool(np.iscomplexobj(self._start_value(np.array([x]), np.array([y]))[1][0]))
        if self.dim != 1:
            return False
        if isinstance(self.on, Plane):
            return True
        if self.seeds is None:
            return False
        seeds = np.asarray(self.seeds_value())
        if np.iscomplexobj(seeds):
            return True
        # real seeds, but the map may leave the real line: z**2 + c with c complex and seeds=[0]
        try:
            with np.errstate(all="ignore"):
                out = self._call((np.atleast_1d(seeds.astype(float)).ravel()[:3],), self.probe_values(), 0)
            return bool(np.iscomplexobj(out[0]))
        except Exception:
            return False

    @property
    def integer_state(self) -> bool:
        return isinstance(self.on, Integers)

    def seed_state(self, seeds=None, n_random: int = 0) -> tuple:
        """Seeds as a tuple of flat arrays, one per state variable."""
        if seeds is None:
            seeds = self.seeds_value()
        if seeds is None:
            if n_random:
                return self._random_seeds(n_random)
            seeds = [self._generic_seed()]
        if self.dim == 1:
            arr = np.atleast_1d(np.asarray(seeds))
            if self.integer_state:
                return (arr.astype(np.int64),)
            return (arr.astype(complex) if self.complex_state else arr.astype(float),)
        if np.iscomplexobj(np.asarray(seeds)) and self.dim == 2:  # points of the plane as x + iy
            z = np.atleast_1d(np.asarray(seeds))
            return (z.real.astype(float).copy(), z.imag.astype(float).copy())
        arr = np.asarray(seeds, float)
        if arr.size == 0:
            return tuple(np.zeros(0) for _ in range(self.dim))
        arr = np.atleast_2d(arr)
        if arr.shape[-1] != self.dim:
            raise ValueError(f"seeds must have {self.dim} coordinates ({', '.join(self.state_names)})")
        return tuple(arr[:, j].copy() for j in range(self.dim))

    def _generic_seed(self):
        if isinstance(self.on, Plane):
            x, y = self.on.generic_point()
            return complex(x, y) if self.complex_state else (x, y) + (0.0,) * (self.dim - 2)
        if isinstance(self.on, (Interval, Integers)):
            return self.on.generic_point()
        return 0.1234 if self.dim == 1 else (0.1234,) * self.dim

    def _random_seeds(self, n: int) -> tuple:
        if isinstance(self.on, Plane):
            x, y = self.on.sample(n)
            if self.complex_state:
                return (x + 1j * y,)
            return (x, y) + tuple(np.zeros(n) for _ in range(self.dim - 2))
        if isinstance(self.on, (Interval, Integers)):
            return (self.on.sample(n),)
        rng = np.random.default_rng(0)
        return tuple(rng.uniform(-1, 1, n) for _ in range(self.dim))

    def batch(self, seeds_state: tuple) -> tuple[tuple, dict, int, int]:
        """Flatten (swept parameter values) x (seeds): index = m * K + k."""
        vals = self.values()
        K = len(seeds_state[0])
        M = 1
        for name in self._swept:
            M = len(vals[name])
        state = tuple(np.tile(s, M) for s in seeds_state)
        for name in self._swept:
            vals[name] = np.repeat(vals[name], K)
        return state, vals, M, K

    # -- dynamics --------------------------------------------------------------------
    def advance(self, state: tuple, values: dict, n: int) -> tuple:
        """One step: T(state) or one RK4 step of length dt."""
        if not self.flow:
            out = self._call(state, values, n)
            return _as_integers(out, self.fn) if self.integer_state else out
        dt, t = self.dt, n * self.dt
        k1 = self._call(state, values, t)
        k2 = self._call(tuple(s + 0.5 * dt * k for s, k in zip(state, k1)), values, t + 0.5 * dt)
        k3 = self._call(tuple(s + 0.5 * dt * k for s, k in zip(state, k2)), values, t + 0.5 * dt)
        k4 = self._call(tuple(s + dt * k for s, k in zip(state, k3)), values, t + dt)
        return tuple(s + dt / 6 * (a + 2 * b + 2 * c + d) for s, a, b, c, d in zip(state, k1, k2, k3, k4))

    def run(self, state: tuple, values: dict, steps: int, record: int = 0, start: int = 0):
        """Advance; return (final state, last ``record`` states as (record, dim, N) or None)."""
        rec = []
        with np.errstate(all="ignore"):
            for n in range(start, start + steps):
                state = self.advance(state, values, n)
                if record and n >= start + steps - record:
                    rec.append(np.stack(state))
        return state, (np.stack(rec) if rec else None)

    def orbits(self, seeds=None, steps=None) -> np.ndarray:
        """Orbits of the seeds: array (steps + 1, dim, K)."""
        st = self.seed_state(seeds)
        steps = steps or self._default_steps()
        vals = self.values()
        out = [np.stack(st)]
        with np.errstate(all="ignore"):
            for n in range(steps):
                st = self.advance(st, vals, n)
                out.append(np.stack(st))
        return np.stack(out)

    def _default_steps(self) -> int:
        if self.steps:
            return int(self.steps)
        if self.flow:
            return 3000
        return 2000 if self.dim >= 2 or self.complex_state else 200

    def fate(self, extent, size, steps=None, R: float = 1e6, tol: float = 1e-7) -> dict:
        """Per-pixel fate on the plane: escape time, attractor label, convergence speed."""
        w, h = size
        X, Y = Plane(*extent).grid(w, h)
        if self.start is not None:
            state = self._start_value(X, Y)[1]
        else:
            state = (X.ravel() + 1j * Y.ravel(),) if self.complex_state else (X.ravel(), Y.ravel())
        res = escape_and_convergence(self, state, self.values(), steps or (self.steps or 160), R, tol)
        if self.start is not None:  # attractors are told apart by the state, not by the point of the plane
            fin = [f[res["converged_at"] >= 0] for f in res["final"]]
            scale = max((float(np.nanmax(np.abs(f))) for f in fin if f.size), default=1.0) or 1.0
        else:
            scale = max(extent[1] - extent[0], extent[3] - extent[2])
        labels = cluster_attractors(res["final"], res["converged_at"], scale)
        return {"escape": res["escape"].reshape(h, w), "label": labels.reshape(h, w),
                "speed": res["converged_at"].reshape(h, w), "size": res["size"].reshape(h, w),
                "final": [f.reshape(h, w) for f in res["final"]]}

    def data(self, size=(256, 256)) -> dict:
        kind = self.render_kind()
        if kind == "fate":
            return self.fate(self.on.extent, size)
        if kind == "cycles":
            return self.cycles()
        return {"orbits": self.orbits()}

    def cycles(self, steps=None, R: float = 1e12) -> dict:
        """Fate of every integer of the domain: steps to reach a cycle, the cycle, its period.

        ``transient`` is NaN for orbits that escape (|n| > R) or find no cycle within ``steps``;
        ``cycle`` is the smallest element of the cycle reached (``escaped`` marks the others).
        """
        return CACHE.get(fingerprint("cycles", self, steps, R), lambda: integer_cycles(
            self, self.on.grid(), steps or (self.steps or 1000), R))

    # -- rendering -------------------------------------------------------------------
    def render_kind(self) -> str:
        if self.integer_state and not self.flow and self.dim == 1 and self.seeds is None:
            return "cycles"
        if self.flow:
            return "series" if self.dim == 1 else "flow"
        if isinstance(self.on, Plane) and self.seeds is None and (
                self.start is not None or self.complex_state or self.dim == 2):
            return "fate"
        if self.dim == 1 and not self.complex_state:
            return "series" if self.uses_index else "cobweb"
        return "orbits"

    def home(self):
        if self.render_kind() in ("fate", "flow", "orbits") and isinstance(self.on, Plane):
            return self.on.extent
        return None

    def default_size(self):
        return PLANE_SIZE if self.render_kind() in ("fate", "flow", "orbits") else GRAPH_SIZE

    def render(self, extent=None, size=None, quality=1.0) -> Layers:
        size = size or self.default_size()
        kind = self.render_kind()
        names = ("Re z", "Im z") if self.complex_state else tuple(self.state_names[:2])
        if self.start is not None:  # the plane is the plane of the start function's variables
            names = ("Re " + self._start_coords[0], "Im " + self._start_coords[0]) if len(self._start_coords) == 1 \
                else self._start_coords
        if kind == "fate":
            extent = tuple(extent or self.on.extent)
            w, h = _scaled(size, quality)
            rgba = CACHE.get(fingerprint("fate", col.current(), self, extent, w, h),
                             lambda: col.fate(**{k: v for k, v in self.fate(extent, (w, h)).items()
                                                 # sizes shade undecided points only when the state is not the point
                                                 if k != "final" and (k != "size" or self.start is not None)}))
            return Layers(extent, [Raster(rgba, extent)], xlabel=names[0], ylabel=names[1])
        if kind == "flow":
            orb = CACHE.get(fingerprint("orbits", self), self.orbits) if self.seeds is not None else None
            if extent is None:
                extent = self.on.extent if isinstance(self.on, Plane) else geo.bbox(orb[:, :2].transpose(0, 2, 1).reshape(-1, 2), True)
            extent = tuple(extent)
            layers = []
            if self.dim == 2:
                lines, arrows = geo.streamlines(lambda x, y: self._call((x, y), self.values(), 0.0), extent,
                                                density=max(10, int(22 * quality)), alpha=120)
                layers += [lines, arrows]
            if orb is not None:
                layers += geo.trajectories(orb)
            return Layers(extent, layers, xlabel=names[0], ylabel=names[1])
        if kind == "orbits":
            orb = CACHE.get(fingerprint("orbits", self), self.orbits)
            xy = _xy(orb, self.complex_state)  # (steps+1, K, 2)
            if extent is None:
                extent = self.on.extent if isinstance(self.on, Plane) else geo.bbox(xy.reshape(-1, 2), True)
            K = xy.shape[1]
            colours = np.repeat(col.categorical(np.arange(K))[None], xy.shape[0], 0).reshape(-1, 3)
            rgba = np.concatenate([colours, np.full((len(colours), 1), 255, np.uint8)], 1)
            layers, size = [], 1.6
            if K <= 8 and _settles(xy):  # an orbit that ends on a few points: show the way there, and the points
                cat = col.categorical(np.arange(K))
                path = np.concatenate([cat, np.full((K, 1), 110, np.uint8)], 1)
                layers.append(Lines.join([xy[:, k] for k in range(K)], colors=path, width=1.0))
                size = 5.0
            layers.append(Points(xy.reshape(-1, 2), colors=rgba, size=size))
            return Layers(tuple(extent), layers, xlabel=names[0], ylabel=names[1])
        if kind == "cycles":
            return self._render_cycles(extent)
        if kind == "cobweb":
            return self._render_cobweb(extent)
        return self._render_series(extent)

    def _render_cycles(self, extent) -> Layers:
        c = self.cycles()
        n, mu, rep = c["n"].astype(float), c["transient"], c["cycle"]
        reps = np.unique(rep[np.isfinite(mu)])
        order = reps[np.argsort(np.abs(reps), kind="stable")]  # the cycle nearest 0 gets the first colour
        rank = {int(r): i for i, r in enumerate(order)}
        rgb = np.empty((len(n), 4), np.uint8)
        rgb[:, 3] = 255
        ok = np.isfinite(mu)
        idx = np.array([rank.get(int(r), 0) for r in rep[ok]], np.int64)
        rgb[ok, :3] = col.categorical(idx)
        rgb[~ok, :3] = (40, 40, 40)
        top = float(np.nanmax(mu)) if ok.any() else 1.0
        y = np.where(ok, mu, np.where(np.isfinite(c["escape"]), c["escape"], top * 1.04))
        if extent is None:
            extent = (n[0] - 0.5, n[-1] + 0.5, -0.04 * max(top, 1), max(top, 1) * 1.08)
        cyc = ", ".join(f"{int(r)}" + (f" (period {c['periods'][int(r)]})" if int(r) in c["periods"] else "")
                        for r in order[:5])
        title = f"cycles: {cyc}" + (" …" if len(order) > 5 else "")
        if (~ok).any():
            title += f" · {int((~ok).sum())} escape or undecided (dark)"
        return Layers(tuple(extent), [Points(np.stack([n, y], -1), colors=rgb, size=2.2)], aspect="auto",
                      xlabel=self.state_names[0], ylabel="steps to a cycle", title=title)

    def _render_cobweb(self, extent) -> Layers:
        dom = self.on if isinstance(self.on, Interval) else None
        vals = self.values()
        orb = self.orbits(steps=min(self._default_steps(), 300))[:, 0, :]  # (steps+1, K)
        if dom is None:
            a, b = col.robust_range(orb, 0, 100)
            pad = 0.1 * (b - a)
            dom = Interval(a - pad, b + pad)
        lo, hi = (extent[0], extent[1]) if extent else dom.extent
        layers = [Lines(np.array([[lo, lo], [hi, hi]]), color="#999999", width=1.0)]
        if self.integer_state:  # a map of the integers is defined only there: its graph is a set of points
            step = max(1, int((hi - lo) // 3000)) | 1  # odd, so that both parities are sampled
            x = np.arange(np.ceil(lo), np.floor(hi) + 1, step).astype(np.int64)
            with np.errstate(all="ignore"):
                y = np.asarray(self._call((x,), vals, 0)[0], float)
            layers.append(Points(np.stack([x.astype(float), y], -1), size=2.0))
        else:
            x = np.linspace(lo, hi, 800)
            with np.errstate(all="ignore"):
                y = np.asarray(self._call((x,), vals, 0)[0], float)
            layers.append(Lines(np.stack([x, y], -1), color=col.hexa(col.ink("#2a4d8f")), width=1.8))
        for k in range(orb.shape[1]):
            o = orb[:, k]
            # standard cobweb: (x0, x0) -> (x0, x1) -> (x1, x1) -> (x1, x2) ...
            pts = [(o[0], o[0])]
            for i in range(len(o) - 1):
                pts += [(o[i], o[i + 1]), (o[i + 1], o[i + 1])]
            layers.append(Lines(np.array(pts), color=col.hexa(col.ink("#c0392b", 1)), width=0.9, alpha=0.7))
        ext = tuple(extent) if extent else (lo, hi, lo, hi)
        v = self.state_names[0]
        return Layers(ext, layers, aspect="equal", xlabel=v, ylabel=f"T({v})")

    def _render_series(self, extent) -> Layers:
        orb = self.orbits()[:, 0, :]
        n = np.arange(orb.shape[0]) * (self.dt if self.flow else 1)
        if extent is None:
            a, b = col.robust_range(orb, 0, 100)
            pad = 0.08 * (b - a)
            extent = (n[0], n[-1], a - pad, b + pad)
        layers = [Lines(np.stack([n, orb[:, k]], -1), color=col.hexa(col.categorical(k)), width=1.1)
                  for k in range(orb.shape[1])]
        if not self.flow:
            layers += [Points(np.stack([n, orb[:, k]], -1), size=2.0) for k in range(orb.shape[1])]
        return Layers(tuple(extent), layers, aspect="auto", xlabel="t" if self.flow else "n",
                      ylabel=self.state_names[0])


def _as_integers(out: tuple, fn) -> tuple:
    res = []
    for o in out:
        if not np.issubdtype(o.dtype, np.integer):
            r = np.rint(o)
            ok = np.isfinite(o)
            if not np.all(r[ok] == o[ok]):
                raise TypeError(f"{_name(fn)}: a map on mi.integers must return integers (use // for division)")
            o = np.where(ok, r, 0).astype(np.int64)
        res.append(o)
    return tuple(res)


def _settles(xy: np.ndarray, most: int = 64) -> bool:
    """Every orbit visits at most ``most`` distinct points in its second half (a cycle, not chaos)."""
    tail = xy[xy.shape[0] // 2:]
    if not np.isfinite(tail).all():
        return False
    span = max(float(np.ptp(tail[..., 0])), float(np.ptp(tail[..., 1])), 1e-12)
    for k in range(xy.shape[1]):
        if len(np.unique(np.round(tail[:, k] / span, 6), axis=0)) > most:
            return False
    return True


def _xy(orb: np.ndarray, complex_state: bool) -> np.ndarray:
    """(steps, dim, K) -> (steps, K, 2) planar coordinates."""
    if complex_state:
        z = orb[:, 0, :]
        return np.stack([z.real, z.imag], -1).astype(float)
    return np.stack([orb[:, 0, :], orb[:, 1, :]], -1).astype(float)


def make_iterate(T, /, on=None, seeds=None, steps=None, flow=None, dt=0.01, start=None, **params) -> Iterate:
    """Iterative mode.

    ``mi.iterate(lambda z, c: z**2 + c, c=c, on=mi.plane(-2, 2))`` — fate of every
    point of the plane (escape times, basins). Pass ``seeds=`` for orbits.
    Passing a vector field made with ``mi.map`` gives its continuous flow;
    ``flow=True`` does the same for a plain function. A definition with an
    argument named ``n`` (``t`` for flows) receives the step index (time).

    ``start=`` gives the initial state at each point of the plane, when the state is not the point
    itself: ``start=lambda s, t: [[s, t], [t, 1]]`` starts from a matrix, and the definition then
    receives it as a matrix (``lambda X, A: (X + A @ np.linalg.inv(X)) / 2``). Points where the map
    is undefined (a singular matrix) stop; with ``start=``, points that neither escape nor converge
    are shaded by the size of their state (dark: small).

    ``T`` may also be a SymPy formula: ``mi.iterate(z**2 + c, on=mi.plane(-2, 2))``, a tuple for a state
    of several variables (``(1 - a*x**2 + y, 3*x/10)``), and ``z - f / f.diff(z)`` for Newton's method.
    ``start=`` may be a SymPy matrix of the coordinates (``sp.Matrix([[s, t], [t, 1]])``).
    """
    T, params = adapt(T, params, index="t" if flow else "n")
    if is_symbolic(start):  # start=sp.Matrix([[s, t], [t, 1]]): the state at each point (s, t) of the plane
        start, controls = definition(start, matrix=True)
        params = {**controls, **params}
    try:
        return Iterate(T, on=on, seeds=seeds, steps=steps, flow=flow, dt=dt, start=start, **params)
    except TypeError as e:
        raise explain(T, e) from None


# =================================================================================
# Shared numerics
# =================================================================================


def _norm(state: tuple) -> np.ndarray:
    if len(state) == 1:
        return np.abs(state[0])
    return np.sqrt(sum(np.abs(s) ** 2 for s in state))


def _advance_where_defined(obj, s: list, v: dict, swept: list, n: int) -> tuple[tuple, np.ndarray]:
    """One step when it raises a linear-algebra error for some points (inv of a singular matrix):
    bisect the batch to find them. Returns (new state, with NaN where undefined; mask of those points)."""
    N = s[0].size
    bad = np.zeros(N, bool)
    out = [np.full(N, np.nan, dtype=np.result_type(a.dtype, float)) for a in s]

    def step(idx: np.ndarray) -> None:
        sub = {k: (v[k][idx] if k in swept else v[k]) for k in v}
        try:
            res = obj.advance(tuple(a[idx] for a in s), sub, n)
        except np.linalg.LinAlgError:
            if idx.size == 1:
                bad[idx] = True
                return
            step(idx[: idx.size // 2])
            step(idx[idx.size // 2:])
            return
        for j, r in enumerate(res):
            if out[j].dtype != np.result_type(out[j].dtype, r.dtype):
                out[j] = out[j].astype(np.result_type(out[j].dtype, r.dtype))
            out[j][idx] = r

    step(np.arange(N))
    return tuple(out), bad


def escape_and_convergence(obj: Iterate, state: tuple, values: dict, steps: int, R: float, tol: float) -> dict:
    """Iterate until each seed escapes (|x| > R) or converges; compact arrays as seeds finish."""
    N = state[0].size
    ids = np.arange(N)
    escape = np.full(N, np.nan)
    conv = np.full(N, -1, np.int32)
    final = [np.full(N, np.nan, dtype=np.result_type(s.dtype, float)) for s in state]
    s = list(state)
    v = dict(values)
    swept = [k for k in obj._swept]
    logR = np.log(R)
    size = np.full(N, np.nan)
    with np.errstate(all="ignore"):
        for n in range(steps):
            try:
                new = obj.advance(tuple(s), v, n)
            except np.linalg.LinAlgError:
                new, bad = _advance_where_defined(obj, s, v, swept, n)
                escape[ids[bad]] = n  # the map is undefined there (a singular matrix): the point stops
                ids = ids[~bad]
                s = [a[~bad] for a in s]
                new = tuple(a[~bad] for a in new)
                for k in swept:
                    v[k] = v[k][~bad]
                if ids.size == 0:
                    break
            nrm = _norm(new)
            d = _norm(tuple(a - b for a, b in zip(new, s)))
            e = ~(nrm < R)
            c = ~e & (d <= tol * (1 + nrm))
            if e.any():
                x = nrm[e]
                # the smooth time assumes growth like z^2; a map that grows much faster would give large negative
                # times, so it stays within one step of n, and an overflow counts as the fastest growth
                t = np.where(np.isfinite(x), n + 1 - np.log2(np.maximum(np.log(x) / logR, 1e-12)), -np.inf)
                escape[ids[e]] = np.maximum(t, max(n - 1, 0))
            if c.any():
                conv[ids[c]] = n
                for j in range(len(final)):
                    final[j][ids[c]] = new[j][c]
            keep = ~(e | c)
            if keep.all():
                s = list(new)
                continue
            ids = ids[keep]
            s = [a[keep] for a in new]
            for k in swept:
                v[k] = v[k][keep]
            if ids.size == 0:
                break
        if ids.size:  # neither escaped nor converged: how large the state has become
            size[ids] = np.log(np.maximum(_norm(tuple(s)), 1e-300))
    return {"escape": escape, "converged_at": conv, "final": final, "size": size}


def integer_cycles(obj: Iterate, seeds: np.ndarray, steps: int, R: float, budget: int = 20_000_000) -> dict:
    """Exact cycle detection for maps on the integers, vectorised over chunks of seeds
    (the orbits of a chunk, (steps + 1) x chunk integers, stay within ``budget``)."""
    chunk = max(1, budget // (steps + 1))
    if len(seeds) > chunk:
        parts = [_integer_cycles(obj, seeds[i:i + chunk], steps, R) for i in range(0, len(seeds), chunk)]
        out = {k: np.concatenate([p[k] for p in parts]) for k in ("n", "transient", "cycle", "period", "escape")}
        out["periods"] = {}
        for p in parts:
            for r, q in p["periods"].items():
                out["periods"].setdefault(r, q)
        return out
    return _integer_cycles(obj, seeds, steps, R)


def _integer_cycles(obj: Iterate, seeds: np.ndarray, steps: int, R: float) -> dict:
    vals = obj.values()
    N = len(seeds)
    orb = np.empty((steps + 1, N), np.int64)
    x = seeds.astype(np.int64)
    orb[0] = x
    in_floats = True

    def _overflows(x, n):
        """Where a step leaves the 64-bit integers (they wrap around: 2^64 becomes 0): the same step in floats."""
        nonlocal in_floats
        if in_floats:
            try:
                return np.abs(np.asarray(obj._call((x.astype(float),), vals, n)[0], float)) >= 2.0**63
            except Exception:  # a definition for integers only (bits, indices)
                in_floats = False
        return np.zeros(N, bool)

    escape = np.full(N, np.nan)
    gone = np.zeros(N, bool)
    with np.errstate(all="ignore"):
        for n in range(steps):
            new = obj.advance((x,), vals, n)[0]
            out = ~gone & (~(np.abs(new.astype(float)) <= R) | _overflows(x, n))
            escape[out] = n + 1
            gone |= out
            x = np.where(gone, x, new)
            orb[n + 1] = np.where(gone, -(n + 1), x)  # escaped orbits never repeat
    last = orb[-1]
    eq = orb[:-1] == last  # (steps, N): earlier visits of the final value
    seen = eq.any(axis=0) & ~gone
    j = steps - 1 - np.argmax(eq[::-1], axis=0)  # last earlier visit
    period = np.where(seen, steps - j, 0)
    t = np.arange(steps + 1)[:, None]
    shifted = np.take_along_axis(orb, np.minimum(t + period[None, :], steps), axis=0)
    same = (orb == shifted) & (t + period[None, :] <= steps)
    mu = np.where(seen, np.argmax(same, axis=0), -1)
    inside = (t >= mu[None, :]) & (t < (mu + period)[None, :])
    rep = np.where(inside, orb, np.iinfo(np.int64).max).min(axis=0)
    transient = np.where(seen, mu, np.nan).astype(float)
    periods = {}
    for r, p in zip(rep[seen], period[seen]):
        periods.setdefault(int(r), int(p))
    return {"n": seeds, "transient": transient, "cycle": np.where(seen, rep, 0), "period": period,
            "escape": escape, "periods": periods}


def cluster_attractors(final: list[np.ndarray], conv: np.ndarray, scale: float, max_n: int = 24) -> np.ndarray:
    """Label converged seeds by the fixed point they reached; labels ordered by position."""
    labels = np.full(conv.shape, -1, np.int32)
    ok = conv >= 0
    if not ok.any():
        return labels
    cols = []
    for f in final:
        cols += [f[ok].real, f[ok].imag] if np.iscomplexobj(f) else [f[ok]]
    pts = np.stack(cols, -1)
    thr = 1e-2 * scale
    n = len(pts)
    assign = np.full(n, -1, np.int32)
    free = np.ones(n, bool)
    centres: list[np.ndarray] = []
    while len(centres) < max_n:  # greedy: one O(n) pass per attractor, and there are few
        idx = np.flatnonzero(free)
        if idx.size == 0:
            break
        c = pts[idx[0]]
        near = free & (np.max(np.abs(pts - c), axis=1) < thr)
        assign[near] = len(centres)
        centres.append(c)
        free &= ~near
    if not centres:
        return labels
    order = np.lexsort(np.array(centres).T[::-1])  # colours follow position, so they stay put while dragging
    rank = np.empty(len(centres), np.int32)
    rank[order] = np.arange(len(centres))
    labels[ok] = np.where(assign >= 0, rank[np.maximum(assign, 0)], -1)
    return labels
