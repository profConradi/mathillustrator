"""Generative mode: ``mi.generate(generators, start=..., depth=..., **params)``.

What the generators are decides the kind of object:

- **maps** -- a list of functions of the state, an array of affine maps of the plane
  (shape (k, 2, 3)), an array of Möbius transformations (complex, shape (k, 2, 2)),
  or a function of the parameters returning such an array. Without ``depth``, the
  object is the limit set / attractor (random words, drawn as a density); with
  ``depth``, the images of ``start`` under every word of length <= depth.
  Möbius generators generate a group (inverses are added); the others a semigroup.
- **rewriting rules** -- a dict ``{"F": "F+F-F"}`` or a string ``"F -> F+F-F; X -> ..."``,
  applied ``depth`` times to ``start``; the word is drawn by a turtle
  (``F``/``G`` draw, ``f`` moves, ``+``/``-`` turn by ``angle`` degrees, ``[``/``]`` push and pop).
- **a local rule** -- a function of the neighbourhood ``(l, c, r)`` (any odd width): a
  cellular automaton, started from ``start`` (default: one live cell) for ``depth``
  generations and drawn as a space-time diagram.

``rules``, ``start``, ``depth`` and the generators themselves may be ``mi.param``
controls like any other parameter.
"""

from __future__ import annotations

import inspect
import re
from typing import Any, Callable

import numpy as np

from . import _colour as col
from . import _geometry as geo
from ._domain import Plane, plane
from ._fingerprint import CACHE, fingerprint
from ._layers import Layers, Lines, Points, Raster
from ._objects import MathObject, _name, _scaled, call_in_order, resolve
from ._params import Param

MAX_IMAGES = 250_000
MAX_WORD = 3_000_000
MAX_LENGTH = 200  # letters of a reduced word


def _positional(fn) -> list[str]:
    sig = inspect.signature(fn)
    return [p.name for p in sig.parameters.values()
            if p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD) and p.default is p.empty]


def _accepts(fn) -> set[str] | None:
    sig = inspect.signature(fn)
    if any(p.kind is p.VAR_KEYWORD for p in sig.parameters.values()):
        return None
    return set(sig.parameters)


def call_with(fn: Callable, state: tuple, values: dict):
    """Call fn(*state, **the parameters it declares)."""
    acc = _accepts(fn)
    kw = values if acc is None else {k: v for k, v in values.items() if k in acc}
    return call_in_order(fn, [n for n in _positional(fn) if n not in kw], state, kw)


def broadcast_nested(x) -> np.ndarray:
    """Nested lists of scalars and equal-length arrays -> one array, with the arrays' axis first.

    ``[[1, 2], [0, mu]]`` with ``mu`` of shape (M,) gives shape (M, 2, 2).
    """
    if isinstance(x, np.ndarray):
        return x
    leaves: list = []

    def walk(v):
        if isinstance(v, (list, tuple)):
            return [walk(u) for u in v]
        leaves.append(np.asarray(v))
        return len(leaves) - 1

    tree = walk(x)
    shape = np.broadcast_shapes(*(a.shape for a in leaves)) if leaves else ()
    leaves = [np.broadcast_to(a, shape) for a in leaves]
    ax = len(shape)

    def build(t):
        return np.stack([build(u) for u in t], axis=ax) if isinstance(t, list) else leaves[t]

    return build(tree)


def parse_rules(rules) -> dict[str, str]:
    if isinstance(rules, dict):
        return {str(k): str(v) for k, v in rules.items()}
    out = {}
    for part in re.split(r"[;,\n]", str(rules)):
        part = part.strip()
        if not part:
            continue
        m = re.fullmatch(r"(\S)\s*(?:->|→|=|:)\s*(\S*)", part)
        if m is None:
            raise ValueError(f"cannot read the rule {part!r}; write it as 'F -> F+F-F'")
        out[m.group(1)] = m.group(2)
    return out


class Generate(MathObject):
    """Generative mode: maps (IFS, groups), rewriting rules (L-systems) or a local rule (automata)."""

    mode = "generate"

    def __init__(self, generators, /, start=None, depth=None, on=None, **params):
        self.on = on
        self._swept = frozenset()
        self.uses_index = False
        self.params = dict(params)
        g = generators
        gv = resolve(g)
        if isinstance(gv, (str, dict)):
            self.kind = "rewrite"
            self.params["rules"] = g
            self.params["start"] = start if start is not None else (next(iter(parse_rules(gv)), "F"))
            self.params["depth"] = depth if depth is not None else 4
            self.params.setdefault("angle", 90.0)
            self.fn = None
            self.state_names = []
        elif callable(gv) and not isinstance(gv, (list, tuple, np.ndarray)) and [
                n for n in _positional(gv) if n not in params]:
            self.kind = "cells"
            self.fn = gv
            self.state_names = [n for n in _positional(gv) if n not in params]
            if len(self.state_names) % 2 == 0:
                raise TypeError(f"{_name(gv)}: a local rule takes an odd number of cells, e.g. (l, c, r)")
            self.params["depth"] = depth if depth is not None else 100
            if start is not None:
                self.params["start"] = start
        else:
            self.kind = "maps"
            self.fn = None
            self._maps = None
            if isinstance(gv, list) and gv and all(callable(f) for f in gv):
                self._maps = list(gv)  # functions of the state
            elif callable(gv) and not isinstance(gv, np.ndarray):
                self.fn = gv  # a function of the parameters returning the matrices
            else:
                self.params["generators"] = g  # an array of matrices (possibly a control)
            if start is not None:
                self.params["start"] = start
            if depth is not None:
                self.params["depth"] = depth
            if self.on is None:
                self.on = plane(-2, 2)
            self.state_names = self._map_state_names()
        for k, v in self.params.items():
            if isinstance(v, Param) and not v.widget.label:
                v.widget.label = k

    # -- maps: generators --------------------------------------------------------------
    def _map_state_names(self) -> list[str]:
        if self._maps is not None:
            names = [n for n in _positional(self._maps[0]) if n not in self.params]
            if len(names) not in (1, 2):
                raise TypeError("generators act on z (complex) or on (x, y)")
            return names
        G = self.generator_array()
        return ["z"] if G.dtype.kind == "c" else ["x", "y"]

    def generator_array(self) -> np.ndarray:
        """Matrices of the generators: (k, 2, 3) affine or (k, 2, 2) Möbius, with a leading
        axis (M, ...) when a parameter is swept."""
        if self.fn is not None:
            vals = {k: v for k, v in self.values().items() if k not in ("start", "depth")}
            G = broadcast_nested(call_with(self.fn, (), vals))
        else:
            G = np.asarray(self.values()["generators"])
        if np.iscomplexobj(G) or (G.ndim >= 2 and G.shape[-2:] == (2, 2)):
            G = G.astype(complex)
            if G.shape[-2:] != (2, 2):
                raise ValueError("Möbius generators are 2x2 complex matrices")
        elif G.shape[-2:] != (2, 3):
            raise ValueError("affine generators are 2x3 matrices [[a, b, e], [c, d, f]]")
        return G

    def generators(self) -> np.ndarray:
        """(M, k, 2, 2|3): the generator matrices for each swept parameter value (M = 1 if none)."""
        G = self.generator_array()
        return G if G.ndim == 4 else G[None]

    @property
    def is_group(self) -> bool:
        return self._maps is None and self.generator_array().dtype.kind == "c"

    def _ops(self) -> tuple[list[Callable], np.ndarray | None]:
        """Point maps acting on state tuples, and their probabilities (None: uniform)."""
        vals = self.values()
        if self._maps is not None:
            pv = {k: v for k, v in vals.items() if k not in ("start", "depth")}
            return [lambda st, f=f: _as_tuple(call_with(f, st, pv), st) for f in self._maps], None
        G = self.generator_array()
        if G.ndim != 3:
            raise ValueError("render one parameter value at a time")
        if G.dtype.kind == "c":  # Möbius in homogeneous coordinates (z1, z2), plus inverses
            mats = list(G) + [np.array([[m[1, 1], -m[0, 1]], [-m[1, 0], m[0, 0]]]) for m in G]
            return [lambda st, m=m: _mobius(m, st) for m in mats], None
        dets = np.abs(G[:, 0, 0] * G[:, 1, 1] - G[:, 0, 1] * G[:, 1, 0])
        p = np.maximum(dets, 0.02 * max(dets.max(), 1e-9))
        return [lambda st, a=a: (a[0, 0] * st[0] + a[0, 1] * st[1] + a[0, 2], a[1, 0] * st[0] + a[1, 1] * st[1] + a[1, 2])
                for a in G], p / p.sum()

    # -- maps: computation -------------------------------------------------------------------
    def _start_points(self) -> np.ndarray:
        """Start set as complex numbers (x + iy)."""
        s = resolve(self.params.get("start"))
        if callable(s):
            s = call_with(s, (), self.values())
        if s is None:
            x, y = (self.on if isinstance(self.on, Plane) else plane(-2, 2)).generic_point()
            return np.array([complex(x, y)])
        a = np.asarray(s)
        if not np.iscomplexobj(a) and a.ndim == 2 and a.shape[-1] == 2:
            a = a[:, 0] + 1j * a[:, 1]
        return np.atleast_1d(a).astype(complex)

    def _to_state(self, z: np.ndarray) -> tuple:
        if self.is_group:
            return (z.astype(complex), np.ones_like(z, complex))
        if len(self.state_names) == 1:
            return (z,)
        return (z.real.copy(), z.imag.copy())

    def _from_state(self, st: tuple) -> np.ndarray:
        if self.is_group:
            with np.errstate(all="ignore"):
                return st[0] / st[1]
        if len(st) == 1:
            return np.asarray(st[0], complex)
        return np.asarray(st[0], float) + 1j * np.asarray(st[1], float)

    def limit_points(self, walkers=40_000, warmup=24, record=30, seed=0) -> tuple[np.ndarray, np.ndarray]:
        """Points of the attractor / limit set; returns (points, outermost generator).

        Groups: images of the start point under *every* reduced word of the largest length
        that fits a budget (random words would follow the harmonic measure, which piles up
        at parabolic cusps). Semigroups: random words (the chaos game).
        """
        if self.is_group:
            return CACHE.get(fingerprint("limit-group", self), self._group_points)

        def compute():
            ops, prob = self._ops()
            k = len(ops)
            rng = np.random.default_rng(seed)
            z0 = self._start_points()
            st = self._to_state(np.resize(z0, walkers))
            pts, which = [], []
            for n in range(warmup + record):
                j = rng.choice(k, walkers, p=prob) if prob is not None else rng.integers(0, k, walkers)
                new = [np.empty_like(s) for s in st]
                with np.errstate(all="ignore"):
                    for i in range(k):
                        m = j == i
                        if m.any():
                            out = ops[i](tuple(s[m] for s in st))
                            for a, b in zip(new, out):
                                a[m] = b
                st = tuple(new)
                if n >= warmup:
                    pts.append(self._from_state(st))
                    which.append(j)
            z = np.concatenate(pts)
            w = np.concatenate(which)
            ok = np.isfinite(z)
            return z[ok], w[ok]

        return CACHE.get(fingerprint("limit", self, walkers, warmup, record, seed), compute)

    def _group_points(self, budget: int = 400_000, keep: int = 3) -> tuple[np.ndarray, np.ndarray]:
        ops, _ = self._ops()
        k = len(ops)
        half = k // 2
        z0 = self._start_points()[:1]
        st = self._to_state(z0)
        last = np.array([-1])
        pts, which = [], []
        n, L = 1, 0
        while True:
            nxt = n * (k - 1) if L else k
            if nxt > budget or L >= MAX_LENGTH:  # one generator has two reduced words of each length: no budget ends them
                break
            n, L = nxt, L + 1
        for d in range(L):
            new0, new1, lab = [], [], []
            for i, op in enumerate(ops):
                m = last != (i + half) % k  # reduced words only
                if not m.any():
                    continue
                with np.errstate(all="ignore"):
                    a, b = op((st[0][m], st[1][m]))
                    s = np.maximum(np.abs(a), np.abs(b))
                    s = np.where(s > 0, s, 1)
                new0.append(a / s)
                new1.append(b / s)
                lab.append(np.full(int(m.sum()), i))
            st = (np.concatenate(new0), np.concatenate(new1))
            last = np.concatenate(lab)
            if d >= L - keep:
                pts.append(self._from_state(st))
                which.append(last % half)
        z = np.concatenate(pts)
        w = np.concatenate(which)
        ok = np.isfinite(z)
        return z[ok], w[ok]

    def images(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Images of the start set under every word of length <= depth, without repeats.

        Returns (images (n, P) complex, word length (n,), outermost generator (n,)).
        """

        def compute():
            depth = int(resolve(self.params["depth"]))
            ops, _ = self._ops()
            S = self._start_points()
            P = S.size
            imgs, level, first = [S[None]], [0], [-1]
            seen = _keys(S[None])
            frontier = S[None]
            total = 1
            for d in range(1, depth + 1):
                new, gen = [], []
                for i, op in enumerate(ops):
                    with np.errstate(all="ignore"):
                        st = op(self._to_state(frontier.ravel()))
                        if self.is_group:
                            s = np.maximum(np.abs(st[0]), np.abs(st[1]))
                            st = (st[0] / s, st[1] / s)
                    new.append(self._from_state(st).reshape(-1, P))
                    gen.append(np.full(len(frontier), i))
                new = np.concatenate(new)
                gen = np.concatenate(gen)
                ok = np.all(np.isfinite(new), axis=1)
                new, gen = new[ok], gen[ok]
                keys = _keys(new)
                keys, idx = np.unique(keys, return_index=True)
                fresh = ~np.isin(keys, seen)
                idx = idx[fresh]
                if idx.size == 0:
                    break
                frontier = new[idx]
                seen = np.concatenate([seen, keys[fresh]])
                imgs.append(frontier)
                level += [d] * len(idx)
                first += list(gen[idx])
                total += len(idx)
                if total > MAX_IMAGES:  # stop here: the picture is complete up to this depth
                    break
            return np.concatenate(imgs), np.array(level), np.array(first)

        return CACHE.get(fingerprint("images", self), compute)

    def _involutions(self) -> bool:
        ops, _ = self._ops()
        z = np.array([0.1234 + 0.0567j, -0.21 + 0.33j])
        st = self._to_state(z)
        with np.errstate(all="ignore"):
            return all(np.allclose(self._from_state(op(op(st))), z, atol=1e-8) for op in ops)

    # -- rewriting ---------------------------------------------------------------------------
    def word(self) -> str:
        def compute():
            rules = parse_rules(resolve(self.params["rules"]))
            w = str(resolve(self.params["start"]))
            for _ in range(int(resolve(self.params["depth"]))):
                w = "".join(rules.get(ch, ch) for ch in w)
                if len(w) > MAX_WORD:
                    raise ValueError(f"the word is longer than {MAX_WORD} symbols: lower the depth")
            return w

        return CACHE.get(fingerprint("word", self), compute)

    def turtle(self) -> np.ndarray:
        """Polylines (NaN-separated) drawn by the turtle."""

        def compute():
            w = self.word()
            a = np.deg2rad(float(resolve(self.params["angle"])))
            x = y = 0.0
            stack = []
            out = [(x, y)]
            ca, sa = np.cos(a), np.sin(a)
            dx, dy = 0.0, 1.0
            for ch in w:
                if ch in "FG":
                    x, y = x + dx, y + dy
                    out.append((x, y))
                elif ch == "f":
                    x, y = x + dx, y + dy
                    out += [(np.nan, np.nan), (x, y)]
                elif ch == "+":
                    dx, dy = ca * dx - sa * dy, sa * dx + ca * dy
                elif ch == "-":
                    dx, dy = ca * dx + sa * dy, -sa * dx + ca * dy
                elif ch == "|":
                    dx, dy = -dx, -dy
                elif ch == "[":
                    stack.append((x, y, dx, dy))
                elif ch == "]" and stack:
                    x, y, dx, dy = stack.pop()
                    out += [(np.nan, np.nan), (x, y)]
            return np.array(out, float)

        return CACHE.get(fingerprint("turtle", self), compute)

    # -- cells -----------------------------------------------------------------------------------
    def spacetime(self) -> np.ndarray:
        """(depth + 1, width) array of cell states; periodic boundary."""

        def compute():
            depth = int(resolve(self.params["depth"]))
            start = resolve(self.params.get("start"))
            if start is None:
                row = np.zeros(2 * depth + 1, np.int64)
                row[depth] = 1
            else:
                row = np.asarray(start, np.int64).ravel()
            r = len(self.state_names) // 2
            vals = {k: v for k, v in self.values().items() if k not in ("start", "depth")}
            rows = [row]
            for _ in range(depth):
                nb = [np.roll(row, s) for s in range(r, -r - 1, -1)]  # l, c, r: left neighbour first
                row = np.broadcast_to(np.asarray(call_in_order(self.fn, self.state_names, tuple(nb), vals)), row.shape).astype(np.int64)
                rows.append(row)
            return np.stack(rows)

        return CACHE.get(fingerprint("cells", self), compute)

    # -- protocol ----------------------------------------------------------------------------------
    def _options(self) -> dict:
        return {"kind": self.kind, "maps": getattr(self, "_maps", None)}

    def __fingerprint__(self):
        return (self.mode, self.kind, self.fn, getattr(self, "_maps", None), self.values(), self.on,
                sorted(self._swept))

    def data(self, size=None) -> dict:
        if self.kind == "rewrite":
            return {"word": self.word(), "lines": self.turtle()}
        if self.kind == "cells":
            return {"cells": self.spacetime()}
        if "depth" in self.params:
            imgs, lev, first = self.images()
            return {"images": imgs, "depth": lev, "generator": first}
        z, w = self.limit_points()
        return {"points": z, "generator": w}

    def home(self):
        if self.kind == "rewrite":
            return geo.bbox(self.turtle(), equal=True)
        if self.kind == "cells":
            d, w = self.spacetime().shape
            return (0.0, float(w), 0.0, float(d))
        return self.on.extent if isinstance(self.on, Plane) else None

    def render(self, extent=None, size=None, quality=1.0) -> Layers:
        size = size or self.default_size()
        if self.kind == "rewrite":
            xy = self.turtle()
            ext = tuple(extent or geo.bbox(xy, equal=True))
            return Layers(ext, [Lines(xy, color=col.hexa(col.ink("#2d4f2a")), width=1.0)], xlabel="", ylabel="")
        if self.kind == "cells":
            cells = self.spacetime()
            d, w = cells.shape
            ext = (0.0, float(w), 0.0, float(d))
            rgba = _cell_colours(cells)
            return Layers(tuple(extent or ext), [Raster(rgba, ext, smooth=False)], xlabel="cell",
                          ylabel="generation", ydown=True)
        names = ("Re z", "Im z") if len(self.state_names) == 1 else tuple(self.state_names)
        extent = tuple(extent or self.on.extent)
        if "depth" in self.params:
            return Layers(extent, self._image_layers(), xlabel=names[0], ylabel=names[1])
        w, h = _scaled(size, quality)
        z, which = self.limit_points()
        rgba = col.density_by_label(z.real, z.imag, which, extent, (w, h))
        return Layers(extent, [Raster(rgba, extent, paper=True)], xlabel=names[0], ylabel=names[1])

    def _image_layers(self) -> list:
        imgs, lev, first = self.images()
        P = imgs.shape[1]
        if P == 1:
            z = imgs[:, 0]
            c = col.categorical(np.maximum(first, 0))
            rgba = np.concatenate([c, np.full((len(c), 1), 255, np.uint8)], 1)
            return [Points(np.stack([z.real, z.imag], -1), colors=rgba, size=2.0)]
        closed = P >= 3
        polys = [np.stack([p.real, p.imag], -1) for p in imgs]
        if closed and self._involutions():  # a reflection group: chessboard by word parity
            tone = np.where(lev % 2 == 0, 0, 1)
            fills = np.array([(255, 255, 255, 255), (*col.ink((38, 58, 110)), 255)], np.uint8)[tone]
        else:
            c = col.categorical(np.maximum(first, 0)).astype(float)
            fills = np.concatenate([(0.55 * c + 0.45 * 255).astype(np.uint8), np.full((len(c), 1), 255, np.uint8)], 1)
        if not closed:
            return [Lines.join(polys, colors=fills, width=1.2)]
        return [Lines.join([np.vstack([p, p[:1]]) for p in polys], color="#5a6478", width=0.5, fill=fills)]

    def __repr__(self) -> str:
        vals = ", ".join(f"{k}={v!r}" for k, v in self.values().items() if k not in self._swept)
        return f"<mi.generate {self.kind} {vals}>"


def _as_tuple(out, st) -> tuple:
    if isinstance(out, (tuple, list)):
        return tuple(np.broadcast_to(np.asarray(o), np.shape(st[0])) for o in out)
    return (np.broadcast_to(np.asarray(out), np.shape(st[0])),)


def _mobius(m: np.ndarray, st: tuple) -> tuple:
    z1, z2 = st
    return (m[0, 0] * z1 + m[0, 1] * z2, m[1, 0] * z1 + m[1, 1] * z2)


def _keys(imgs: np.ndarray) -> np.ndarray:
    """A key per image: a hash of the set of its points (rounded), whatever their order, since a
    reflection or a rotation may give the same figure starting from another vertex."""
    q = 1e-7

    def mix(x):  # splitmix64
        x = (x ^ (x >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        x = (x ^ (x >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
        return x ^ (x >> np.uint64(31))

    re, im = ((np.round(c / q) + 0.0).view(np.uint64) for c in (np.ascontiguousarray(imgs.real), np.ascontiguousarray(imgs.imag)))
    return mix(mix(re + np.uint64(0x9E3779B97F4A7C15)) + im).sum(axis=1, dtype=np.uint64)


def _cell_colours(cells: np.ndarray) -> np.ndarray:
    out = np.empty(cells.shape + (4,), np.uint8)
    out[..., 3] = 255
    out[..., :3] = 255
    out[cells == 1, :3] = col.ink((25, 30, 45))
    more = cells > 1
    if more.any():
        out[more, :3] = col.categorical(cells[more])
    return out


def make_generate(generators, /, start=None, depth=None, on=None, **params) -> Generate:
    """Generative mode: maps (IFS, groups), rewriting rules (L-systems) or a local rule (automata)."""
    return Generate(generators, start=start, depth=depth, on=on, **params)
