"""Relational mode: ``mi.relation`` -- a set and a relation on it.

How the relation is given decides how it is read:

- a function of one element, ``k -> m * k``: each element is related to its image
  (several relations at once if it returns a list, one colour each);
- a function of two elements, ``(p, q) -> |p - q| < r``: a predicate on pairs
  (vectorised over all pairs at once);
- an adjacency matrix.

The set is ``on=``: ``mi.cycle(n)`` (residues mod n on a circle; images need not be
integers), ``mi.integers(lo, hi)``, a list of elements, or complex numbers (points of
the plane, used as positions). With ``start=`` the set is the closure of ``start``
under the relation -- a Cayley graph from generators, an orbit of a group action.

Where the set has no positions of its own, the graph is laid out by stress
majorisation on graph distances. A small graph laid out this way shows its elements
written on the nodes; ``labels=False`` takes them away, ``labels=True`` always writes them.
"""

from __future__ import annotations

from collections import deque
from typing import Any, Callable

import numpy as np

from . import _colour as col
from . import _geometry as geo
from ._domain import Cycle, Integers
from ._fingerprint import CACHE, fingerprint
from ._layers import Layers, Lines, Points, Texts
from ._objects import PLANE_SIZE, MathObject, _name, call_in_order, resolve
from ._params import Param

MAX_ELEMENTS = 5000
MAX_LABELS = 63  # more nodes than this, or longer labels: no labels unless asked for
MAX_LABEL_LENGTH = 8
MIN_LABEL_SIZE = 240  # pixels: thumbnails have no automatic labels


def _adjacency_matrix(matrix):
    return matrix


class Relation(MathObject):
    """Relational mode: a relation on a set, drawn as a graph or as chords on a circle."""

    mode = "relation"

    def __init__(self, r, /, on=None, start=None, labels=None, **params):
        if not callable(r):
            params = {**params, "matrix": np.asarray(r)}
            r = _adjacency_matrix
        super().__init__(r, params, on)
        self.start = start
        if labels not in (None, True, False):
            raise TypeError("labels= is True, False or None (automatic: small graphs only)")
        self.labels = labels
        self.arity = len(self.state_names)
        if self.arity not in (0, 1, 2):
            raise TypeError(f"{_name(r)}: a relation takes one element (its image) or two (a predicate on pairs)")
        if start is not None and self.arity != 1:
            raise TypeError("start= builds the set as a closure: the relation must give the images of one element")
        if on is None and start is None and self.arity != 0:
            raise TypeError("give the set: on=mi.cycle(n), mi.integers(lo, hi), a list of elements, or start=")

    def _options(self):
        return {"start": repr(self.start), "labels": self.labels}

    def handles(self) -> list[dict]:
        return []

    # -- the set ------------------------------------------------------------------
    def elements(self) -> list | np.ndarray:
        def compute():
            if self.arity == 0:
                return np.arange(len(resolve(self.params["matrix"])))
            if self.start is not None:
                return self._closure()[0]
            on = resolve(self.on)
            if isinstance(on, (Cycle, Integers)):
                return on.grid()
            if isinstance(on, np.ndarray):
                return on.ravel()
            return list(on)

        return CACHE.get(fingerprint("relation-elements", self), compute)

    def _closure(self):
        """BFS from start under the relation: (elements, edges (i, j, type))."""
        vals = self._fn_values()
        start = self.start if isinstance(self.start, list) else [self.start]
        index: dict = {}
        elems: list = []
        edges: list = []
        queue: deque = deque()
        for s in start:
            key = _key(s)
            if key not in index:
                index[key] = len(elems)
                elems.append(s)
                queue.append(s)
        while queue:
            g = queue.popleft()
            i = index[_key(g)]
            out = self._of((g,), vals)
            for t, h in enumerate(_listed(out)):
                k = _key(h)
                if k not in index:
                    if len(elems) >= MAX_ELEMENTS:
                        raise ValueError(f"the closure has more than {MAX_ELEMENTS} elements")
                    index[k] = len(elems)
                    elems.append(h)
                    queue.append(h)
                edges.append((i, index[k], t))
        return elems, np.array(edges, np.int64).reshape(-1, 3)

    def _fn_values(self, values: dict | None = None) -> dict:
        v = self.values() if values is None else values
        return {k: x for k, x in v.items() if self._accepts is None or k in self._accepts}

    def _of(self, elements: tuple, values: dict):
        """The definition at one element, or at a pair."""
        return call_in_order(self.fn, self.state_names, elements, values, self._order)

    # -- the relation ----------------------------------------------------------------
    def edges(self, values: dict | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(source index, target, type). Targets are indices, or residues (possibly
        non-integer) on a cycle."""
        vals = self._fn_values(values)
        if self.arity == 0:
            A = np.asarray(resolve(self.params["matrix"]))
            i, j = np.nonzero(A)
            return i, j.astype(float), np.zeros(len(i), np.int64)
        if self.start is not None:
            _, e = self._closure()
            return e[:, 0], e[:, 1].astype(float), e[:, 2]
        if self.arity == 2:
            A = self.adjacency(values)
            i, j = np.nonzero(np.triu(A, 1) if _symmetric(A) else A)
            return i, j.astype(float), np.zeros(len(i), np.int64)
        el = self.elements()
        on = resolve(self.on)
        out = None
        if isinstance(el, np.ndarray):
            try:
                with np.errstate(all="ignore"):
                    out = self._of((el,), vals)
            except Exception:
                out = None
        per_element = out is None
        if per_element:  # arbitrary elements: one call each; images stay Python objects
            out = [self._of((x,), vals) for x in el]
            types = [list(c) for c in zip(*[_listed(o) for o in out])]
        else:
            types = _listed(out) if isinstance(out, (list, tuple)) else [out]
        src, dst, typ = [], [], []
        n = len(el)
        for t, img in enumerate(types):
            if per_element:
                tgt = self._indices(img)
                ok = np.isfinite(tgt)
                src.append(np.arange(n)[ok])
                dst.append(tgt[ok])
                typ.append(np.full(ok.sum(), t))
                continue
            img = np.asarray(img)
            img = np.broadcast_to(img, (n,)) if img.ndim == 0 else img
            if isinstance(on, Cycle):
                tgt = np.mod(img.astype(float), on.n)
            else:
                tgt = self._indices(img)
            ok = np.isfinite(tgt)
            src.append(np.arange(n)[ok])
            dst.append(tgt[ok])
            typ.append(np.full(ok.sum(), t))
        return np.concatenate(src), np.concatenate(dst), np.concatenate(typ).astype(np.int64)

    def _indices(self, img) -> np.ndarray:
        el = self.elements()
        if isinstance(el, np.ndarray) and np.issubdtype(el.dtype, np.number):
            lookup = {x: i for i, x in enumerate(el.tolist())}
            return np.array([lookup.get(x, np.nan) for x in np.asarray(img).tolist()], float)
        lookup = {_key(x): i for i, x in enumerate(el)}
        return np.array([lookup.get(_key(x), np.nan) for x in img], float)

    def adjacency(self, values: dict | None = None) -> np.ndarray:
        """The adjacency matrix (n, n); for a predicate, evaluated on all pairs at once."""
        vals = self._fn_values(values)
        if self.arity == 0:
            return np.asarray(resolve(self.params["matrix"]), float)
        el = self.elements()
        n = len(el)
        if self.arity == 2:
            if isinstance(el, np.ndarray):
                with np.errstate(all="ignore"):
                    A = np.broadcast_to(np.asarray(self._of((el[:, None], el[None, :]), vals)), (n, n))
            else:
                A = np.array([[self._of((p, q), vals) for q in el] for p in el])
            A = np.array(A, float)
            np.fill_diagonal(A, 0)
            return A
        i, j, _ = self.edges(values)
        A = np.zeros((n, n))
        jj = np.round(j).astype(np.int64) % n
        np.add.at(A, (i, jj), 1.0)
        return A

    # -- positions ------------------------------------------------------------------
    def positions(self) -> np.ndarray:
        """(n, 2) node positions: given (complex elements, a cycle) or laid out."""
        on = resolve(self.on)
        el = self.elements()
        if isinstance(on, Cycle):
            return on.position(np.arange(on.n))
        if isinstance(el, np.ndarray) and np.iscomplexobj(el):
            return np.stack([el.real, el.imag], -1).astype(float)
        return CACHE.get(fingerprint("relation-layout", self), lambda: stress_layout(self.adjacency()))

    # -- MathObject protocol -------------------------------------------------------
    def data(self, size=None) -> dict:
        i, j, t = self.edges()
        return {"elements": self.elements(), "edges": np.stack([i, j, t], -1), "positions": self.positions()}

    def home(self):
        on = resolve(self.on)
        if isinstance(on, Cycle):
            return on.extent
        return geo.bbox(self.positions(), equal=True, pad=0.1)

    def default_size(self):
        return PLANE_SIZE

    def render(self, extent=None, size=None, quality=1.0) -> Layers:
        on = resolve(self.on)
        pos = self.positions()
        i, j, t = self.edges()
        n = len(pos)
        if isinstance(on, Cycle):
            a, b = pos[i], on.position(j)
        else:
            jj = np.round(j).astype(np.int64)
            a, b = pos[i], pos[jj]
        segs = np.full((3 * len(i), 2), np.nan)
        segs[0::3], segs[1::3] = a, b
        types = int(t.max()) + 1 if len(t) else 1
        layers = []
        many = len(i) > 2000
        if isinstance(on, Cycle) and types == 1:  # chords coloured by where they start
            hue = (i / max(n, 1)) % 1.0
            rgb = col.phase(hue, np.full_like(hue, 0.75), np.full_like(hue, 0.8))[..., :3]
            rgba = np.concatenate([rgb, np.full((len(i), 1), 200, np.uint8)], 1)
            layers.append(Lines(segs, colors=rgba, width=0.8))
            theta = np.linspace(0, 2 * np.pi, 361)
            layers.insert(0, Lines(np.stack([np.cos(theta), np.sin(theta)], -1), color="#bbbbbb", width=1.0))
        else:
            for k in range(types):
                m = np.repeat(t == k, 3)
                layers.append(Lines(segs[m], color=col.hexa(col.categorical(k)),
                                    width=0.6 if many else 1.6, alpha=0.5 if many else 0.9))
        if n <= 3000 and not isinstance(on, Cycle):
            layers.append(Points(pos, color="#111111", size=2.5 if n > 200 else 5.0))
        if self.labels is not False and (text := self._labels(size)):
            layers.append(Texts(pos, text))
        title = f"{n} elements · {len(i)} {'pairs' if self.arity == 2 else 'edges'}"
        return Layers(tuple(extent or self.home()), layers, title=title)

    def _labels(self, size) -> list[str]:
        """The elements as text; empty if the labels are automatic and would not be readable."""
        el = self.elements()
        if self.labels is None:
            placed = isinstance(resolve(self.on), Cycle) or (isinstance(el, np.ndarray) and np.iscomplexobj(el))
            if placed or len(el) > MAX_LABELS or min(size or self.default_size()) < MIN_LABEL_SIZE:
                return []
        text = [_label(x) for x in (el.tolist() if isinstance(el, np.ndarray) else el)]
        return [] if self.labels is None and max(map(len, text), default=0) > MAX_LABEL_LENGTH else text

    def __repr__(self) -> str:
        return f"<mi.relation {_name(self.fn)} on {len(self.elements())} elements>"


def _listed(out) -> list:
    return list(out) if isinstance(out, list) else [out]


def _label(x) -> str:
    """An element as short text: 3/2, 0.25, 2130 for the permutation (2, 1, 3, 0), [1 2; 0 1] for a matrix."""
    if isinstance(x, (float, complex, np.floating, np.complexfloating)):
        return f"{x:.4g}"
    if isinstance(x, np.ndarray):
        return "[" + "; ".join(" ".join(_label(v) for v in row) for row in np.atleast_2d(x).tolist()) + "]"
    if isinstance(x, (tuple, list)):
        parts = [_label(v) for v in x]
        return ("" if parts and all(len(p) == 1 for p in parts) else ",").join(parts) or "()"
    if isinstance(x, (set, frozenset)):
        return "{" + ",".join(sorted(map(_label, x))) + "}"
    return str(x)


def _key(x):
    if isinstance(x, np.ndarray):
        return ("array", x.shape, tuple(x.ravel().tolist()))
    if isinstance(x, list):
        return tuple(x)
    return x


def _symmetric(A: np.ndarray) -> bool:
    return A.shape[0] == A.shape[1] and np.array_equal(A, A.T)


def graph_distances(A: np.ndarray) -> np.ndarray:
    """All-pairs shortest path lengths of an (undirected view of a) graph; inf if disconnected."""
    n = len(A)
    adj = (A != 0) | (A.T != 0)
    D = np.full((n, n), np.inf)
    np.fill_diagonal(D, 0)
    frontier = np.eye(n, dtype=bool)
    seen = frontier.copy()
    d = 0
    while frontier.any():
        d += 1
        frontier = (frontier.astype(np.int32) @ adj.astype(np.int32) > 0) & ~seen  # int32: no wrap-around
        D[frontier] = d
        seen |= frontier
    return D


def stress_layout(A: np.ndarray, dim: int = 2, iterations: int = 300, seed: int = 0) -> np.ndarray:
    """Positions minimising sum w_ij (|x_i - x_j| - d_ij)^2 with w = d^-2 (SMACOF)."""
    n = len(A)
    if n == 1:
        return np.zeros((1, dim))
    D = graph_distances(A)
    big = np.nanmax(np.where(np.isfinite(D), D, np.nan)) if np.isfinite(D).any() else 1.0
    D = np.where(np.isfinite(D), D, big + 1)  # disconnected parts: a little apart
    # classical MDS start
    J = np.eye(n) - 1.0 / n
    B = -0.5 * J @ (D**2) @ J
    w, v = np.linalg.eigh(B)
    X = v[:, -dim:] * np.sqrt(np.maximum(w[-dim:], 1e-9))
    X += np.random.default_rng(seed).normal(scale=1e-3, size=X.shape)
    with np.errstate(divide="ignore"):
        W = np.where(D > 0, D**-2.0, 0.0)
    V = np.diag(W.sum(1)) - W
    Vp = np.linalg.pinv(V)
    for _ in range(iterations):
        dist = np.sqrt(((X[:, None, :] - X[None, :, :]) ** 2).sum(-1))
        with np.errstate(divide="ignore", invalid="ignore"):
            Bz = np.where(dist > 1e-12, -W * D / dist, 0.0)
        np.fill_diagonal(Bz, 0)
        np.fill_diagonal(Bz, -Bz.sum(1))
        Xn = Vp @ (Bz @ X)
        if np.max(np.abs(Xn - X)) < 1e-6:
            X = Xn
            break
        X = Xn
    return X - X.mean(0)


def make_relation(r, /, on=None, start=None, labels=None, **params) -> Relation:
    """Relational mode.

    ``mi.relation(lambda k, m: m * k, on=mi.cycle(200), m=m)`` -- times tables on a circle;
    ``mi.relation(lambda p, q, r: abs(p - q) < r, on=points, r=r)`` -- a geometric graph;
    ``mi.relation(lambda g: [g * a, g * b], start=e)`` -- the Cayley graph of <a, b>.
    With SymPy: ``mi.relation(sp.Mod(m*k, 200), on=mi.cycle(200))``, ``abs(p - q) < r`` for a predicate.

    ``labels``: the elements written on the nodes. By default they appear when there are at most
    63 short ones and the set has no positions of its own; ``labels=False`` removes them,
    ``labels=True`` always writes them.
    """
    from ._symbolic import adapt, explain

    r, params = adapt(r, params)
    try:
        return Relation(r, on=on, start=start, labels=labels, **params)
    except TypeError as e:
        raise explain(r, e) from None


# =====================================================================================
# invariants
# =====================================================================================


def _spectrum(obj):
    """Eigenvalues of the adjacency matrix: (M, n) for M swept parameter values."""
    if not isinstance(obj, Relation):
        raise TypeError(f"mi.spectrum applies to relations (mi.relation), not {getattr(obj, 'mode', obj)}")
    vals = obj.values()
    M = len(vals[next(iter(obj._swept))]) if obj._swept else 1
    out = []
    for m in range(M):
        v = {k: (vals[k][m] if k in obj._swept else vals[k]) for k in vals}
        A = obj.adjacency(v)
        out.append(np.linalg.eigvalsh(A) if _symmetric(A) else np.sort_complex(np.linalg.eigvals(A)))
    return np.array(out)


def _invariants():
    from ._invariants import Invariant

    return Invariant("spectrum", _spectrum)


spectrum = _invariants()

__all__ = ["Relation", "make_relation", "spectrum", "stress_layout"]
