"""Text descriptions of objects, for agents (phase 4): ``obj.describe()``.

A description is a ``str`` (compact, indented ``key: value`` lines that read well in a
prompt) that also carries the same content as plain Python data in ``.facts``
(``.json()`` gives it as JSON). It says:

- what the object is: constructor, the definition as written, variables, domain;
- its parameters: current value, and the control (kind, range) when there is one;
- what is drawn (the kind of picture the library chose) and its home window;
- summary statistics of the evaluation at the current parameters (zeros and poles,
  attractors and their basins, cycles, area and components, sample moments,
  degrees and spectrum, the shape of an atlas curve with its jumps, ...);
- the invariants that apply, i.e. the next explorations within reach.

Statistics are computed on modest grids and cached; a statistic that fails is
reported as ``unavailable`` instead of raising, so ``describe()`` always answers.
Pan and zoom in the browser are not described (the home window is).
"""

from __future__ import annotations

import ast
import contextvars
import inspect
import json
import re
import textwrap
from typing import Any

import numpy as np

from ._domain import Cycle, Integers, Interval, Plane
from ._theme import DEFAULT, current
from ._params import Param

GRID = 128  # resolution of planar statistics
LIST_MAX = 8  # longest list written out in full


class Description(str):
    """The text of a description; ``.facts`` holds the same content as data."""

    facts: dict

    def __new__(cls, facts: dict):
        s = super().__new__(cls, _text(facts))
        s.facts = facts
        return s

    def json(self, **kw) -> str:
        return json.dumps(_jsonable(self.facts), **{"indent": 1, **kw})

    def _mime_(self):  # marimo: show as preformatted text
        import html

        return "text/html", f"<pre style='font-size:12px;white-space:pre-wrap'>{html.escape(str(self))}</pre>"


_SEEN: contextvars.ContextVar[dict | None] = contextvars.ContextVar("mi_describe_seen", default=None)


def describe(obj: Any) -> Description:
    token = _SEEN.set({})
    try:
        out = facts(obj)
        if current().text() != DEFAULT.text():
            out["colour theme"] = current().text()
        return Description(out)
    finally:
        _SEEN.reset(token)


def _identity(obj) -> Any:
    """Objects equal for the reader: same definition, parameter values and domain."""
    fn = getattr(obj, "fn", None)
    try:
        vals = repr(_val(obj.values())) if hasattr(obj, "values") and not callable(getattr(obj, "frames", None)) else ""
    except Exception:
        vals = ""
    return (type(obj).__name__, id(fn) if fn is not None else id(obj), vals, repr(getattr(obj, "on", None)))


# =====================================================================================
# facts
# =====================================================================================


def facts(obj: Any) -> dict:
    """The description as plain data (an object described earlier in the same
    description is referred to, not repeated)."""
    seen = _SEEN.get()
    if seen is None:
        return describe(obj).facts
    key = _identity(obj)
    if key in seen:
        return {"object": seen[key], "same as": "described above"}
    fn = getattr(obj, "fn", None) or getattr(obj, "f", None)
    seen[key] = f"mi.{getattr(obj, 'mode', type(obj).__name__)}" + (
        f" ({getattr(fn, '__name__', '')})" if fn is not None and getattr(fn, "__name__", "<lambda>") != "<lambda>" else "")
    return _facts(obj)


def _facts(obj: Any) -> dict:
    from ._animate import Animation
    from ._atlas import Atlas
    from ._generate import Generate
    from ._objects import Iterate, Map
    from ._operators import Compare, ContactSheet, Overlay, Projection
    from ._region import Region
    from ._relation import Relation
    from ._sample import Sample
    from ._section import PoincareSection

    if isinstance(obj, Compare):
        return {"object": "mi.compare", "views": [facts(o) for o in obj.objs],
                "linked": "shared parameters drive every view; views with the same planar domain share pan/zoom"}
    if isinstance(obj, Overlay):
        return {"object": "mi.overlay", "layers": [facts(o) for o in obj.objs]}
    if isinstance(obj, Atlas):
        return _atlas(obj)
    if isinstance(obj, ContactSheet):
        return {"object": "mi.contact_sheet",
                "over": {n: _values_list(ax) for n, ax in zip(obj.names, obj.axes)},
                "cells": len(obj.cells), "grid": f"{obj.rows} rows x {obj.cols} columns",
                "on click": "the parameters take the values of the cell",
                "of": facts(obj.obj)}
    if isinstance(obj, Animation):
        vals = obj.values()
        return {"object": "mi.animate", "parameter": obj.param, "path": _path(obj.path),
                "frames": obj.frames, "fps": obj.fps,
                "first, middle values": [_val(vals[0]), _val(vals[len(vals) // 2])],
                "export": "anim.save('file.mp4') or the video button",
                "of (at its current parameters)": facts(obj.obj)}
    if isinstance(obj, Projection):
        return _projection(obj)
    if isinstance(obj, PoincareSection):
        return _section(obj)

    out = _header(obj)
    try:
        if isinstance(obj, Map):
            out.update(_map(obj))
        elif isinstance(obj, Iterate):
            out.update(_iterate(obj))
        elif isinstance(obj, Region):
            out.update(_region(obj))
        elif isinstance(obj, Generate):
            out.update(_generate(obj))
        elif isinstance(obj, Sample):
            out.update(_sample(obj))
        elif isinstance(obj, Relation):
            out.update(_relation(obj))
    except Exception as e:  # describe() always answers
        out["summary"] = f"unavailable: {type(e).__name__}: {e}"
    nxt = _next(obj)
    if nxt:
        out["invariants that apply (mi.atlas(obj, inv, over=...))"] = nxt
    return out


def _next(obj) -> list[str]:
    """Invariants of the library that apply to the object (the next explorations)."""
    from ._objects import Iterate
    from ._region import Region
    from ._relation import Relation
    from ._sample import Sample

    if isinstance(obj, Iterate):
        if obj.render_kind() == "cycles" or obj.start is not None:  # invariants follow seeds, not start=
            return []
        out = ["mi.period", "mi.lyapunov", "mi.attractor"]
        return out + ([] if obj.flow else ["mi.escape_time"])
    if isinstance(obj, Region) and obj.input != "integer":
        return ["mi.area", "mi.components"]
    if isinstance(obj, Sample):
        return ["mi.largest"] if obj.kind() == "lattice" else []
    if isinstance(obj, Relation):
        return ["mi.spectrum"]
    return []


def _header(obj) -> dict:
    out = {"object": f"mi.{obj.mode}"}
    fn = getattr(obj, "fn", None)
    if fn is not None:
        out["definition"] = definition(fn)
    if getattr(obj, "state_names", None):
        out["variables"] = list(obj.state_names)
    if getattr(obj, "uses_index", False) and obj.index_name:
        out["step index"] = obj.index_name
    if getattr(obj, "on", None) is not None:
        out["domain"] = domain(obj.on)
    out["parameters"] = parameters(obj)
    return out


# -- pieces ----------------------------------------------------------------------------


def definition(fn) -> str:
    """The definition as written: the lambda's text, or a def's source (or its signature)."""
    text = getattr(fn, "text", None)
    if callable(text) and type(fn).__name__ == "SymbolicFunction":  # a SymPy formula
        return text()
    name = getattr(fn, "__name__", type(fn).__name__)
    try:
        src = textwrap.dedent(inspect.getsource(fn))
    except (OSError, TypeError):
        try:
            return f"{name}{inspect.signature(fn)}"
        except (TypeError, ValueError):
            return name
    if name == "<lambda>":
        try:
            tree = ast.parse(src if not src.lstrip().startswith(".") else "_" + src)
        except SyntaxError:  # a lambda inside a multi-line call: find the longest piece that is the lambda
            return _lambda_in(src, fn) or " ".join(src.split())
        lambdas = [n for n in ast.walk(tree) if isinstance(n, ast.Lambda)]
        args = fn.__code__.co_varnames[: fn.__code__.co_argcount]
        for n in lambdas:
            if [a.arg for a in n.args.posonlyargs + n.args.args] == list(args):
                seg = ast.get_source_segment(src, n)
                if seg:
                    return " ".join(seg.split())
        return " ".join(src.split())
    lines = src.rstrip().splitlines()
    if len(lines) <= 15:
        return "\n".join(lines)
    return "\n".join(lines[:15] + [f"    ... ({len(lines) - 15} more lines)"])


def _lambda_in(src: str, fn) -> str | None:
    """The text of the lambda ``fn`` inside a fragment of code that does not parse on its own."""
    args = list(fn.__code__.co_varnames[: fn.__code__.co_argcount])
    text = " ".join(src.split())
    for i in [m.start() for m in re.finditer(r"\blambda\b", text)]:
        for j in range(len(text), i, -1):
            try:
                node = ast.parse(text[i:j], mode="eval").body
            except SyntaxError:
                continue
            if isinstance(node, ast.Lambda) and [a.arg for a in node.args.posonlyargs + node.args.args] == args:
                return text[i:j].strip()
    return None


def domain(on) -> Any:
    if isinstance(on, Plane):
        return f"plane x in [{_n(on.x0)}, {_n(on.x1)}], y in [{_n(on.y0)}, {_n(on.y1)}]"
    if isinstance(on, Interval):
        return f"interval [{_n(on.lo)}, {_n(on.hi)}]"
    if isinstance(on, Integers):
        return f"integers {on.lo}..{on.hi}"
    if isinstance(on, Cycle):
        return f"cycle Z/{on.n}"
    if isinstance(on, Param):
        return f"a control ({on.kind}) with {_size_of(on.value)}"
    return _size_of(on)


def parameters(obj) -> dict:
    out = {}
    params = obj.params
    swept = getattr(obj, "_swept", frozenset())
    for k, v in params.items():
        if k in swept:
            continue
        if isinstance(v, Param):
            out[k] = {"value": _val(v.value), "control": _control(v)}
        else:
            out[k] = {"value": _val(v)}
    return out


def _control(p: Param) -> str:
    r = p.range
    if p.kind in ("real", "integer") and r is not None:
        return f"{p.kind} slider [{_n(r[0])}, {_n(r[1])}]"
    if p.kind in ("complex", "points", "pointset") and isinstance(r, Plane):
        return f"{p.kind}, draggable on the plane [{_n(r.x0)}, {_n(r.x1)}] x [{_n(r.y0)}, {_n(r.y1)}]"
    if p.kind == "choice":
        return f"choice among {[_val(c) for c in r]}"
    return p.kind


def _values_list(ax) -> Any:
    vals = [_val(v) for v in ax]
    if len(vals) <= 12:
        return vals
    num = all(isinstance(v, (int, float)) for v in vals)
    if num and np.allclose(np.diff(vals), vals[1] - vals[0]):
        return f"{len(vals)} values from {vals[0]} to {vals[-1]}, step {_n(vals[1] - vals[0])}"
    return f"{len(vals)} values: {vals[:4]} ... {vals[-1]}"


def _path(path) -> Any:
    if callable(path):
        return f"function of t in [0, 1): {definition(path)}"
    if isinstance(path, tuple) and len(path) == 2:
        return f"{_val(path[0])} -> {_val(path[1])} and back"
    return f"closed polygon through {_val(list(path))}"


# =====================================================================================
# per mode
# =====================================================================================


def _map(m) -> dict:
    out_kind = m.output()
    drawn = {"complex": "domain colouring (hue = argument, brightness = modulus)",
             "scalar": "real-valued function", "vector": "vector field",
             "space": "curve or surface in space (3D scene, drag to rotate)"}[out_kind]
    out = {"output": out_kind, "drawn as": drawn}
    if m.input == "integer":
        n = m.on.grid()
        vals = m.evaluate((n,))
        if out_kind == "scalar":
            y = np.real(vals[0]).astype(float)
            ok = np.isfinite(y)
            out["drawn as"] = "a sequence: the points (n, f(n))"
            out["summary"] = {"range": _range(y), "zeros": int(np.sum(y[ok] == 0)), "non-finite": _frac(~ok)}
            if ok.any():
                out["summary"]["smallest"] = {"n": int(n[ok][np.argmin(y[ok])]), "value": _n(np.min(y[ok]))}
                out["summary"]["largest"] = {"n": int(n[ok][np.argmax(y[ok])]), "value": _n(np.max(y[ok]))}
        else:
            out["drawn as"] = "a sequence of points of the plane"
        return out
    if m.input == "real":
        t = m.on.grid(2001)
        vals = m.evaluate((t,))
        if out_kind == "scalar":
            y = np.real(vals[0]).astype(float)
            out["summary"] = {"range": _range(y), "roots": _roots(t, y), "non-finite": _frac(~np.isfinite(y))}
            out["drawn as"] = "graph of a real function"
        else:
            comps = (vals[0].real, vals[0].imag) if len(vals) == 1 else vals
            P = np.stack([np.real(v).astype(float) for v in comps], -1)
            ok = np.all(np.isfinite(P), 1)
            seg = np.linalg.norm(np.diff(P[ok], axis=0), axis=1)
            out["drawn as"] = "parametric curve" + (" in space" if P.shape[1] >= 3 else "")
            out["summary"] = {"bounding box": _bbox(P[ok]), "length": _n(seg.sum()),
                              "closed": bool(ok.all() and np.linalg.norm(P[0] - P[-1]) < 1e-6 * (1 + seg.sum()))}
        return out
    if out_kind == "space":
        lines = m.coordinate_lines()
        P = np.concatenate([np.stack([c.ravel() for c in fam], -1) for fam in lines])
        if P.shape[1] > 3:
            out["drawn as"] = f"not drawn directly: {P.shape[1]} components; show it with mi.project(obj, f)"
        out["summary"] = {"bounding box": _bbox(P[np.all(np.isfinite(P), 1)])}
        return out
    ext = m.on.extent
    st = m._grid_state(ext, GRID, GRID)
    vals = m.evaluate(st)
    X, Y = Plane(*ext).grid(GRID, GRID)
    if out_kind == "complex":
        f = np.asarray(vals[0], complex)
        a = np.abs(f)
        zeros, poles, unresolved = _winding_points(
            lambda x, y: np.angle(np.asarray(m.evaluate((x + 1j * y,) if m.input == "complex" else (x, y))[0], complex)),
            np.angle(f), X, Y)
        out["summary"] = {"zeros": zeros, "poles": poles, **unresolved, "|f| range": _range(a),
                          "non-finite": _frac(~np.isfinite(f))}
    elif out_kind == "scalar":
        g = np.real(vals[0]).astype(float)
        out["summary"] = {"range": _range(g), "fraction > 0": _frac(g > 0), "non-finite": _frac(~np.isfinite(g))}
    else:
        u, v = (np.real(c).astype(float) for c in vals[:2])

        def angle(x, y):
            a, b = m.evaluate((x + 1j * y,) if m.input == "complex" else (x, y))[:2]
            return np.arctan2(np.real(b).astype(float), np.real(a).astype(float))

        eq, anti, unresolved = _winding_points(angle, np.arctan2(v, u), X, Y)
        out["summary"] = {"|field| range": _range(np.hypot(u, v)),
                          "equilibria of index +1 (nodes, foci, centres)": eq,
                          "equilibria of index -1 (saddles)": anti, **unresolved}
    return out


def _iterate(it) -> dict:
    from ._invariants import lyapunov, period

    kind = it.render_kind()
    drawn = {"fate": "fate of every point of the plane: escape time, and basins of the attractors",
             "cycles": "every integer of the domain: steps to reach a cycle, coloured by the cycle",
             "flow": "trajectories of the flow from the seeds", "orbits": "orbits of the seeds",
             "series": "time series of the seeds", "cobweb": "cobweb diagram"}[kind]
    out = {"type": "flow (ODE, RK4)" if it.flow else "discrete map", "drawn as": drawn}
    if it.start is not None:
        state = (f"a {it._matrix[0]}×{it._matrix[1]} matrix" if it._matrix else
                 "a complex number" if it.complex_state else f"{it.dim} coordinates")
        out["start"] = definition(it.start)
        out["state"] = f"{state}, given at each point ({', '.join(it._start_coords)}) of the plane by start"
        out["drawn as"] = ("fate of the state started at every point of the plane: escape time, basins of the "
                           "attractors; points that neither escape nor converge shaded by the size of the state "
                           "(dark: small)")
    if it.flow:
        out["dt"] = it.dt
    if it.steps:
        out["steps"] = int(it.steps)
    seeds = it.seeds_value()
    if seeds is not None:
        s = np.asarray(seeds)
        out["seeds"] = _val(s) if s.size <= 8 else f"{len(s) if s.ndim else 1} seeds"
    if kind == "cycles":
        c = it.cycles()
        tr = c["transient"]
        ok = np.isfinite(tr)
        n = it.on.grid()
        cyc = []
        for rep, p in sorted(c["periods"].items()):
            cyc.append({"smallest element": int(rep), "period": int(p),
                        "integers reaching it": int(np.sum(ok & (c["cycle"] == rep)))})
        worst = int(np.nanargmax(np.where(ok, tr, -1))) if ok.any() else None
        out["summary"] = {"cycles": cyc, "escape or no cycle found": int((~ok).sum()),
                          "longest transient": None if worst is None else {"n": int(n[worst]), "steps": int(tr[worst])}}
    elif kind == "fate":
        f = it.fate(it.on.extent, (GRID, GRID))
        esc = np.isfinite(f["escape"])
        lab = f["label"]
        basins = []
        for u in np.unique(lab[lab >= 0]) if np.any(lab >= 0) else []:
            mask = lab == u
            fin = [np.median(np.asarray(c)[mask]) for c in f["final"]]
            basins.append({"attractor near": _val(fin[0] if len(fin) == 1 else tuple(fin)),
                           "basin fraction": _frac(mask)})
        basins.sort(key=lambda b: -b["basin fraction"])
        out["summary"] = {"escaping fraction": _frac(esc),
                          "mean escape time (escaping points)": _n(np.nanmean(f["escape"][esc])) if esc.any() else None,
                          "attractors (bounded, converging)": basins[:LIST_MAX] or "none found",
                          "other bounded (no convergence: cycles, chaos, Julia set)": _frac(~esc & (lab < 0))}
    else:
        orb = it.orbits()  # (steps + 1, dim, K)
        K = orb.shape[2]
        fin = np.all(np.isfinite(orb[-1]), 0)
        per_seed = []
        p = l = None
        try:
            p = np.ravel(period(it))
        except Exception:
            pass
        try:
            l = np.ravel(lyapunov(it))
        except Exception:
            pass
        for k in range(K if K <= 3 else 0):
            d = {"final state": _val(orb[-1, :, k] if orb.shape[1] > 1 else orb[-1, 0, k]),
                 "bounded": bool(fin[k])}
            if p is not None and k < len(p):
                d["period" + (" (time)" if it.flow else "")] = None if np.isnan(p[k]) else _n(p[k])
            if l is not None and k < len(l):
                d["lyapunov exponent"] = None if np.isnan(l[k]) else _n(l[k])
            per_seed.append(d)
        pts = np.real(np.moveaxis(orb, 1, -1).reshape(-1, orb.shape[1])) if not it.complex_state else None
        if it.complex_state:
            z = orb[:, 0, :].ravel()
            pts = np.stack([z.real, z.imag], -1)
        sm = {"seeds": K, "bounded orbits": int(fin.sum())}
        if per_seed:
            sm["per seed"] = per_seed
        else:  # many seeds: distributions
            if p is not None:
                pp = p[np.isfinite(p)]
                sm["period" + (" (time)" if it.flow else "") + " found for"] = f"{len(pp)} of {K} seeds"
                if len(pp):
                    u, c = np.unique(np.round(pp, 2), return_counts=True)
                    sm["periods"] = ({_n(a): int(b) for a, b in zip(u, c)} if len(u) <= 8
                                     else {"min / median / max": [_n(pp.min()), _n(np.median(pp)), _n(pp.max())]})
            if l is not None:
                ll = l[np.isfinite(l)]
                if len(ll):
                    sm["lyapunov min / median / max"] = [_n(ll.min()), _n(np.median(ll)), _n(ll.max())]
                    sm["seeds with lyapunov > 0.01 (chaotic)"] = int((ll > 0.01).sum())
        out["summary"] = {**sm,
                          "bounding box of the orbits": _bbox(pts[np.all(np.isfinite(pts), 1)])}
    return out


def _region(r) -> dict:
    from ._region import count_components

    if r.input == "integer":
        el = r.elements()
        N = r.on.hi - r.on.lo + 1
        return {"drawn as": "barcode of the members", "summary": {
            "members": int(len(el)), "density": _n(len(el) / N),
            "first": [int(x) for x in el[:LIST_MAX]], "last": [int(x) for x in el[-3:]]}}
    if r.dim > 2:
        return {"drawn as": f"needs mi.section: {r.dim} coordinates"}
    kind = r.kind()
    ext = r.on.extent
    v = np.asarray(r.field(ext, (GRID, GRID)))
    cell = (ext[1] - ext[0]) * (ext[3] - ext[2]) / GRID**2
    if kind == "set":
        m = v.astype(bool)
        X, Y = Plane(*ext).grid(GRID, GRID)
        s = {"area": _n(m.sum() * cell), "fraction of the domain": _frac(m),
             "components": int(count_components(m[None])[0]),
             "bounding box": _bbox(np.stack([X[m], Y[m]], -1)) if m.any() else None,
             "touches the border": bool(m[0].any() or m[-1].any() or m[:, 0].any() or m[:, -1].any())}
        return {"output": "bool: a set", "drawn as": "filled set", "summary": s}
    if kind == "partition":
        u, c = np.unique(v, return_counts=True)
        parts = [{"label": int(a), "fraction": _n(b / v.size), "components": int(count_components((v == a)[None])[0])}
                 for a, b in sorted(zip(u, c), key=lambda t: -t[1])]
        return {"output": "int: a partition", "drawn as": "coloured cells",
                "summary": {"labels": len(u), "cells": parts[:LIST_MAX]}}
    g = np.asarray(v, float)
    s = np.signbit(g)
    z = np.zeros(s.shape, bool)
    z[:, :-1] |= s[:, 1:] != s[:, :-1]
    z[:-1, :] |= s[1:, :] != s[:-1, :]
    return {"output": "real: the curve g = 0", "drawn as": "level curve g = 0 (with sign shading)",
            "summary": {"curve components (g = 0)": int(count_components(z[None])[0]),
                        "fraction where g < 0": _frac(g < 0), "range of g": _range(g)}}


def _generate(g) -> dict:
    if g.kind == "rewrite":
        w = g.word()
        xy = g.turtle()
        ok = np.all(np.isfinite(xy), 1)
        return {"type": "rewriting system (L-system), drawn by a turtle",
                "summary": {"word length": len(w), "segments": int(max(0, ok.sum() - 1)), "bounding box": _bbox(xy[ok])}}
    if g.kind == "cells":
        st = np.asarray(g.spacetime())
        last = st[-1]
        rows = [r.tobytes() for r in st]
        rep = None
        seen = {}
        for i, r in enumerate(rows):
            if r in seen:
                rep = {"from row": seen[r], "period": i - seen[r]}
                break
            seen[r] = i
        return {"type": "cellular automaton (local rule)", "drawn as": "space-time diagram (time downwards)",
                "summary": {"width": st.shape[1], "rows": st.shape[0], "states": int(len(np.unique(st))),
                            "density of non-zero cells, last row": _frac(last != 0),
                            "becomes periodic": rep or "not within the rows computed"}}
    out = {"type": "iterated maps (IFS / group)"}
    try:
        G = g.generator_array()
        out["generators"] = int(G.shape[-3]) if G.ndim >= 3 else 1
        out["group (inverses added)"] = bool(g.is_group)
    except Exception:
        pass
    if "depth" in g.params:
        imgs, lev, _ = g.images()
        z = np.asarray(imgs)
        n_img = len(z)
        z = z.ravel()
        pts = np.stack([z.real, z.imag], -1)
        out["drawn as"] = "images of the start under all words up to the depth"
        out["summary"] = {"images": int(n_img), "depth": int(np.max(lev)) if len(lev) else 0,
                          "bounding box": _bbox(pts[np.all(np.isfinite(pts), 1)])}
    else:
        z, w = g.limit_points()
        z = np.asarray(z)
        pts = np.stack([z.real, z.imag], -1) if np.iscomplexobj(z) else z
        out["drawn as"] = "limit set (chaos game), coloured by the last map applied"
        out["summary"] = {"points": int(len(z)), "bounding box": _bbox(pts[np.all(np.isfinite(pts), 1)]),
                          "box-counting dimension (estimate)": _boxdim(pts)}
    return out


def _sample(s) -> dict:
    from ._sample import _as_points, component_stats

    kind = s.kind()
    out = {"type": "random process (generator, `steps` advances it)" if s.process else
           ("exhaustive enumeration (called once)" if s.exhaustive else "random sampler"),
           "drawn as": {"points": "density of points on the plane", "values": "histogram",
                        "lattice": "lattice (one realisation)"}[kind],
           "options": {"size": s.size, "seed": s.seed, "repeats (for invariants)": s.repeats}}
    if kind == "lattice":
        a = np.asarray(s.state() if s.process else s.realisation())
        m = a.astype(bool)
        n, big = component_stats(m[None], 8)
        out["summary"] = {"shape": list(a.shape), "states": int(len(np.unique(a))), "fraction non-zero": _frac(m),
                          "components (8-connected)": int(n[0]), "largest component / cells": _n(big[0] / a.size)}
        return out
    z = s.state() if s.process else s.points()
    if kind == "values":
        x = np.real(np.asarray(z, float)).ravel()
        q = np.quantile(x, [0.01, 0.25, 0.5, 0.75, 0.99]) if len(x) else []
        out["summary"] = {"samples": int(len(x)), "mean": _n(x.mean()), "sd": _n(x.std()),
                          "quantiles 1/25/50/75/99 %": [_n(v) for v in q], "range": _range(x)}
        return out
    z = _as_points(z)
    z = z[np.isfinite(z)]
    pts = np.stack([z.real, z.imag], -1).astype(float)
    sm = {"points": int(len(z))}
    if len(z):
        sm.update({"mean": _val(complex(z.mean())), "sd (x, y)": [_n(z.real.std()), _n(z.imag.std())],
                   "central 98 % box": _bbox(np.quantile(pts, [0.01, 0.99], axis=0)),
                   "on the real axis": _frac(np.abs(z.imag) < 1e-9 * (1 + np.abs(z.real)))})
    if s.process:
        sm["steps done"] = int(s.values()["steps"])
    out["summary"] = sm
    return out


def _relation(r) -> dict:
    from ._relation import graph_distances

    el = r.elements()
    n = len(el)
    A = np.asarray(r.adjacency()) != 0
    sym = bool(np.array_equal(A, A.T))
    U = A | A.T
    deg = U.sum(1)
    out = {"read as": {0: "adjacency matrix", 1: "image(s) of each element (function graph)",
                       2: "predicate on pairs"}[r.arity],
           "drawn as": "chords on a circle" if isinstance(r.on, Cycle) else "graph"}
    if r.start is not None:
        out["start"] = _val(r.start)
        out["set"] = "closure of start under the relation (e.g. a Cayley graph)"
    sm = {"elements": n, "pairs": int(A.sum()) if not sym else int(np.triu(A, 1).sum() + np.trace(A)),
          "symmetric": sym, "degree min / mean / max": [int(deg.min()), _n(deg.mean()), int(deg.max())] if n else None,
          "regular": bool(n and deg.min() == deg.max())}
    if n <= 2000 and n:
        D = graph_distances(U.astype(float))
        reach = np.isfinite(D)
        comp, seen = 0, np.zeros(n, bool)
        for i in range(n):
            if not seen[i]:
                comp += 1
                seen |= reach[i]
        sm["components"] = comp
        if comp == 1:
            sm["diameter"] = int(D.max())
        ev = np.linalg.eigvalsh(U.astype(float)) if n <= 1500 else None
        if ev is not None:
            sm["adjacency spectrum min / max"] = [_n(ev.min()), _n(ev.max())]
            sm["distinct eigenvalues"] = int(len(np.unique(np.round(ev, 6))))
    if isinstance(r.on, Cycle) and r.arity == 1:
        sm["note"] = "images on a cycle may be non-integer: chords end between points"
    if not isinstance(el, np.ndarray) and n:
        sm["first elements"] = [_val(e) for e in list(el)[:4]]
    out["summary"] = sm
    return out


def _projection(p) -> dict:
    tr = p.tracks()
    pts = [t[np.all(np.isfinite(t), 1)] for t in tr]
    allp = np.concatenate(pts) if pts else np.zeros((0, p.dim))
    return {"object": "mi.project", "f": definition(p.f), "to": f"{p.dim} coordinates" +
            (" (3D scene, drag to rotate)" if p.dim == 3 else ""), "join": p.join,
            "own parameters": {k: {"value": _val(v.value if isinstance(v, Param) else v)} for k, v in p.own.items()},
            "summary": {"tracks": len(tr), "points": int(len(allp)), "bounding box": _bbox(allp)},
            "of": facts(p.obj)}


def _section(s) -> dict:
    lev = s.level.value if isinstance(s.level, Param) else s.level
    out = {"object": "mi.section (Poincaré section)", "plane": f"{s.name} = {_n(lev)}, crossed upwards",
           "remaining coordinates": s.state_names,
           "drawn as": "points on the section plane" if len(s.state_names) == 2 else "points in a 3D scene"}
    if isinstance(s.level, Param):
        out["level control"] = _control(s.level)
    try:
        pts = s.section_points()
        n = [len(p) for p in pts]
        allp = np.concatenate([p for p in pts if len(p)]) if any(n) else np.zeros((0, len(s.state_names)))
        out["summary"] = {"seeds": len(pts), "crossings per seed min / max": [min(n), max(n)] if n else None,
                          "bounding box": _bbox(allp)}
    except Exception as e:
        out["summary"] = f"unavailable: {type(e).__name__}: {e}"
    out["of the flow"] = facts(s.flow)
    return out


def _atlas(a) -> dict:
    inv = getattr(a.invariant, "name", getattr(a.invariant, "__name__", "invariant"))
    out = {"object": "mi.atlas", "invariant": repr(a.invariant) if hasattr(a.invariant, "opts") else
           f"{inv}: {definition(a.invariant)}",
           "over": {n: f"[{_n(ax.lo)}, {_n(ax.hi)}]" + (" integers" if ax.integer else "")
                    for n, ax in zip(a.names, a.axes)} if not a.complex_name else
           {a.complex_name: f"complex plane [{_n(a.axes[0].lo)}, {_n(a.axes[0].hi)}] x "
                            f"[{_n(a.axes[1].lo)}, {_n(a.axes[1].hi)}]"},
           "on click": "the parameter(s) take the clicked value; linked views redraw"}
    try:
        sel = a.selected()
        out["marker (current value)"] = _val(sel if a.complex_name else (sel[0] if len(sel) == 1 else sel))
    except Exception:
        pass
    try:
        ext, n = a._grid(None, a.default_size())
        v = np.asarray(a.evaluate(ext, n))
        random = getattr(a.obj, "random", False)
        if a.dim == 1:
            xs = np.linspace(ext[0], ext[1], n[0])
            if a.axes[0].integer:
                xs = np.round(xs)
            out.update(_atlas_curve(xs, v, random, a))
        else:
            fin = np.isfinite(v)
            s = {"grid": f"{v.shape[1]} x {v.shape[0]}", "range": _range(v), "undefined (NaN)": _frac(~fin)}
            u = np.unique(v[fin])
            if 0 < len(u) <= 12:
                s["values and their area fractions"] = {_n(x): _n(np.mean(v == x)) for x in u}
            elif fin.any() and v[fin].min() < 0 < v[fin].max():
                s["fraction > 0"] = _frac(v > 0)
            try:
                X, Y = Plane(*ext).grid(v.shape[1], v.shape[0])
                i = np.unravel_index(np.argmin(np.hypot(X - np.real(_sel2(a)[0]), Y - _sel2(a)[1])), v.shape)
                s["value at the marker"] = _n(v[i])
            except Exception:
                pass
            out["drawn as"] = "2D map of the invariant"
            out["summary"] = s
    except Exception as e:
        out["summary"] = f"unavailable: {type(e).__name__}: {e}"
    out["object (at the marker)"] = facts(a.obj)
    return out


def _sel2(a):
    s = a.selected()
    if a.complex_name:
        return (s.real, s.imag)
    return s


def _atlas_curve(xs, v, random, a) -> dict:
    name = a.names[0]
    if v.ndim == 2 and random:  # (values, repeats): mean +- sd
        m, sd = np.nanmean(v, 1), np.nanstd(v, 1)
        s = {"drawn as": f"mean +- sd over {v.shape[1]} realisations", "mean range": _range(m),
             "largest sd": _n(np.nanmax(sd)) if np.isfinite(sd).any() else None,
             "jumps of the mean (> 5 % of the range in one column)": _jumps(xs, m, name)}
        return {"drawn as": s.pop("drawn as"), "summary": {**s, **_at_marker(xs, m, a)}}
    if v.ndim == 2:  # a set of values per parameter value
        scale = np.nanmax(np.abs(np.real(v))) if np.isfinite(v).any() else 1.0
        counts = np.array([len(np.unique(np.round(np.real(c[np.isfinite(c)]) / (1e-3 * scale + 1e-300))))
                           for c in v])
        s = {"columns": len(xs), "range of all values": _range(v),
             "profile": [{name: _n(xs[i]), "distinct values": int(counts[i]), "range": _range(v[i])}
                         for i in np.linspace(0, len(xs) - 1, 5).astype(int)]}
        regimes = _runs(xs, [int(c) if c <= 16 else "many" for c in counts], name, "values")
        if regimes and not (len(regimes) == 1 and regimes[0]["values"] == "many"):
            s["regimes (at most 16 distinct values, 'many' otherwise)"] = regimes
        return {"drawn as": "density of the set of values over the parameter (bifurcation-like)", "summary": s}
    fin = np.isfinite(v)
    s = {"columns": len(xs), "range": _range(v), "undefined (NaN)": _frac(~fin)}
    if fin.any():
        s[f"min at {name}"] = _n(xs[np.nanargmin(v)])
        s[f"max at {name}"] = _n(xs[np.nanargmax(v)])
    u = np.unique(v[fin])
    if 0 < len(u) <= 12 and np.allclose(u, np.round(u)):
        labels = [None if np.isnan(x) else _n(x) for x in v]
        s["piecewise constant"] = _runs(xs, labels, name, "value")
    else:
        j, r = _jumps(xs, v, name), _roots(xs, v)
        if j:
            s["jumps (> 5 % of the range in one column)"] = j
        if r:
            s["sign changes at"] = r
    s.update(_at_marker(xs, v, a))
    return {"drawn as": "curve of the invariant", "summary": s}


def _runs(xs, labels, name, key, min_len: int = 4) -> list:
    """Runs of a constant label over at least ``min_len`` columns. Shorter runs are
    transitions (slow convergence near a bifurcation, a column exactly at it) and are
    dropped; neighbours with the same label are joined across them."""
    runs, start = [], 0
    for i in range(1, len(labels) + 1):
        if i == len(labels) or labels[i] != labels[start]:
            if i - start >= min_len:
                runs.append({name: [_n(xs[start]), _n(xs[i - 1])], key: labels[start]})
            start = i
    merged = []
    for r in runs:
        if merged and merged[-1][key] == r[key]:
            merged[-1][name][1] = r[name][1]
        else:
            merged.append(r)
    return merged[:12] + ([f"... {len(merged) - 12} more"] if len(merged) > 12 else [])


def _at_marker(xs, v, a) -> dict:
    try:
        x = a.selected()[0]
        return {"value at the marker": _n(v[int(np.argmin(np.abs(xs - x)))])}
    except Exception:
        return {}


def _jumps(xs, v, name) -> list:
    d = np.diff(v)
    ok = np.isfinite(d)
    if not ok.any():
        return []
    span = np.nanmax(v) - np.nanmin(v)
    out = []
    for i in (int(np.nanargmax(np.where(ok, d, -np.inf))), int(np.nanargmin(np.where(ok, d, np.inf)))):
        if abs(d[i]) > 0.05 * span:  # a jump, not the slope of a smooth curve
            out.append({name: _n((xs[i] + xs[i + 1]) / 2), "change": _n(d[i])})
    return out


# =====================================================================================
# helpers
# =====================================================================================


def _winding_points(angle, theta, X, Y) -> tuple[list, list, dict]:
    """Points where the angle winds by +2 pi / -2 pi around a grid cell: zeros, poles
    (of a complex function) or equilibria of index +1 / -1 (of a vector field).

    ``theta`` is the angle on the grid and ``angle(x, y)`` computes it elsewhere. The grid only finds
    candidates: where the angle turns many times inside a cell it gives false ones, so the winding is
    computed again on a fine contour, and cells still too coarse are counted as unresolved."""
    def d(a, b):
        return np.angle(np.exp(1j * (b - a)))

    t = theta
    with np.errstate(all="ignore"):
        w = (d(t[:-1, :-1], t[:-1, 1:]) + d(t[:-1, 1:], t[1:, 1:]) + d(t[1:, 1:], t[1:, :-1])
             + d(t[1:, :-1], t[:-1, :-1]))
    cand = np.abs(np.where(np.isfinite(w), w, 0)) > np.pi
    cx = ((X[:-1, :-1] + X[1:, 1:]) / 2)[cand]
    cy = ((Y[:-1, :-1] + Y[1:, 1:]) / 2)[cand]
    plus, minus, unresolved = [], [], 0
    if cx.size:
        # the cell's boundary, counter-clockwise, 5% larger so that a zero on an edge is inside
        e, o = np.linspace(-1, 1, 40, endpoint=False), np.ones(40)
        hx, hy = 1.05 * abs(X[0, 1] - X[0, 0]) / 2, 1.05 * abs(Y[1, 0] - Y[0, 0]) / 2
        bx, by = hx * np.concatenate([e, o, -e, -o]), hy * np.concatenate([-o, e, o, -e])
        with np.errstate(all="ignore"):
            t = np.broadcast_to(angle(cx[:, None] + bx, cy[:, None] + by), (cx.size, bx.size))
            step = d(t, np.roll(t, -1, axis=1))
        ok = np.all(np.abs(step) < 2, axis=1)  # False for NaN
        turns = np.round(np.where(ok, step.sum(axis=1), 0) / (2 * np.pi))
        plus = [_val(complex(x, y)) for x, y in zip(cx[turns >= 1], cy[turns >= 1])]
        minus = [_val(complex(x, y)) for x, y in zip(cx[turns <= -1], cy[turns <= -1])]
        unresolved = int((~ok).sum())

    def cap(lst):
        return lst if len(lst) <= LIST_MAX * 2 else lst[: LIST_MAX * 2] + [f"... {len(lst) - 2 * LIST_MAX} more"]
    note = {"unresolved grid cells (the angle turns too fast to count zeros there)": unresolved} if unresolved else {}
    return cap(plus), cap(minus), note


def _roots(x, y) -> Any:
    ok = np.isfinite(y[:-1]) & np.isfinite(y[1:])
    i = np.nonzero(ok & (np.sign(y[:-1]) * np.sign(y[1:]) < 0))[0]
    r = [_n(x[k] - y[k] * (x[k + 1] - x[k]) / (y[k + 1] - y[k])) for k in i]
    return r if len(r) <= LIST_MAX * 2 else r[: LIST_MAX * 2] + [f"... {len(r) - 2 * LIST_MAX} more"]


def _boxdim(pts) -> Any:
    pts = pts[np.all(np.isfinite(pts), 1)]
    if len(pts) < 1000:
        return None
    lo, hi = pts.min(0), pts.max(0)
    span = float(np.max(hi - lo)) or 1.0
    q = (pts - lo) / span
    ks = [8, 16, 32, 64, 128]
    counts = [len(np.unique(np.floor(q * k).clip(0, k - 1).astype(np.int64) @ np.array([1, k]))) for k in ks]
    return _n(np.polyfit(np.log(ks), np.log(counts), 1)[0])


def _bbox(P) -> Any:
    P = np.asarray(P, float)
    if P.size == 0:
        return None
    P = P.reshape(len(P), -1)
    names = "xyzw"
    return {(names[i] if i < 4 else f"c{i}"): [_n(P[:, i].min()), _n(P[:, i].max())] for i in range(P.shape[1])}


def _range(a) -> Any:
    a = np.real(np.asarray(a, dtype=complex if np.iscomplexobj(a) else float))
    a = a[np.isfinite(a)]
    return [_n(a.min()), _n(a.max())] if a.size else None


def _frac(mask) -> float:
    m = np.asarray(mask)
    return _n(float(m.mean())) if m.size else 0.0


def _n(x, digits: int = 4) -> Any:
    if x is None:
        return None
    if isinstance(x, (complex, np.complexfloating)):
        re, im = float(x.real), float(x.imag)
        tiny = 1e-9 * max(abs(re), abs(im))
        re, im = (0.0 if abs(re) < tiny else re), (0.0 if abs(im) < tiny else im)
        if im != 0:
            return complex(_n(re), _n(im))
        x = re
    x = float(np.real(x))
    if not np.isfinite(x):
        return x
    x = float(f"{x:.{digits}g}")
    if x == int(x) and abs(x) < 1e15:
        return int(x)
    return x


def _val(v) -> Any:
    """A parameter value as plain Python data (arrays summarised when large)."""
    if isinstance(v, Param):
        v = v.value
    if isinstance(v, (bool, np.bool_)):
        return bool(v)
    if isinstance(v, (int, np.integer)):
        return int(v)
    if isinstance(v, (float, np.floating, complex, np.complexfloating)):
        return _n(v)
    if isinstance(v, str):
        return v
    if isinstance(v, dict):
        return {str(k): _val(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        if len(v) > 12:
            return f"{type(v).__name__} of {len(v)}: {[_val(x) for x in v[:4]]} ..."
        return [_val(x) for x in v] if isinstance(v, list) else tuple(_val(x) for x in v)
    if isinstance(v, np.ndarray):
        if v.size <= 12:
            return _val(v.tolist())
        return f"array {v.shape} {v.dtype}, range {_range(v)}"
    if callable(v):
        return definition(v)
    return repr(v)


def _size_of(v) -> str:
    try:
        return f"{len(v)} elements"
    except TypeError:
        return repr(v)


def _jsonable(x):
    if isinstance(x, dict):
        return {str(k): _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    if isinstance(x, complex):
        return str(x).strip("()")
    if isinstance(x, float) and not np.isfinite(x):
        return str(x)
    return x


# -- text --------------------------------------------------------------------------------


def _text(f: dict) -> str:
    lines: list[str] = []
    _emit(f, 0, lines)
    return "\n".join(lines)


def _scalar(v) -> str:
    if isinstance(v, complex):
        return str(v).strip("()")
    if isinstance(v, tuple):
        return "(" + ", ".join(_scalar(x) for x in v) + ")"
    if isinstance(v, list):
        return "[" + ", ".join(_scalar(x) for x in v) + "]"
    if isinstance(v, dict):
        return "{" + ", ".join(f"{k}: {_scalar(x)}" for k, x in v.items()) + "}"
    if v is None:
        return "-"
    return str(v)


def _inline(v) -> bool:
    if isinstance(v, dict):
        return len(v) <= 3 and all(not isinstance(x, (dict, list)) or _inline(x) for x in v.values()) \
            and len(_scalar(v)) < 70
    if isinstance(v, list):
        return all(not isinstance(x, (dict, list)) for x in v)
    return True


def _emit(v, depth: int, lines: list[str], key: str | None = None):
    pad = "  " * depth
    head = f"{pad}{key}:" if key is not None else None
    if isinstance(v, str) and "\n" in v:
        lines.append(head or pad)
        lines.extend(pad + "  | " + s for s in v.splitlines())
        return
    if _inline(v):
        lines.append(f"{head} {_scalar(v)}" if head else pad + _scalar(v))
        return
    if head:
        lines.append(head)
        depth += 1
        pad = "  " * depth
    if isinstance(v, dict):
        for k, x in v.items():
            _emit(x, depth, lines, k)
    else:
        for x in v:
            if isinstance(x, dict) and _inline(x):
                lines.append(f"{pad}- {_scalar(x)}")
            elif isinstance(x, dict):
                lines.append(f"{pad}-")
                _emit(x, depth + 1, lines)
            else:
                lines.append(f"{pad}- {_scalar(x)}")
