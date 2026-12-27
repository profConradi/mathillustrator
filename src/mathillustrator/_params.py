"""Parameters: ``mi.param`` returns a marimo UI element backed by one anywidget.

Every parameter kind uses the same widget (``ParamWidget``) so that other
widgets (atlas maps, viewer overlays) can write into it from JavaScript through
``host.getModel`` -- the only write path that makes marimo re-run dependent
cells (see design/PHASE0.md, finding 3).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import anywidget
import marimo as mo
import numpy as np
import traitlets as t

from ._domain import Plane, plane

STATIC = Path(__file__).parent / "static"


class ParamWidget(anywidget.AnyWidget):
    _esm = STATIC / "param.js"
    _css = STATIC / "param.css"
    kind = t.Unicode("real").tag(sync=True)
    value = t.Any(0.0).tag(sync=True)
    lo = t.Float(0.0).tag(sync=True)
    hi = t.Float(1.0).tag(sync=True)
    step = t.Float(0.0).tag(sync=True)
    extent = t.List([-2.0, 2.0, -2.0, 2.0]).tag(sync=True)
    choices = t.List([]).tag(sync=True)
    label = t.Unicode("").tag(sync=True)


class Param(mo.ui.anywidget):
    """A mathematical parameter. ``.value`` is a plain Python/NumPy value."""

    def __init__(self, widget: ParamWidget, kind: str, rng: Any):
        super().__init__(widget)
        # Attributes the wrapped widget does not have stay on this object.
        self._mi_kind = kind
        self._mi_range = rng
        self._mi_cell = _running_cell()  # displays in this same cell redraw on their own (see _display._follows)

    # -- typed value -----------------------------------------------------------
    @property
    def value(self) -> Any:
        return _decode(self._mi_kind, self.widget.value)

    @value.setter
    def value(self, _v):  # pragma: no cover - same contract as marimo
        raise RuntimeError("Set a parameter by interacting with it, or pass a plain value to the object.")

    @property
    def kind(self) -> str:
        return self._mi_kind

    @property
    def range(self) -> Any:
        """(lo, hi) for real/integer, a Plane for complex/points, choices for choice."""
        return self._mi_range

    @property
    def ref(self) -> str:
        """Wire reference understood by ``host.getModel`` in JavaScript."""
        return "anywidget:" + self.widget.model_id

    def encode(self, v: Any) -> Any:
        return encode(self._mi_kind, v)

    def __fingerprint__(self):
        return (self._mi_kind, self.value)

    def __repr__(self) -> str:
        return f"mi.param({self.value!r}, kind={self._mi_kind!r})"

    # -- a control inside a SymPy formula: mi.iterate(z**2 + c) ------------------
    def _sympy_(self):
        from ._symbolic import to_symbol

        return to_symbol(self)


def _symbolic_op(name: str):
    def op(self, *other):
        return getattr(self._sympy_(), name)(*other)

    op.__name__ = name
    return op


for _name in ("__add__", "__radd__", "__sub__", "__rsub__", "__mul__", "__rmul__", "__truediv__", "__rtruediv__",
              "__pow__", "__rpow__", "__neg__", "__pos__", "__abs__", "__lt__", "__le__", "__gt__", "__ge__"):
    setattr(Param, _name, _symbolic_op(_name))
del _name


def _running_cell():
    try:
        from marimo._runtime.context import get_context

        return get_context().execution_context.cell_id
    except Exception:
        return None


def _decode(kind: str, raw: Any) -> Any:
    if kind == "real":
        return float(raw)
    if kind == "integer":
        return int(round(raw))
    if kind == "complex":
        return complex(raw[0], raw[1])
    if kind in ("points", "pointset"):
        return np.array([complex(a, b) for a, b in raw], dtype=complex)
    if kind == "array":
        return np.array(raw, dtype=float)
    return raw  # string, choice


def encode(kind: str, v: Any) -> Any:
    """Plain value -> the widget's wire value (inverse of ``_decode``)."""
    if kind == "real":
        return float(v)
    if kind == "integer":
        return int(round(float(np.real(v))))
    if kind == "complex":
        return _encode_complex(v)
    if kind in ("points", "pointset"):
        return [_encode_complex(z) for z in np.atleast_1d(np.asarray(v))]
    if kind == "array":
        return np.asarray(v, float).tolist()
    return v


def _encode_complex(z) -> list[float]:
    z = complex(z)
    return [z.real, z.imag]


def _as_plane(rng, around: np.ndarray | None = None) -> Plane:
    if rng is None:
        r = 2.0
        if around is not None and around.size:
            r = max(2.0, float(np.max(np.abs(around))) * 1.25)
        return plane(-r, r)
    if isinstance(rng, Plane):
        return rng
    lo, hi = rng
    return plane(lo, hi)


def param(
    default: Any,
    range: Any = None,  # noqa: A002 - mirrors the SPEC signature mi.param(0.5, (0, 1))
    *,
    integer: bool = False,
    choices: list | None = None,
    label: str = "",
    step: float | None = None,
) -> Param:
    """Declare a parameter; it becomes a control.

    ``mi.param(0.5, (0, 1))`` real slider, ``mi.param(3, (2, 12), integer=True)``
    stepped slider, ``mi.param(0.3+0.2j)`` draggable point, an array of complex
    numbers gives several draggable points, a real array (vector, matrix, or a
    stack of matrices) gives editable cells (drag a cell sideways to change it),
    a string gives a text field and ``choices=[...]`` a dropdown. For a set of
    points that can grow and shrink, use :func:`points`.

    A parameter can be written in a SymPy formula: ``mi.iterate(z**2 + c)``. Its symbol
    is named after ``label``, or else after the variable that holds it.
    """
    w = ParamWidget(label=label)
    if choices is not None:
        choices = list(choices)
        if default not in choices:
            raise ValueError(f"default {default!r} is not one of the choices")
        w.kind, w.value, w.choices = "choice", default, choices
        return Param(w, "choice", choices)
    if isinstance(default, str):
        w.kind, w.value = "string", default
        return Param(w, "string", None)
    if isinstance(default, bool):
        raise TypeError("boolean parameters are not supported yet; use choices=[False, True]")
    if isinstance(default, (complex, np.complexfloating)):
        p = _as_plane(range, np.array([default]))
        w.kind, w.value, w.extent = "complex", _encode_complex(default), list(p.extent)
        return Param(w, "complex", p)
    if isinstance(default, (list, tuple, np.ndarray)):
        arr = np.asarray(default)
        if arr.ndim == 1 and np.iscomplexobj(arr):
            p = _as_plane(range, arr)
            w.kind, w.value, w.extent = "points", [_encode_complex(z) for z in arr], list(p.extent)
            return Param(w, "points", p)
        if np.iscomplexobj(arr):
            raise NotImplementedError("complex matrices as parameters are not supported; use a vector of complex numbers")
        if arr.ndim == 0 or arr.size == 0 or arr.size > 64:
            raise ValueError("an array parameter has between 1 and 64 entries")
        arr = arr.astype(float)
        w.kind, w.value = "array", arr.tolist()
        if range is not None:
            w.lo, w.hi = float(range[0]), float(range[1])
        else:
            s = max(1.0, float(np.max(np.abs(arr))))
            w.lo, w.hi = -2 * s, 2 * s
        w.step = step if step is not None else (w.hi - w.lo) / 400
        return Param(w, "array", (w.lo, w.hi))
    if isinstance(default, (int, float, np.integer, np.floating)):
        x = float(default)
        if range is None:
            s = max(1.0, abs(x))
            range = (x - s, x + s)
        lo, hi = float(range[0]), float(range[1])
        if not lo <= x <= hi:
            raise ValueError(f"default {x} outside range {range}")
        if integer:
            w.kind, w.value, w.lo, w.hi, w.step = "integer", int(round(x)), lo, hi, 1.0
            return Param(w, "integer", (int(lo), int(hi)))
        w.kind, w.value, w.lo, w.hi = "real", x, lo, hi
        w.step = step if step is not None else (hi - lo) / 1000
        return Param(w, "real", (lo, hi))
    raise TypeError(f"cannot make a parameter from {type(default).__name__}")


def points(default: Any = (), range: Any = None, *, label: str = "") -> Param:  # noqa: A002
    """A set of points that can be added and removed (value: array of complex numbers).

    ``mi.points([0.5+0.2j, -0.3j])`` or ``mi.points([(x, y), ...])``. In its pad and on
    every planar view: click an empty spot to add a point, drag to move, right-click
    (or alt-click) to remove.
    """
    pts = []
    for p in default:
        if isinstance(p, (tuple, list, np.ndarray)) and np.size(p) == 2:
            pts.append(complex(float(p[0]), float(p[1])))
        else:
            pts.append(complex(p))
    arr = np.array(pts, dtype=complex)
    pl = _as_plane(range, arr)
    w = ParamWidget(label=label)
    w.kind, w.value, w.extent = "pointset", [_encode_complex(z) for z in arr], list(pl.extent)
    return Param(w, "pointset", pl)
