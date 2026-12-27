"""Definitions written as SymPy expressions: ``mi.iterate(z**2 + c, on=mi.plane(-2, 2))``.

The rest of the library works from a function and the names of its arguments. This module turns an
expression into such a function, so no mode has a special case:

- the variables are the free symbols that are not controls, in alphabetical order; ``sp.Lambda((y, x), ...)``
  fixes another order;
- a control (``mi.param``) used in an expression is a symbol, and is passed by name like ``c=c``;
- a relation (``<``, ``And``, ...) is a predicate, ``Eq(l, r)`` the curve ``l - r = 0``, a tuple a state of
  several variables (or a vector field).

SymPy is imported only when an expression arrives (``pip install mathillustrator[sympy]``).
"""

from __future__ import annotations

import importlib.util
import inspect
import keyword
import sys
from typing import Any

_PARAM_SYMBOL = None


def _sympy():
    try:
        import sympy
    except ImportError as e:  # pragma: no cover - depends on the environment
        raise ImportError("definitions written as formulas need SymPy: pip install 'mathillustrator[sympy]'") from e
    return sympy


def _is_param(x) -> bool:
    from ._params import Param

    return isinstance(x, Param)


def is_symbolic(x: Any) -> bool:
    """A SymPy object, or a tuple/list with one inside; checked without importing SymPy."""
    if isinstance(x, (tuple, list)):
        return any(is_symbolic(e) or _is_param(e) for e in x)
    return type(x).__module__.split(".")[0] == "sympy"


def param_symbol_class():
    """``ParamSymbol``: a symbol that stands for a control. Two controls never merge, even with one name."""
    global _PARAM_SYMBOL
    if _PARAM_SYMBOL is None:
        sp = _sympy()
        xnew = getattr(sp.Symbol, "__xnew__")  # uncached: the cache would give one symbol to two controls

        class ParamSymbol(sp.Symbol):
            __slots__ = ("param",)

            def __new__(cls, name, param, **assumptions):
                obj = xnew(cls, name, **assumptions)
                obj.param = param
                return obj

            def __getnewargs_ex__(self):
                return (self.name, self.param), self.assumptions0

            def _hashable_content(self):
                return super()._hashable_content() + (id(self.param),)

        _PARAM_SYMBOL = ParamSymbol
    return _PARAM_SYMBOL


def param_name(p) -> str:
    """The symbol's name: the control's label, or else the name the user gave it in the notebook
    (``c = mi.param(...)``), found in the calling frames."""
    name = getattr(p, "_mi_name", None)
    if name:
        return name
    label = p.widget.label
    if label.isidentifier() and not keyword.iskeyword(label):  # mi.param(..., label="a")
        p._mi_name = label
        return label
    f = sys._getframe(1)
    while f is not None:
        mod = f.f_globals.get("__name__", "")
        if not (mod.startswith("sympy") or mod.startswith("mathillustrator")):
            for scope in (f.f_locals, f.f_globals):
                for k, v in scope.items():
                    if v is p and k.isidentifier() and not k.startswith("_"):
                        name = k
                        break
                if name:
                    break
            if name:
                break
        f = f.f_back
    if not name:
        name = f"p{id(p) % 1000}"
    p._mi_name = name
    if not p.widget.label:
        p.widget.label = name
    return name


def to_symbol(p):
    """The symbol of a control (``Param._sympy_``)."""
    assumptions = {"integer": True} if p.kind == "integer" else {"real": True} if p.kind == "real" else {}
    sym = getattr(p, "_mi_symbol", None)
    if sym is None:
        sym = param_symbol_class()(param_name(p), p, **assumptions)
        p._mi_symbol = sym
    return sym


def _is_relation(e) -> bool:
    """A relation or a logical combination of relations: a predicate."""
    from sympy.logic.boolalg import Boolean

    return isinstance(e, Boolean)


class SymbolicFunction:
    """A lambdified expression that the library reads like a lambda: its signature names the variables,
    then the controls. ``expr`` is the formula, ``variables`` its variables (SymPy symbols)."""

    def __init__(self, expr, variables: list, controls: list, fn):
        self.expr = expr
        self.variables = variables
        self.controls = controls
        self._fn = fn
        names = [str(s) for s in variables + controls]
        P = inspect.Parameter
        self.__signature__ = inspect.Signature([P(n, P.POSITIONAL_OR_KEYWORD) for n in names])
        self.__name__ = str(expr)

    def __call__(self, *args, **kw):
        return self._fn(*args, **kw)

    def __fingerprint__(self):
        sp = _sympy()
        return ("sympy", sp.srepr(self.expr), tuple(str(v) for v in self.variables))

    def _head(self, latex: bool) -> str:
        sp = _sympy()
        show = sp.latex if latex else str
        v = self.variables
        if len(v) == 1:
            return show(v[0])
        inner = ", ".join(show(s) for s in v)
        return r"\left(" + inner + r"\right)" if latex else f"({inner})"

    def _body(self, latex: bool) -> str:
        sp = _sympy()
        show = sp.latex if latex else str
        e = self.expr
        if isinstance(e, (sp.Tuple, list)):
            inner = ", ".join(show(sp.sympify(x)) for x in e)
            return r"\left(" + inner + r"\right)" if latex else f"({inner})"
        return show(e)

    def text(self) -> str:
        """The formula as plain text: ``z ↦ c + z**2``, or ``{(x, y) : x**2 + y**2 < 1}`` for a relation."""
        sp = _sympy()
        e = self.expr
        if isinstance(e, sp.Equality):
            return f"{{{self._head(False)} : {e.lhs} = {e.rhs}}}"
        if _is_relation(e):
            return f"{{{self._head(False)} : {e}}}"
        return f"{self._head(False)} ↦ {self._body(False)}"

    def caption(self, mode: str = "map", flow: bool = False) -> str:
        """The formula in LaTeX, written as the object reads it: a map, a set or curve, a flow."""
        sp = _sympy()
        e = self.expr
        head, body = self._head(True), self._body(True)
        if mode == "region":
            if _is_relation(e):
                return r"\left\{" + head + r" : " + body + r"\right\}"
            return r"\left\{" + head + r" : " + body + r" = 0\right\}"
        if mode == "iterate" and flow:
            dots = [r"\dot{" + sp.latex(v) + "}" for v in self.variables]
            lhs = dots[0] if len(dots) == 1 else r"\left(" + ", ".join(dots) + r"\right)"
            return lhs + " = " + body
        if mode == "relation" and _is_relation(e) and len(self.variables) == 2:
            a, b = (sp.latex(v) for v in self.variables)
            return a + r" \sim " + b + r" \iff " + body
        return head + r" \mapsto " + body

    def __repr__(self) -> str:
        return f"<formula {self.__name__}>"


def _modules() -> list:
    return ["scipy", "numpy"] if importlib.util.find_spec("scipy") is not None else ["numpy"]


def _missing(fn) -> list[str]:
    """Functions the generated code calls that NumPy (and SciPy) do not provide, e.g. zeta without SciPy."""
    import builtins
    import dis

    g = fn.__globals__
    names = {i.argval for i in dis.get_instructions(fn) if i.opname in ("LOAD_GLOBAL", "LOAD_NAME")}
    return sorted(n for n in names if n not in g and not hasattr(builtins, n))


def _from_mpmath(name: str):
    """mpmath's function, point by point (slow, but always there: mpmath comes with SymPy)."""
    import mpmath
    import numpy as np

    f = getattr(mpmath, name, None)
    if f is None:
        return None
    one = np.vectorize(lambda *a: complex(f(*a)), otypes=[complex])

    def vectorized(*args):
        out = one(*args)
        if not any(np.iscomplexobj(a) for a in args) and np.all(np.imag(out) == 0):
            return np.real(out)
        return out

    return vectorized


def _outside_the_library() -> int:
    """The stack level of the first caller outside MathIllustrator (and SymPy): the user's cell."""
    level, f = 1, sys._getframe(1)
    while f is not None and f.f_globals.get("__name__", "").startswith(("mathillustrator", "sympy")):
        level, f = level + 1, f.f_back
    return level


def lambdify(variables: list, body):
    sp = _sympy()
    fn = sp.lambdify(variables, body, modules=_modules(), cse=True)
    missing = _missing(fn)
    if missing:
        extra = {n: _from_mpmath(n) for n in missing}
        unknown = [n for n, f in extra.items() if f is None]
        if unknown:
            raise NotImplementedError(f"no numerical version of {', '.join(unknown)} in {body}")
        import warnings

        names = ", ".join(missing)
        if importlib.util.find_spec("scipy") is None:
            advice = "install SciPy (pip install scipy) to compute it fast"
        else:
            advice = "SciPy does not have it either"
        warnings.warn(f"{names} is computed point by point with mpmath, which is slow: {advice}.",
                      stacklevel=_outside_the_library())
        fn = sp.lambdify(variables, body, modules=[extra] + _modules(), cse=True)
    return fn


def definition(expr, *, index: str | None = None, matrix: bool = False,
               constant: str | None = None) -> tuple[SymbolicFunction, dict]:
    """``(function, controls)`` for an expression. ``index``: the reserved name of the step index (``n``) or
    time (``t``), put after the other variables so that it is not taken for a coordinate. ``matrix``: a
    matrix stays a matrix (``start=``) instead of becoming a state of several variables. ``constant``: the
    name of the variable of a formula that has none (a constant on the domain)."""
    sp = _sympy()
    ParamSymbol = param_symbol_class()
    variables = None
    if isinstance(expr, sp.Lambda):
        variables, expr = list(expr.variables), expr.expr
    nested = None
    if matrix and isinstance(expr, (sp.MatrixBase, list)):
        nested = sp.Matrix(expr).tolist()
        expr = sp.ImmutableMatrix(nested)
    elif isinstance(expr, (tuple, list)):
        expr = sp.Tuple(*expr)
    elif isinstance(expr, sp.MatrixBase):
        expr = sp.Tuple(*expr)
    else:
        expr = sp.sympify(expr)
    body = expr.lhs - expr.rhs if isinstance(expr, sp.Equality) else expr  # Eq(l, r): the curve l - r = 0
    controls = sorted((s for s in body.free_symbols if isinstance(s, ParamSymbol)), key=str)
    free = {s for s in body.free_symbols if not isinstance(s, ParamSymbol)}
    if variables is None:
        variables = sorted(free, key=str)
        if not variables and constant is not None:
            variables = [sp.Symbol(constant)]
        if index is not None and len(variables) > 1 and any(str(s) == index for s in variables):
            variables = [s for s in variables if str(s) != index] + [s for s in variables if str(s) == index]
    else:
        extra = sorted(free - set(variables), key=str)
        if extra:
            raise TypeError(f"{', '.join(map(str, extra))} in {expr} is neither a variable of the Lambda nor a "
                            f"control: make it a control with mi.param(...)")
    names = [str(s) for s in variables + controls]
    clash = sorted({n for n in names if names.count(n) > 1})
    if clash:
        raise TypeError(f"the name {', '.join(clash)} belongs to more than one symbol or control in {expr}: give them different names (label=)")
    fn = lambdify(variables + controls, nested if nested is not None else body)
    f = SymbolicFunction(expr, variables, controls, fn)
    return f, {str(s): s.param for s in controls}


def adapt(f, params: dict, *, index: str | None = None, constant: str | None = None):
    """``(f, params)`` unchanged for a Python function; for an expression, its function and the controls it
    uses, merged with the parameters given by name (which win)."""
    if not is_symbolic(f):
        return f, params
    fn, controls = definition(f, index=index, constant=constant)
    return fn, {**controls, **params}


def explain(f, error: TypeError) -> TypeError:
    """An error about the variables of a formula, with what to do about it."""
    if not isinstance(f, SymbolicFunction):
        return error
    return TypeError(f"{error}. In a formula every symbol that is not a control is a variable: make the others "
                     f"controls with mi.param(...), or name the variables with sp.Lambda((x, y), ...)")
