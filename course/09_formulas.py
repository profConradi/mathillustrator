# /// script
# requires-python = ">=3.11"
# dependencies = ["marimo>=0.26,<0.27", "numpy", "sympy>=1.13", "mathillustrator"]
#
# [tool.uv.sources]
# mathillustrator = { path = "..", editable = true }
# ///

import marimo

__generated_with = "0.26.0"
app = marimo.App(width="medium", app_title="Course 9 · Formulas · MathIllustrator")


@app.cell(hide_code=True)
async def _():
    # Press ▶ at the bottom right to start the lesson.
    # Setup. In the browser (WebAssembly) this installs MathIllustrator from the site.
    import sys

    import marimo as mo
    import numpy as np
    import sympy as sp

    if sys.platform == "emscripten":
        import micropip

        await micropip.install(str(mo.notebook_location() / "public" / "mathillustrator-0.1.3-py3-none-any.whl"))
    import mathillustrator as mi

    return mi, mo, np, sp


@app.cell(hide_code=True)
def _(mo):
    # The machinery of the exercises (the same in every lesson): no need to read it.
    import textwrap

    def check(obj, *tests, done=""):
        """Show the message of the first (message, test) that fails, or ``done``."""
        if obj is ...:
            return mo.callout(mo.md("**Not started.** Replace the `...` above and run the cell."))
        for message, test in tests:
            try:
                passed = bool(test(obj))
            except Exception:  # an object of another kind: the message says what is expected
                passed = False
            if not passed:
                return mo.callout(mo.md(f"**Not yet.** {message}"), kind="warn")
        return mo.callout(mo.md(f"**Correct.** {done}"), kind="success")

    def help_(hint, solution):
        code = textwrap.dedent(solution).strip()
        return mo.accordion({"Hint": mo.md(hint), "Solution": mo.md(f"```python\n{code}\n```")})

    return check, help_


@app.cell(hide_code=True)
def _(mi, np):
    # Used by the checks of this lesson: no need to read it.
    def value(obj, *point, **params):
        """The user's function at a point, whatever the names of its variables."""
        return obj.fn(**dict(zip(obj.state_names, point)), **params)

    def control(obj, name, lo, hi, integer=False):
        """Is the parameter ``name`` a slider from lo to hi?"""
        p = obj.params[name]
        return isinstance(p, mi.Param) and np.allclose(p.range, (lo, hi)) and (p.kind == "integer") == integer

    def formula(obj):
        """Is the definition a SymPy formula (and not a Python function)?"""
        return type(obj.fn).__name__ == "SymbolicFunction"

    return control, formula, value


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Lesson 9 · Formulas

    So far every definition was a Python function. With [SymPy](https://www.sympy.org), the library of symbolic mathematics,
    you can write **the formula itself**: $z^2 + c$ instead of `lambda z, c: z**2 + c`. SymPy also does the calculus for
    you: derivatives, substitutions, simplifications.

    On your computer this needs `pip install mathillustrator[sympy]`; in the browser it is already there.

    **First run the whole notebook**, with the ▶ button at the bottom right. Then replace each `...` and run its cell.

    ## 1 · Formulas instead of functions

    The letters of a formula are *symbols*. This lesson uses three, created once here:
    """)


@app.cell
def _(sp):
    x, y, t = sp.symbols("x y t")
    return t, x, y


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    | | |
    |---|---|
    | `mi.map(formula, on=...)` | the symbols of the formula are the variables |
    | `k = mi.param(...)` | a control: write `k` in the formula, no `k=k` needed |
    | `f.diff(x)` | the derivative of `f` with respect to `x`, computed by SymPy |
    | `f.subs(x, 2)` | `f` with `x` replaced by `2` (or by another formula) |

    Functions are SymPy's: `sp.sin`, `sp.exp`, `sp.sqrt`, `sp.log`, and `sp.pi` is $\pi$. Above the picture the library
    writes the formula: here, the derivative that SymPy has computed.
    """)


@app.cell
def _(mi, sp, x):
    k = mi.param(3.0, (0.5, 8))
    wave = sp.exp(-x**2 / 4) * sp.cos(k * x)
    mi.map(wave.diff(x), on=mi.interval(-5, 5))
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Exercise 1 · The tangent that comes back

    Take $f(x) = x^3 - 3x$ on $[-3, 3]$. In one picture (`mi.overlay`, lesson 8) put the graph of $f$ and its tangent at the
    point $p$:

    $$y = f(p) + f'(p)\,(x - p),$$

    with $p$ a control from $-2$ to $2$. Write both as formulas, and let SymPy compute $f'$. Call the control `p` and the overlay
    `tangent`.

    The tangent cuts the curve once more. Move $p$: where is the second point?
    """)


@app.cell
def _():
    tangent = ...
    tangent
    return (tangent,)


@app.cell(hide_code=True)
def _(check, control, formula, mi, np, tangent, value):
    _x = np.linspace(-3, 3, 41)

    check(
        tangent,
        ("`tangent` should be two objects in one picture: `mi.overlay(..., ...)`.",
         lambda o: isinstance(o, mi.Overlay) and len(o.objs) == 2),
        ("Both objects should be maps on the interval `mi.interval(-3, 3)`.",
         lambda o: all(isinstance(a, mi.Map) and np.allclose(a.on.extent, (-3, 3)) for a in o.objs)),
        ("Write the definitions as SymPy formulas, with the symbol `x`, not as `lambda` functions.",
         lambda o: all(formula(a) for a in o.objs)),
        ("The first map should be $f(x) = x^3 - 3x$.", lambda o: np.allclose(value(o.objs[0], _x), _x**3 - 3 * _x)),
        ("The tangent needs the control `p`, written in its formula.", lambda o: "p" in o.objs[1].params),
        ("The tangent is not right: it should be $f(p) + f'(p)(x - p)$, with `f.subs(x, p)` and `f.diff(x).subs(x, p)`.",
         lambda o: all(np.allclose(value(o.objs[1], _x, p=p), p**3 - 3 * p + (3 * p**2 - 3) * (_x - p)) for p in (0.5, -1.2))),
        ("Everything is in place. Now make `p` a control from $-2$ to $2$.", lambda o: control(o.objs[1], "p", -2, 2)),
        done="The second point is always at $x = -2p$: subtracting the tangent from $f$ leaves $(x - p)^2 (x + 2p)$, a double "
        "zero where they touch and a simple one where they cut. At $p = \\pm 1$ the tangent is horizontal.",
    )


@app.cell(hide_code=True)
def _(help_):
    help_(
        "Write `f = x**3 - 3*x` first. The tangent is `f.subs(x, p) + f.diff(x).subs(x, p) * (x - p)`.",
        """
    p = mi.param(0.5, (-2, 2))
    f = x**3 - 3*x
    tangent = mi.overlay(
        mi.map(f, on=mi.interval(-3, 3)),
        mi.map(f.subs(x, p) + f.diff(x).subs(x, p) * (x - p), on=mi.interval(-3, 3)),
    )
    """,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2 · Equations and inequalities

    `mi.region` (lesson 2) reads formulas too:

    | | |
    |---|---|
    | `x**2 + y**2 < 1` | a set; also `>`, `<=`, `>=` |
    | `sp.Eq(left, right)` | the curve where the two sides are equal |
    | `sp.And(...)`, `sp.Or(...)`, `sp.Not(...)` | sets combined |

    Write equations with `sp.Eq`: in Python, `==` asks whether two formulas are *written* the same, and answers `False`.

    An ellipse, and the region between two parabolas:
    """)


@app.cell
def _(mi, sp, x, y):
    mi.region(sp.Eq(x**2 + 4 * y**2, 1), on=mi.plane(-1.5, 1.5))
    return


@app.cell
def _(mi, sp, x, y):
    mi.region(sp.And(y > x**2 - 1, y < 1 - x**2), on=mi.plane(-1.5, 1.5))
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Exercise 2 · $x^y = y^x$

    $2^4 = 4^2$ is not a coincidence. Draw the curve of the points where

    $$x^y = y^x$$

    on the square $[0.5, 6]^2$ (`mi.plane(0.5, 6)`), and call it `powers`. It has two branches; one of them is obvious. Where do
    they cross?
    """)


@app.cell
def _():
    powers = ...
    powers
    return (powers,)


@app.cell(hide_code=True)
def _(check, formula, mi, np, powers, value):
    _on = [(2.0, 4.0), (4.0, 2.0), (3.0, 3.0), (np.e, np.e), (1.5, 1.5)]
    _off = [(2.0, 3.0), (3.0, 5.0), (5.0, 1.0)]

    def _curve(o):
        """The function vanishes on the curve and nowhere else among the points tried."""
        v = lambda p: float(np.asarray(value(o, *p)))  # noqa: E731
        return all(abs(v(p)) < 1e-9 for p in _on) and all(abs(v(p)) > 1e-3 for p in _off)

    check(
        powers,
        ("`powers` should be a region: `mi.region(...)`.", lambda o: isinstance(o, mi.Region)),
        ("Write the definition as a SymPy formula, with the symbols `x` and `y`.", formula),
        ("The domain should be the square `mi.plane(0.5, 6)`.", lambda o: o.on == mi.plane(0.5, 6)),
        ("This is a set, not a curve: write the equation with `sp.Eq(..., ...)`.",
         lambda o: np.asarray(value(o, 2.0, 3.0)).dtype != bool),
        ("The curve is not right: it should pass through $(2, 4)$, $(4, 2)$ and $(3, 3)$, but not through $(2, 3)$.", _curve),
        done="Besides the line $y = x$ there is a curve through $(2, 4)$ and $(4, 2)$: on the line $y = kx$ it is at "
        "$x = k^{1/(k-1)}$. The two branches cross at $(e, e)$. Among whole numbers, $2^4 = 4^2$ is the only solution off the line.",
    )


@app.cell(hide_code=True)
def _(help_):
    help_(
        "One line: `mi.region(sp.Eq(..., ...), on=mi.plane(0.5, 6))`.",
        """
    powers = mi.region(sp.Eq(x**y, y**x), on=mi.plane(0.5, 6))
    """,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 3 · Several variables at once

    | | |
    |---|---|
    | `(f, g)` | a pair: a vector field with `mi.map`, a state of two variables with `mi.iterate` |
    | `V.diff(x)` | a partial derivative: `y` is held fixed |

    The variables are the symbols of the formulas, in alphabetical order: here $x$, then $y$. The field that goes downhill
    on the surface $V(x, y)$ is $-\left(\partial V / \partial x, \partial V / \partial y\right)$:
    """)


@app.cell
def _(mi, sp, x, y):
    V = sp.sin(x) * sp.cos(y)
    mi.map((-V.diff(x), -V.diff(y)), on=mi.plane(-3, 3))
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Exercise 3 · An energy makes a motion

    In mechanics one function, the energy $H(x, y)$, with $x$ the position and $y$ the velocity, gives the whole motion:

    $$\dot x = \frac{\partial H}{\partial y}, \qquad \dot y = -\frac{\partial H}{\partial x}.$$

    Take

    $$H = \frac{y^2}{2} + \frac{x^3}{3} - a x,$$

    with $a$ a control from $-1$ to $1$. Draw this vector field on $[-2, 2]^2$, and let SymPy compute the derivatives. Call the
    control `a` and the field `motion`.

    How many points of equilibrium are there when $a < 0$? And when $a > 0$?
    """)


@app.cell
def _():
    motion = ...
    motion
    return (motion,)


@app.cell(hide_code=True)
def _(check, control, formula, mi, motion, np, value):
    _p = np.random.default_rng(0).uniform(-2, 2, (60, 2))

    def _field(o, a):
        u, v = value(o, _p[:, 0], _p[:, 1], a=a)
        return np.allclose(u, _p[:, 1]) and np.allclose(v, a - _p[:, 0]**2)

    check(
        motion,
        ("`motion` should be a map: `mi.map(...)`.", lambda o: isinstance(o, mi.Map)),
        ("Write the definition as SymPy formulas, with the symbols `x` and `y`.", formula),
        ("The domain should be the square `mi.plane(-2, 2)`.", lambda o: o.on == mi.plane(-2, 2)),
        ("A vector field is a pair: `mi.map((..., ...), ...)`.", lambda o: o.output() == "vector"),
        ("The field needs the control `a`, written in $H$.", lambda o: "a" in o.params),
        ("The field is not right: it should be $\\left(\\partial H/\\partial y,\\ -\\partial H/\\partial x\\right)$, "
         "with `H.diff(y)` and `-H.diff(x)`.", lambda o: _field(o, 0.5) and _field(o, -0.3)),
        ("Everything is in place. Now make `a` a control from $-1$ to $1$.", lambda o: control(o, "a", -1, 1)),
        done="The equilibria are where $y = 0$ and $x^2 = a$: none for $a < 0$, two for $a > 0$, a centre at $\\sqrt a$ and a "
        "saddle at $-\\sqrt a$. They are born together at $a = 0$: a *saddle-node bifurcation*. The energy does not change "
        "along the motion, so the orbits follow the level curves of $H$.",
    )


@app.cell(hide_code=True)
def _(help_):
    help_(
        "Write `H` with the control `a` in it, then `mi.map((H.diff(y), -H.diff(x)), on=mi.plane(-2, 2))`.",
        """
    a = mi.param(0.5, (-1, 1))
    H = y**2 / 2 + x**3 / 3 - a * x
    motion = mi.map((H.diff(y), -H.diff(x)), on=mi.plane(-2, 2))
    """,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 4 · Calculus on curves

    A curve in the plane is a pair of formulas in $t$, drawn with `mi.map((X, Y), on=mi.interval(...))`. Its derivatives
    are again formulas, which you can combine and draw. The speed of a point on the rim of a rolling wheel (a *cycloid*):
    """)


@app.cell
def _(mi, np, sp, t):
    cx, cy = t - sp.sin(t), 1 - sp.cos(t)
    mi.map(sp.sqrt(cx.diff(t)**2 + cy.diff(t)**2), on=mi.interval(0, 4 * np.pi))
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Exercise 4 ★ · The evolute of an ellipse

    Every point of a curve $(X(t), Y(t))$ has a *centre of curvature*: the centre of the circle that best fits the curve there,

    $$\bigl(X - Y'\rho,\ \ Y + X'\rho\bigr), \qquad \rho = \frac{X'^2 + Y'^2}{X' Y'' - Y' X''}.$$

    As $t$ runs, the centre draws a new curve, the *evolute*. Take the ellipse

    $$X = \cos t, \qquad Y = b \sin t, \qquad 0 \le t \le 2\pi,$$

    with $b$ a control from $0.2$ to $1$. Put the ellipse and its evolute in one picture, the ellipse first. Call the control `b`
    and the overlay `evolute`.

    What does the evolute look like? What happens when $b = 1$?
    """)


@app.cell
def _():
    evolute = ...
    evolute
    return (evolute,)


@app.cell(hide_code=True)
def _(check, control, evolute, formula, mi, np, value):
    _t = np.linspace(0, 2 * np.pi, 50)

    def _pair(o, b):
        out = value(o, _t, b=b)
        return np.asarray(out[0]) + 1j * np.asarray(out[1])

    check(
        evolute,
        ("`evolute` should be two objects in one picture: `mi.overlay(..., ...)`.",
         lambda o: isinstance(o, mi.Overlay) and len(o.objs) == 2),
        ("Both objects should be maps on the interval from 0 to $2\\pi$.",
         lambda o: all(isinstance(a, mi.Map) and np.allclose(a.on.extent, (0, 2 * np.pi)) for a in o.objs)),
        ("Write the definitions as SymPy formulas, with the symbol `t`.", lambda o: all(formula(a) for a in o.objs)),
        ("Both curves need the control `b`.", lambda o: all("b" in a.params for a in o.objs)),
        ("The first curve should be the ellipse $(\\cos t,\\ b \\sin t)$.",
         lambda o: np.allclose(_pair(o.objs[0], 0.6), np.cos(_t) + 0.6j * np.sin(_t))),
        ("The evolute is not right. Compute $X'$, $Y'$ with `.diff(t)`, then $X''$, $Y''$, then $\\rho$.",
         lambda o: all(np.allclose(_pair(o.objs[1], b), (1 - b**2) * np.cos(_t)**3 + 1j * (b**2 - 1) / b * np.sin(_t)**3)
                       for b in (0.5, 0.8))),
        ("Everything is in place. Now make `b` a control from 0.2 to 1.",
         lambda o: all(control(a, "b", 0.2, 1) for a in o.objs)),
        done="The evolute is a stretched *astroid*, $\\bigl((1 - b^2)\\cos^3 t,\\ (b^2 - 1)\\sin^3 t / b\\bigr)$. Its four cusps are "
        "the centres of curvature at the ends of the axes, where the curvature is largest and smallest. At $b = 1$ the ellipse "
        "is a circle, and the evolute shrinks to its centre. A string unwound from the evolute draws the ellipse.",
    )


@app.cell(hide_code=True)
def _(help_):
    help_(
        "Write `X, Y = sp.cos(t), b * sp.sin(t)`, then `dX, dY = X.diff(t), Y.diff(t)`, then `rho` with `dX.diff(t)` and "
        "`dY.diff(t)`. Only the control and the overlay use `mi`.",
        """
    b = mi.param(0.6, (0.2, 1))
    X, Y = sp.cos(t), b * sp.sin(t)
    dX, dY = X.diff(t), Y.diff(t)
    rho = (dX**2 + dY**2) / (dX * dY.diff(t) - dY * dX.diff(t))
    evolute = mi.overlay(
        mi.map((X, Y), on=mi.interval(0, 2 * np.pi)),
        mi.map((X - dY * rho, Y + dX * rho), on=mi.interval(0, 2 * np.pi)),
    )
    """,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## The end, and what is next

    You have met the six constructors, `map`, `region`, `iterate`, `generate`, `sample` and `relation`, the operators that
    combine them, and definitions written as formulas. A few more things:

    - **The order of the variables.** It is alphabetical. For another order, write the variables first:
      `sp.Lambda((y, x), x - y)` is the function $(y, x) \mapsto x - y$.
    - **Special functions.** SymPy knows many: `sp.gamma`, `sp.zeta`, `sp.besselj`. On your computer they are computed
      quickly if SciPy is installed.
    - **Colours.** `mi.theme("dark")`, written once after the imports, changes all the pictures of the notebook.
    - **Help.** `help(mi.map)` describes a function, and the
      [documentation](https://profconradi.github.io/mathillustrator/) shows many more examples.

    Now choose an object that you would like to see, and write its formula.
    """)


if __name__ == "__main__":
    app.run()
