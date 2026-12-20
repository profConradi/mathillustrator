# /// script
# requires-python = ">=3.11"
# dependencies = ["marimo>=0.26,<0.27", "numpy", "mathillustrator"]
#
# [tool.uv.sources]
# mathillustrator = { path = "..", editable = true }
# ///

import marimo

__generated_with = "0.26.0"
app = marimo.App(width="medium", app_title="Course 1 · Maps · MathIllustrator")


@app.cell(hide_code=True)
async def _():
    # Press ▶ at the bottom right to start the lesson.
    # Setup. In the browser (WebAssembly) this installs MathIllustrator from the site.
    import sys

    import marimo as mo
    import numpy as np

    if sys.platform == "emscripten":
        import micropip

        await micropip.install(str(mo.notebook_location() / "public" / "mathillustrator-0.1.1-py3-none-any.whl"))
    import mathillustrator as mi

    return mi, mo, np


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
    def same(obj, formula, **values):
        """Does the map agree with ``formula`` on its whole domain, at these values of the parameters?"""
        def components(v):  # a complex number counts as the pair (x, y)
            v = v if isinstance(v, tuple) else (v,)
            return np.stack([v[0].real, v[0].imag] if np.iscomplexobj(v[0]) else v)

        data = obj.at(**values).data()
        point = (data["t"],) if "t" in data else data["grid"]
        a, b = components(data["value"]), components(formula(*point))
        return a.shape == b.shape and np.allclose(a, b)

    def control(obj, name):
        """Is the parameter ``name`` a control?"""
        return isinstance(obj.params[name], mi.Param)

    return control, same


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Lesson 1 · Maps

    You write a definition; MathIllustrator draws it. This lesson is about functions: `mi.map` takes a
    function and a domain, and the *result* of the function decides the picture.

    **First run the whole notebook**, with the ▶ button at the bottom right.

    Each section explains a tool, shows a small example, and ends with an exercise. Replace the `...` and run
    the cell (Ctrl/⌘ + Enter): the box below the exercise says whether the object is right. If you are stuck,
    open the hint; a solution is there too. Other solutions may be just as good.

    ## 1 · Graphs and controls

    ```python
    mi.map(f, on=domain, name=value, ...)
    ```

    - **`f`** is a Python function. It receives a whole NumPy array of points at once, so write `np.sin(x)`,
      not `math.sin(x)`.
    - **`on=`** is the domain. `mi.interval(a, b)` is the interval $[a, b]$: the function then has one real
      variable, and a real result is drawn as a graph.
    - **Every other keyword is a parameter**, matched to the argument of `f` with the same name. What is left
      is the variable: below, `a=...` makes `a` a parameter, so `x` is the variable.

    A parameter can be a plain number. To get a control, use `mi.param`:

    | | |
    |---|---|
    | `mi.param(1.0, (-2, 2))` | a slider from $-2$ to $2$, starting at $1$ |
    | `mi.param(3, (1, 9), integer=True)` | a slider on whole numbers |

    Try it: move the slider, scroll on the picture to zoom, double-click to go back.
    """)


@app.cell
def _(mi):
    mi.map(lambda x, a: a * x**2 - x, a=mi.param(1.0, (-2, 2)), on=mi.interval(-3, 3))


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Exercise 1 · Beats

    Two notes of nearly the same pitch, played together, pulse. Draw

    $$f(x) = \sin(kx) + \sin((k+1)x), \qquad 0 \le x \le 20,$$

    where $k$ is a **control on whole numbers**, from 1 to 20. Call the parameter `k` and the object `beats`.
    """)


@app.cell
def _():
    beats = ...
    beats
    return (beats,)


@app.cell(hide_code=True)
def _(beats, check, control, mi, np, same):
    check(
        beats,
        ("`beats` should be an object made with `mi.map(...)`.", lambda o: isinstance(o, mi.Map)),
        ("The domain should be the interval from 0 to 20: `on=mi.interval(...)`.",
         lambda o: o.on == mi.interval(0, 20)),
        ("The map needs a parameter called `k`: an argument of the function, passed by name.", lambda o: "k" in o.params),
        ("The formula is not right: compare it with $\\sin(kx) + \\sin((k+1)x)$.",
         lambda o: all(same(o, lambda x: np.sin(k * x) + np.sin((k + 1) * x), k=k) for k in (1, 4, 9))),
        ("The formula is right. Now make `k` a control, with `mi.param`.", lambda o: control(o, "k")),
        ("`k` should take whole numbers from 1 to 20.",
         lambda o: o.params["k"].kind == "integer" and tuple(o.params["k"].range) == (1, 20)),
        done="Move `k`: the waves get faster, but the pulse does not. The sum is "
        "$2\\sin\\left((k+\\tfrac12)x\\right)\\cos\\tfrac x2$, and the slow factor does not depend on $k$.",
    )


@app.cell(hide_code=True)
def _(help_):
    help_(
        "The function has two arguments, `x` and `k`. Pass `k=mi.param(...)` with `integer=True`.",
        """
    beats = mi.map(
        lambda x, k: np.sin(k * x) + np.sin((k + 1) * x),
        k=mi.param(8, (1, 20), integer=True),
        on=mi.interval(0, 20),
    )
    """,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2 · Curves in the plane

    Same constructor, same domain; only the result changes. If the function of one real variable returns

    - a **pair** `(x, y)`, or
    - a **complex number** $x + iy$ (`1j` is $i$ in Python),

    then the picture is the curve traced by that point.

    Complex numbers are handy for polar coordinates: the point at distance $r$ from the origin and at angle
    $\theta$ is $r\,e^{i\theta}$, in Python `r * np.exp(1j * theta)`. A spiral is a distance that grows with
    the angle:
    """)


@app.cell
def _(mi, np):
    mi.map(lambda t, turns: t * np.exp(2j * np.pi * turns * t), turns=mi.param(3.0, (0, 8)), on=mi.interval(0, 1))


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Exercise 2 · Roses

    The *rose* of order $k$ has polar equation

    $$r = \cos(k\theta), \qquad 0 \le \theta \le 2\pi.$$

    Draw it, with $k$ a control on whole numbers from 1 to 9. Call the parameter `k` and the object `rose`.
    Then count the petals for a few values of $k$.
    """)


@app.cell
def _():
    rose = ...
    rose
    return (rose,)


@app.cell(hide_code=True)
def _(check, control, mi, np, rose, same):
    check(
        rose,
        ("`rose` should be an object made with `mi.map(...)`.", lambda o: isinstance(o, mi.Map)),
        ("The domain should be the interval from 0 to $2\\pi$ (`2 * np.pi`).",
         lambda o: np.allclose(o.on.extent, (0, 2 * np.pi))),
        ("The map needs a parameter called `k`.", lambda o: "k" in o.params),
        ("The function returns a real number, so you see the graph of $r$. Return the point of the plane: "
         "a complex number or a pair.",
         lambda o: len(v := o.at(k=2).data()["value"]) == 2 or np.iscomplexobj(v[0])),
        ("This is a curve, but not the rose: the point at angle $\\theta$ is $\\cos(k\\theta)\\,e^{i\\theta}$.",
         lambda o: all(same(o, lambda t: np.cos(k * t) * np.exp(1j * t), k=k) for k in (1, 2, 5))),
        ("The curve is right. Now make `k` a control on whole numbers, from 1 to 9.",
         lambda o: control(o, "k") and o.params["k"].kind == "integer" and tuple(o.params["k"].range) == (1, 9)),
        done="There are $2k$ petals when $k$ is even, but only $k$ when it is odd: then the second half of the "
        "interval draws the same petals again. Can you see why from $\\cos(k(\\theta + \\pi))$?",
    )


@app.cell(hide_code=True)
def _(help_):
    help_(
        "Multiply the distance $\\cos(k\\theta)$ by `np.exp(1j * t)`, where `t` is the angle.",
        """
    rose = mi.map(
        lambda t, k: np.cos(k * t) * np.exp(1j * t),
        k=mi.param(5, (1, 9), integer=True),
        on=mi.interval(0, 2 * np.pi),
    )
    """,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 3 · Functions of a complex variable

    `mi.plane(-2, 2)` is the square $[-2, 2] \times [-2, 2]$, and `mi.plane(-4, 4, -1, 1)` a rectangle. A
    function of **one** variable on a plane receives a complex number $z$.

    Its graph would need four dimensions, so the result is drawn with colours (*domain colouring*): the colour
    at $z$ is the angle of $f(z)$, and each band marks a doubling of $|f(z)|$. What to look for:

    - around a **zero** all the colours meet, in the order red, yellow, green, blue counter-clockwise;
    - around a **pole** (where $f$ becomes infinite) they meet in the opposite order;
    - at a **double** zero the colours go round twice.

    The parameters can be complex too: `mi.param(0.5 + 0.5j)` is a point, and on a plane you can **drag it on
    the picture**. Here $f(z) = z - p$ has one zero, at $p$:
    """)


@app.cell
def _(mi):
    mi.map(lambda z, p: z - p, p=mi.param(0.5 + 0.5j), on=mi.plane(-2, 2))


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Exercise 3 · Design a function

    Write a function of $z$ on the square $[-2, 2]^2$ that has

    - a **double zero** at the point `a`,
    - a **simple pole** at the point `b`,
    - no other zeros or poles,

    where `a` and `b` are points you can drag. Call the object `designed`. Then drag `a` onto `b`: what is
    left?
    """)


@app.cell
def _():
    designed = ...
    designed
    return (designed,)


@app.cell(hide_code=True)
def _(check, control, designed, mi, np):
    def _multiple_of(o, formula, a=0.31 + 0.22j, b=-0.4 - 0.57j):
        """Is the map a constant (not zero) times formula(z, a, b)?"""
        data = o.at(a=a, b=b).data()
        ratio = data["value"][0] / formula(data["grid"][0], a, b)
        return np.allclose(ratio, ratio[0, 0]) and abs(ratio[0, 0]) > 0

    check(
        designed,
        ("`designed` should be an object made with `mi.map(...)`.", lambda o: isinstance(o, mi.Map)),
        ("The domain should be the square `mi.plane(-2, 2)`.", lambda o: o.on == mi.plane(-2, 2)),
        ("The map needs two parameters, called `a` and `b`.", lambda o: {"a", "b"} <= set(o.params)),
        ("The zero should be at `a` and the pole at `b`, not the other way round.",
         lambda o: not _multiple_of(o, lambda z, a, b: (z - b) ** 2 / (z - a))),
        ("The zeros and poles are not right. A factor $(z - a)$ in the numerator gives a simple zero at $a$; in the "
         "denominator, a simple pole. How do you make a zero double?",
         lambda o: _multiple_of(o, lambda z, a, b: (z - a) ** 2 / (z - b))),
        ("The function is right. Now make `a` and `b` draggable: `mi.param` with a complex number.",
         lambda o: all(control(o, n) and o.params[n].kind == "complex" for n in "ab")),
        done="Around `a` every colour appears twice. When `a` reaches `b` the pole cancels one of the two zeros, and "
        "$z - a$ is left: a simple zero.",
    )


@app.cell(hide_code=True)
def _(help_):
    help_(
        "Write a fraction. A factor $(z - a)$ vanishes at $a$; its square vanishes twice. Start the two points at "
        "different places, for example `0.5 + 0.5j` and `-0.5j`.",
        """
    designed = mi.map(
        lambda z, a, b: (z - a) ** 2 / (z - b),
        a=mi.param(0.5 + 0.5j),
        b=mi.param(-0.8 - 0.5j),
        on=mi.plane(-2, 2),
    )
    """,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 4 · Surfaces

    With **two** variables on a plane, the function receives two real coordinates. The result decides again:

    | the function of $(u, v)$ returns | picture |
    |---|---|
    | one number | a map of colours |
    | a pair | a field of arrows |
    | three numbers `(x, y, z)` | a surface in space: drag to rotate it |

    The definition can be an ordinary function, written with `def`; it is often clearer than a `lambda`. Here is
    a saddle that can be flattened:
    """)


@app.cell
def _(mi):
    def saddle(u, v, height):
        return u, v, height * (u**2 - v**2)

    mi.map(saddle, height=mi.param(0.5, (0, 1)), on=mi.plane(-1, 1))


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Exercise 4 ★ · From the catenoid to the helicoid

    The shape of a soap film between two rings (the *catenoid*) and a spiral staircase (the *helicoid*) are

    $$C(u, v) = \begin{pmatrix}\cosh v \cos u\\ \cosh v \sin u\\ v\end{pmatrix}, \qquad
      H(u, v) = \begin{pmatrix}\sinh v \sin u\\ -\sinh v \cos u\\ u\end{pmatrix}.$$

    One bends into the other without stretching, through the surfaces

    $$M_s = \cos(s)\, C + \sin(s)\, H, \qquad 0 \le s \le \tfrac{\pi}{2}.$$

    Draw $M_s$ for $-\pi \le u \le \pi$ and $-1.5 \le v \le 1.5$, with $s$ a control from $0$ to $\pi/2$. Call
    the parameter `s` and the object `bending`.
    """)


@app.cell
def _():
    bending = ...
    bending
    return (bending,)


@app.cell(hide_code=True)
def _(bending, check, control, mi, np, same):
    def _member(s):
        return lambda u, v: (np.cos(s) * np.cosh(v) * np.cos(u) + np.sin(s) * np.sinh(v) * np.sin(u),
                             np.cos(s) * np.cosh(v) * np.sin(u) - np.sin(s) * np.sinh(v) * np.cos(u),
                             np.cos(s) * v + np.sin(s) * u)

    check(
        bending,
        ("`bending` should be an object made with `mi.map(...)`.", lambda o: isinstance(o, mi.Map)),
        ("The domain is a rectangle: `mi.plane(u0, u1, v0, v1)`.",
         lambda o: np.allclose(o.on.extent, (-np.pi, np.pi, -1.5, 1.5))),
        ("The map needs a parameter called `s`.", lambda o: "s" in o.params),
        ("The function should return three numbers.", lambda o: len(o.at(s=0.5).data()["value"]) == 3),
        ("At $s = 0$ the surface should be the catenoid $C$.", lambda o: same(o, _member(0.0), s=0.0)),
        ("The catenoid is right. At $s = \\pi/2$ the surface should be the helicoid $H$.",
         lambda o: same(o, _member(np.pi / 2), s=np.pi / 2)),
        ("Both ends are right, but not the surfaces between them.", lambda o: same(o, _member(0.6), s=0.6)),
        ("The family is right. Now make `s` a control from 0 to $\\pi/2$.",
         lambda o: control(o, "s") and np.allclose(o.params["s"].range, (0, np.pi / 2))),
        done="Move `s`: the catenoid is cut along a line and opens into the staircase. Every surface on the way "
        "is minimal, like a soap film, and all the lengths measured on it stay the same.",
    )


@app.cell(hide_code=True)
def _(help_):
    help_(
        "Define a function of `u`, `v`, `s` that returns the three coordinates of "
        "$\\cos(s)\\,C + \\sin(s)\\,H$, one line each.",
        """
    def surface(u, v, s):
        x = np.cos(s) * np.cosh(v) * np.cos(u) + np.sin(s) * np.sinh(v) * np.sin(u)
        y = np.cos(s) * np.cosh(v) * np.sin(u) - np.sin(s) * np.sinh(v) * np.cos(u)
        z = np.cos(s) * v + np.sin(s) * u
        return x, y, z

    bending = mi.map(
        surface, s=mi.param(0.0, (0, np.pi / 2)), on=mi.plane(-np.pi, np.pi, -1.5, 1.5)
    )
    """,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## What you can do now

    - draw a function with `mi.map(f, on=...)` on `mi.interval` or `mi.plane`;
    - turn a parameter into a slider or a draggable point with `mi.param`;
    - choose the picture through the result: a number, a complex number, a pair or three coordinates.

    **To go on:** in exercise 2, let $k$ take values that are not whole numbers. The curve no longer closes:
    which interval do you need for $k = 3/2$?

    **Next:** [Lesson 2 · Regions](https://profconradi.github.io/mathillustrator/course-02-regions.html), or `course/02_regions.py` in the repository.
    """)


if __name__ == "__main__":
    app.run()
