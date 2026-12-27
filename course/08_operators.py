# /// script
# requires-python = ">=3.11"
# dependencies = ["marimo>=0.26,<0.27", "numpy", "mathillustrator"]
#
# [tool.uv.sources]
# mathillustrator = { path = "..", editable = true }
# ///

import marimo

__generated_with = "0.26.0"
app = marimo.App(width="medium", app_title="Course 8 · Operators · MathIllustrator")


@app.cell(hide_code=True)
async def _():
    # Press ▶ at the bottom right to start the lesson.
    # Setup. In the browser (WebAssembly) this installs MathIllustrator from the site.
    import sys

    import marimo as mo
    import numpy as np

    if sys.platform == "emscripten":
        import micropip

        await micropip.install(str(mo.notebook_location() / "public" / "mathillustrator-0.1.3-py3-none-any.whl"))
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
    def value(obj, *point, **params):
        """The user's function at a point, whatever the names of its variables."""
        return obj.fn(**dict(zip(obj.state_names, point)), **params)

    def control(obj, name, lo, hi, integer=False):
        """Is the parameter ``name`` a slider from lo to hi?"""
        p = obj.params[name]
        return isinstance(p, mi.Param) and np.allclose(p.range, (lo, hi)) and (p.kind == "integer") == integer

    return control, value


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Lesson 8 · Operators

    You can now build objects of every kind. The *operators* take objects and make new pictures from them: one on top of the
    other, all the values of a parameter in a table, a film, a map of the parameters.

    **First run the whole notebook**, with the ▶ button at the bottom right. Then replace each `...` and run its cell.

    ## 1 · Together in one picture

    | | |
    |---|---|
    | `mi.overlay(a, b, ...)` | the objects in the same picture, one over the other |
    | `mi.compare(a, b, ...)` | the objects side by side |

    To give two objects the **same control**, create it once, give it a name, and pass it to both. A parabola and the
    line with slope $m$ through the origin:
    """)


@app.cell
def _(mi):
    m = mi.param(1.0, (-2, 2))
    mi.overlay(
        mi.map(lambda x: x**2, on=mi.interval(-2, 2)),
        mi.map(lambda x, m: m * x, m=m, on=mi.interval(-2, 2)),
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Exercise 1 · Where is the function small?

    On the square $[-2.5, 2.5]^2$ put together, in this order,

    1. the colours of the function $f(z) = z + \dfrac1z$ (lesson 1);
    2. the set where $|f(z)| < r$ (lesson 2), with $r$ a control from $0.2$ to $3$.

    Call the parameter `r` and the overlay `small`. Where are the two pieces of the set, and for which $r$ do they touch?
    """)


@app.cell
def _():
    small = ...
    small
    return (small,)


@app.cell(hide_code=True)
def _(check, control, mi, np, small, value):
    _z = np.random.default_rng(0).uniform(-2.4, 2.4, (300, 2)) @ np.array([1, 1j])

    def _inside(o, r):
        """The set, however it is written: with z or with x, y."""
        region = o.objs[1]
        return value(region, _z, r=r) if len(region.state_names) == 1 else value(region, _z.real, _z.imag, r=r)

    check(
        small,
        ("`small` should be two objects in one picture: `mi.overlay(..., ...)`.",
         lambda o: isinstance(o, mi.Overlay) and len(o.objs) == 2),
        ("The first object should be a map and the second a region.",
         lambda o: isinstance(o.objs[0], mi.Map) and isinstance(o.objs[1], mi.Region)),
        ("Both domains should be the square `mi.plane(-2.5, 2.5)`.",
         lambda o: all(a.on == mi.plane(-2.5, 2.5) for a in o.objs)),
        ("The map is not right: it should be $z + 1/z$.", lambda o: np.allclose(value(o.objs[0], _z), _z + 1 / _z)),
        ("The region needs a parameter called `r`.", lambda o: "r" in o.objs[1].params),
        ("The region is not right: it should be the set where $|z + 1/z| < r$.",
         lambda o: all((_inside(o, r) == (abs(_z + 1 / _z) < r)).all() for r in (0.5, 2.0))),
        ("Everything is in place. Now make `r` a control from 0.2 to 3.", lambda o: control(o.objs[1], "r", 0.2, 3)),
        done="The pieces grow around the two zeros, $i$ and $-i$, and touch at $1$ and $-1$ when $r = 2$. There "
        "$f'(z) = 1 - 1/z^2$ vanishes: level sets change shape only at the critical points.",
    )


@app.cell(hide_code=True)
def _(help_):
    help_(
        "Define `f` once with `def f(z): return z + 1 / z`, then use it in both objects. The modulus is `abs`.",
        """
    def f(z):
        return z + 1 / z

    small = mi.overlay(
        mi.map(f, on=mi.plane(-2.5, 2.5)),
        mi.region(lambda z, r: abs(f(z)) < r, r=mi.param(1.0, (0.2, 3)), on=mi.plane(-2.5, 2.5)),
    )
    """,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2 · A table of pictures

    ```python
    mi.contact_sheet(obj, over={"a": [1, 2, 3]})
    ```

    The same object for many values of one parameter, or of two: the first along the rows of the table, the second down the
    columns. The values are a list, or a `range`. **Click** on a small picture to open it.

    The point $(\sin at, \sin bt)$ traces the curves of Lissajous:
    """)


@app.cell
def _(mi, np):
    lissajous = mi.map(lambda t, a, b: (np.sin(a * t), np.sin(b * t + 0.5)), a=1, b=1, on=mi.interval(0, 2 * np.pi))
    mi.contact_sheet(lissajous, over={"a": range(1, 6), "b": range(1, 4)})


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Exercise 2 · A garden of roses

    At the end of lesson 1 you were asked about the rose $r = \cos(k\theta)$ when $k$ is not a whole number. Take
    $k = p/q$:

    $$r = \cos\!\left(\tfrac pq\,\theta\right), \qquad 0 \le \theta \le 24\pi.$$

    (With $q \le 4$ all the curves close within this interval.) Make a table with $p$ from 1 to 6 along the rows and $q$ from 1
    to 4 down the columns. Call the parameters `p` and `q`, and the table `garden`.
    """)


@app.cell
def _():
    garden = ...
    garden
    return (garden,)


@app.cell(hide_code=True)
def _(check, garden, mi, np, value):
    _t = np.linspace(0, 24 * np.pi, 200)

    def _rose(o, p, q):
        out = value(o.obj, _t, p=p, q=q)
        out = out[0] + 1j * out[1] if isinstance(out, (tuple, list)) else out
        return np.allclose(out, np.cos(p / q * _t) * np.exp(1j * _t))

    check(
        garden,
        ("`garden` should be a table: `mi.contact_sheet(obj, over={...})`.", lambda o: isinstance(o, mi.ContactSheet)),
        ("The object should be a map on the interval from 0 to $24\\pi$.",
         lambda o: isinstance(o.obj, mi.Map) and np.allclose(o.obj.on.extent, (0, 24 * np.pi))),
        ("The map needs two parameters, `p` and `q`.", lambda o: {"p", "q"} <= set(o.obj.params)),
        ("The curve is not right: the point at angle $\\theta$ is $\\cos(p\\theta/q)\\, e^{i\\theta}$.",
         lambda o: _rose(o, 1, 1) and _rose(o, 3, 2) and _rose(o, 5, 4)),
        ("The table should be over `p` first and `q` second.", lambda o: o.names == ["p", "q"]),
        ("`p` should go from 1 to 6 and `q` from 1 to 4. (`range(1, 7)` stops at 6.)",
         lambda o: [[int(v) for v in a] for a in o.axes] == [[1, 2, 3, 4, 5, 6], [1, 2, 3, 4]]),
        done="The same rose appears wherever the fraction is the same: 1/2, 2/4, or 1/1, 2/2, 3/3. The table is a "
        "picture of the rational numbers.",
    )


@app.cell(hide_code=True)
def _(help_):
    help_(
        "The map is that of lesson 1 with `p / q` in place of `k`. Give `p` and `q` any starting value, for example `p=1, q=1`.",
        """
    rational_rose = mi.map(
        lambda t, p, q: np.cos(p / q * t) * np.exp(1j * t), p=1, q=1, on=mi.interval(0, 24 * np.pi)
    )
    garden = mi.contact_sheet(rational_rose, over={"p": range(1, 7), "q": range(1, 5)})
    """,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 3 · Films, and shadows

    ```python
    mi.animate(obj, "a", path, frames=60)
    ```

    A parameter moves along a path, which is

    - a pair `(lo, hi)`: there and back;
    - a list of values, joined in a closed loop;
    - a function of $t$, from 0 to 1.

    Under the film there is a button that saves it as a video.

    `mi.project(obj, f)` transforms the points of an object, for example from space to the plane. Here the shadow of a helix,
    seen from a direction that turns:
    """)


@app.cell
def _(mi, np):
    helix = mi.map(lambda t: (np.cos(t), np.sin(t), t / 10), on=mi.interval(0, 8 * np.pi))
    shadow = mi.project(helix, lambda x, y, z, tilt: (x, np.cos(tilt) * y + np.sin(tilt) * z), tilt=1.2)
    mi.animate(shadow, "tilt", (0, np.pi / 2), frames=24)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Exercise 3 · A zero that goes round

    For a point $a$ inside the unit circle, the function of Blaschke

    $$B_a(z) = \frac{z - a}{1 - \bar a z}$$

    moves the disc into itself, and sends $a$ to the centre. Draw it on $[-1.5, 1.5]^2$, and make a film in which $a$ goes once
    around the circle $|a| = 0.6$. Call the parameter `a` and the film `turning`; 24 frames are enough.

    Watch the unit circle: which colours does it have?
    """)


@app.cell
def _():
    turning = ...
    turning
    return (turning,)


@app.cell(hide_code=True)
def _(check, mi, np, turning, value):
    _z = np.random.default_rng(0).uniform(-1.4, 1.4, (100, 2)) @ np.array([1, 1j])

    def _along(o, n=24):
        return np.array([complex(o._fn(t)) for t in np.arange(n) / n])

    check(
        turning,
        ("`turning` should be a film: `mi.animate(obj, \"a\", path)`.", lambda o: isinstance(o, mi.Animation)),
        ("The object should be a map on the square `mi.plane(-1.5, 1.5)`.",
         lambda o: isinstance(o.obj, mi.Map) and o.obj.on == mi.plane(-1.5, 1.5)),
        ("The map needs a parameter called `a`.", lambda o: "a" in o.obj.params),
        ("The function is not right. The conjugate of $a$ is `np.conj(a)`.",
         lambda o: all(np.allclose(value(o.obj, _z, a=a), (_z - a) / (1 - np.conj(a) * _z)) for a in (0.3j, 0.5 - 0.2j))),
        ("The film should move the parameter `a`.", lambda o: o.param == "a"),
        ("The path should stay on the circle $|a| = 0.6$.", lambda o: np.allclose(abs(_along(o)), 0.6, atol=1e-6)),
        ("The path should go once around the circle while $t$ goes from 0 to 1.",
         lambda o: np.isclose(abs(np.angle(np.roll(_along(o), -1) / _along(o)).sum()), 2 * np.pi)),
        done="On the unit circle $|B_a(z)| = 1$, so the circle is always the border of a band, and the colours go round it exactly "
        "once. Inside there is one zero, at $a$; outside one pole, at $1/\\bar a$, its mirror image in the circle.",
    )


@app.cell(hide_code=True)
def _(help_):
    help_(
        "The path is a function: `lambda t: 0.6 * np.exp(2j * np.pi * t)`.",
        """
    blaschke = mi.map(lambda z, a: (z - a) / (1 - np.conj(a) * z), a=0.6, on=mi.plane(-1.5, 1.5))
    turning = mi.animate(blaschke, "a", lambda t: 0.6 * np.exp(2j * np.pi * t), frames=24)
    """,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 4 · Measures of your own

    In lesson 3 you drew atlases of `mi.period` and `mi.lyapunov`. An invariant can be **any function you write**: it takes
    the object and returns numbers.

    For speed, the atlas calls it only once, with the parameter replaced by the array of *all* its values. They are in
    `obj.values()["a"]`, and the function must return one number for each.

    The simplest way is a loop, with `obj.at(a=...)` for one value at a time. An example: the length of the ellipse with
    half-axes 1 and $a$, for which there is no elementary formula. Calling a map computes it at the points you give:
    """)


@app.cell
def _(mi, np):
    ellipse = mi.map(lambda t, a: np.cos(t) + 1j * a * np.sin(t), a=mi.param(0.5, (0, 2)), on=mi.interval(0, 2 * np.pi))

    def length(obj):
        """Sum of 400 short segments, for each value of a."""
        t = np.linspace(0, 2 * np.pi, 401)
        return np.array([abs(np.diff(obj.at(a=a)(t))).sum() for a in obj.values()["a"]])

    mi.compare(mi.atlas(ellipse, length, over="a"), ellipse)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Exercise 4 ★ · The devil's staircase

    Final project. A point moves on a circle of length 1. At each step it turns by $w$, with a correction that depends on where
    it is:

    $$x_{n+1} = x_n + w + \frac{k}{2\pi} \sin(2\pi x_n).$$

    Do not take remainders: $x$ counts the turns. The **rotation number** is the mean advance per step,

    $$\rho(w) = \lim_{n\to\infty} \frac{x_n - x_0}{n}.$$

    1. Make the map with `mi.iterate` on `mi.interval(0, 1)`, with $w$ a control from 0 to 1 and $k$ a control from 0 to 1 that
       starts at 0.95.
    2. Write the invariant, with at least 200 steps.
    3. Call `staircase` the atlas of the invariant over `w`.

    Orbits can be computed for all the values of $w$ together: if `w = obj.values()["w"]`, then

    `obj.orbits(seeds=np.zeros(len(w)), steps=300)`

    starts one orbit at 0 for each value. The result has shape `(301, 1, len(w))`: step, coordinate, orbit.
    """)


@app.cell
def _():
    staircase = ...
    staircase
    return (staircase,)


@app.cell(hide_code=True)
def _(check, control, mi, np, staircase, value):
    _x = np.linspace(0, 1, 50)

    def _rotation(w, k, steps=2000):
        x = np.zeros(len(w))
        for _ in range(steps):
            x = x + w + k / (2 * np.pi) * np.sin(2 * np.pi * x)
        return x / steps

    def _agrees(o, k):
        d = o.at(k=k).data()
        return np.abs(np.asarray(d["value"]) - _rotation(np.asarray(d["w"]), k)).max() < 0.012

    check(
        staircase,
        ("`staircase` should be an atlas: `mi.atlas(obj, invariant, over=\"w\")`.", lambda o: isinstance(o, mi.Atlas)),
        ("The object should be a map made with `mi.iterate(...)`.", lambda o: isinstance(o.obj, mi.Iterate)),
        ("The map needs two parameters, `w` and `k`.", lambda o: {"w", "k"} <= set(o.obj.params)),
        ("The map is not right: compare it with the formula, and leave out the remainder.",
         lambda o: all(np.allclose(value(o.obj, _x, w=0.3, k=k), _x + 0.3 + k / (2 * np.pi) * np.sin(2 * np.pi * _x))
                       for k in (0.0, 0.8))),
        ("The atlas should be over `w`.", lambda o: o.names == ["w"]),
        ("`w` and `k` should be controls from 0 to 1.", lambda o: control(o.obj, "w", 0, 1) and control(o.obj, "k", 0, 1)),
        ("With $k = 0$ every step is $w$, so the rotation number should be $w$. The invariant gives something else.",
         lambda o: _agrees(o, 0.0)),
        ("The invariant is not accurate enough: use more steps, and divide by the number of steps.",
         lambda o: _agrees(o, 0.95)),
        done="Move $k$: the straight line breaks into steps. There is a step at every rational number, where the motion is locked "
        "to a fraction of a turn, and yet the function is continuous: this is the *devil's staircase*. A similar "
        "locking keeps the Moon with one face towards us.",
    )


@app.cell(hide_code=True)
def _(help_):
    help_(
        "The invariant is three lines: read `w`, compute the orbits `x`, return `(x[-1, 0] - x[0, 0]) / steps`.",
        """
    circle_map = mi.iterate(
        lambda x, w, k: x + w + k / (2 * np.pi) * np.sin(2 * np.pi * x),
        w=mi.param(0.3, (0, 1)),
        k=mi.param(0.95, (0, 1)),
        on=mi.interval(0, 1),
    )

    def rotation_number(obj, steps=300):
        w = obj.values()["w"]
        x = obj.orbits(seeds=np.zeros(len(w)), steps=steps)
        return (x[-1, 0] - x[0, 0]) / steps

    staircase = mi.atlas(circle_map, rotation_number, over="w")
    """,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## What is next

    You have met the six constructors, `map`, `region`, `iterate`, `generate`, `sample` and `relation`, and the operators that
    combine them. Three more things:

    - **Colours.** `mi.theme("dark")`, written once after the imports, changes all the pictures of the notebook. There are also
      `"print"` and `"colorblind"`.
    - **Two parameters at once.** Try `over=["w", "k"]` in the last exercise: the steps of the staircase become the *Arnold
      tongues*.
    - **Help.** `help(mi.atlas)` describes a function, and the
      [documentation](https://profconradi.github.io/mathillustrator/) shows many more examples.

    **Next:** [Lesson 9 · Formulas](https://profconradi.github.io/mathillustrator/course-09-formulas.html), or `course/09_formulas.py` in the repository: definitions written as formulas, with SymPy doing the calculus.
    """)


if __name__ == "__main__":
    app.run()
