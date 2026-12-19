# /// script
# requires-python = ">=3.11"
# dependencies = ["marimo>=0.26,<0.27", "numpy", "mathillustrator"]
#
# [tool.uv.sources]
# mathillustrator = { path = "..", editable = true }
# ///

import marimo

__generated_with = "0.26.0"
app = marimo.App(width="medium", app_title="Course 2 · Regions · MathIllustrator")


@app.cell(hide_code=True)
async def _():
    # Press ▶ at the bottom right to start the lesson.
    # Setup. In the browser (WebAssembly) this installs MathIllustrator from the site.
    import sys

    import marimo as mo
    import numpy as np

    if sys.platform == "emscripten":
        import micropip

        await micropip.install(str(mo.notebook_location() / "public" / "mathillustrator-0.1.0-py3-none-any.whl"))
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
    # Lesson 2 · Regions

    `mi.map` draws what a function *gives*; `mi.region` draws *where something happens*: a set, a curve given by an
    equation, a subdivision of the plane.

    **First run the whole notebook**, with the ▶ button at the bottom right. Then replace each `...` and run its cell.

    ## 1 · Sets

    ```python
    mi.region(condition, on=domain, name=value, ...)
    ```

    The rules are those of `mi.map`: the keywords are parameters, `mi.param` makes a control, and on `mi.plane` a
    function of `x, y` receives two real coordinates (a function of one variable receives $z = x + iy$).

    If the result is **true or false**, the picture is the set of points where it is true. The function works on whole
    arrays, so combine conditions with `&` (and), `|` (or), `~` (not), each one in parentheses. Here is an ellipse cut
    by a line that you can move:
    """)


@app.cell
def _(mi):
    mi.region(lambda x, y, h: (x**2 / 4 + y**2 < 1) & (y < h), h=mi.param(0.3, (-1, 1)), on=mi.plane(-2.5, 2.5))


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Exercise 1 · From the diamond to the square

    For $p > 0$, draw the set

    $$|x|^p + |y|^p < 1$$

    on the square $[-1.5, 1.5]^2$, with $p$ a control from $0.5$ to $8$. Call the parameter `p` and the object `ball`.
    For which $p$ is it a disc?
    """)


@app.cell
def _():
    ball = ...
    ball
    return (ball,)


@app.cell(hide_code=True)
def _(ball, check, control, mi, np, value):
    _x, _y = np.random.default_rng(0).uniform(-1.4, 1.4, (2, 500))
    check(
        ball,
        ("`ball` should be an object made with `mi.region(...)`.", lambda o: isinstance(o, mi.Region)),
        ("The domain should be the square `mi.plane(-1.5, 1.5)`.", lambda o: o.on == mi.plane(-1.5, 1.5)),
        ("The region needs a parameter called `p`.", lambda o: "p" in o.params),
        ("The result should be true or false: write the inequality itself, with `<`.",
         lambda o: np.asarray(value(o, _x, _y, p=2.0)).dtype == bool),
        ("The set is not right. Are you using the absolute values of $x$ and $y$?",
         lambda o: all((value(o, _x, _y, p=p) == (abs(_x) ** p + abs(_y) ** p < 1)).all() for p in (0.5, 1.0, 3.0))),
        ("The set is right. Now make `p` a control from 0.5 to 8.", lambda o: control(o, "p", 0.5, 8)),
        done="At $p = 2$ it is a disc, at $p = 1$ a diamond, and as $p$ grows it fills the square. It is the unit ball "
        "of a norm only when it is convex, that is for $p \\ge 1$.",
    )


@app.cell(hide_code=True)
def _(help_):
    help_(
        "In Python the absolute value is `abs(x)`, and a power is `abs(x) ** p`.",
        """
    ball = mi.region(
        lambda x, y, p: abs(x) ** p + abs(y) ** p < 1,
        p=mi.param(2.0, (0.5, 8)),
        on=mi.plane(-1.5, 1.5),
    )
    """,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2 · Curves given by an equation

    If the result is a **real number** $g(x, y)$, the picture is the curve $g(x, y) = 0$, and the side where $g < 0$ is
    lightly shaded.

    So move everything to one side: the parabola $y = ax^2$ is the curve where $y - ax^2$ vanishes. There is no need to
    solve for $y$, and this is the point: most curves are not graphs.
    """)


@app.cell
def _(mi):
    mi.region(lambda x, y, a: y - a * x**2, a=mi.param(1.0, (-2, 2)), on=mi.plane(-2, 2))


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Exercise 2 · The folium of Descartes

    In 1638 Descartes challenged Fermat to find the tangents of the curve

    $$x^3 + y^3 = 3axy.$$

    Draw it on $[-2, 2]^2$, with $a$ a control from $0.2$ to $1.2$. Call the parameter `a` and the object `folium`.
    """)


@app.cell
def _():
    folium = ...
    folium
    return (folium,)


@app.cell(hide_code=True)
def _(check, control, folium, mi, np, value):
    _x, _y = np.random.default_rng(0).uniform(-2, 2, (2, 200))

    def _multiple(o, a):
        """Is g a constant times x^3 + y^3 - 3axy?"""
        ratio = value(o, _x, _y, a=a) / (_x**3 + _y**3 - 3 * a * _x * _y)
        return np.allclose(ratio, ratio[0]) and abs(ratio[0]) > 0

    check(
        folium,
        ("`folium` should be an object made with `mi.region(...)`.", lambda o: isinstance(o, mi.Region)),
        ("The domain should be the square `mi.plane(-2, 2)`.", lambda o: o.on == mi.plane(-2, 2)),
        ("The region needs a parameter called `a`.", lambda o: "a" in o.params),
        ("The function should return a real number that vanishes on the curve, not a comparison: move everything to "
         "one side of the equation.", lambda o: np.asarray(value(o, _x, _y, a=1.0)).dtype.kind == "f"),
        ("The function does not vanish on the right curve: try $x^3 + y^3 - 3axy$.",
         lambda o: _multiple(o, 1.0) and _multiple(o, 0.4)),
        ("The curve is right. Now make `a` a control from 0.2 to 1.2.", lambda o: control(o, "a", 0.2, 1.2)),
        done="Changing $a$ only enlarges the curve. It crosses itself at the origin, and far away it approaches the line "
        "$x + y + a = 0$.",
    )


@app.cell(hide_code=True)
def _(help_):
    help_(
        "Return `x**3 + y**3 - 3 * a * x * y`.",
        """
    folium = mi.region(
        lambda x, y, a: x**3 + y**3 - 3 * a * x * y,
        a=mi.param(0.8, (0.2, 1.2)),
        on=mi.plane(-2, 2),
    )
    """,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 3 · Subdivisions

    If the result is an **integer**, each value gets its own colour: a subdivision of the plane into cells. Three ways
    to get integers from an array:

    - add conditions: true counts as 1, so `(x > 0).astype(int) + (y > 0)` is 0, 1 or 2;
    - `np.where(condition, 1, 0)` chooses between two values, point by point;
    - `np.sign(x)` is $-1$, $0$ or $1$, and `.astype(int)` turns it into an integer.

    How many of the three numbers $x$, $y$, $x + y$ are positive?
    """)


@app.cell
def _(mi):
    mi.region(lambda x, y: (x > 0).astype(int) + (y > 0) + (x + y > 0), on=mi.plane(-1, 1))


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Exercise 3 · How many roots?

    The plane does not have to be the plane of $x$ and $y$. Let each point $(b, c)$ stand for the equation

    $$x^2 + bx + c = 0,$$

    and colour it by its **number of distinct real roots**: 0, 1 or 2. Use $-3 \le b, c \le 3$. Call the object `roots`.
    """)


@app.cell
def _():
    roots = ...
    roots
    return (roots,)


@app.cell(hide_code=True)
def _(check, mi, np, roots, value):
    _b, _c = np.random.default_rng(0).uniform(-3, 3, (2, 500))
    check(
        roots,
        ("`roots` should be an object made with `mi.region(...)`.", lambda o: isinstance(o, mi.Region)),
        ("The domain should be the square `mi.plane(-3, 3)`.", lambda o: o.on == mi.plane(-3, 3)),
        ("The function should have two variables, $b$ and $c$.", lambda o: len(o.state_names) == 2),
        ("The result should be an integer: `.astype(int)` converts an array.",
         lambda o: np.asarray(value(o, _b, _c)).dtype.kind in "iu"),
        ("The numbers are not right where there are two roots or none: look at the sign of $b^2 - 4c$.",
         lambda o: (value(o, _b, _c) == np.where(_b**2 > 4 * _c, 2, 0)).all()),
        ("Almost: on the parabola $b^2 = 4c$ there is exactly one root.",
         lambda o: (value(o, np.array([0.0, 2.0, -2.0]), np.array([0.0, 1.0, 1.0])) == 1).all()),
        done="The border between two roots and none is the parabola $b^2 = 4c$: the equations with a double root.",
    )


@app.cell(hide_code=True)
def _(help_):
    help_(
        "The number of roots is one plus the sign of the discriminant $b^2 - 4c$.",
        """
    roots = mi.region(
        lambda b, c: 1 + np.sign(b**2 - 4 * c).astype(int),
        on=mi.plane(-3, 3),
    )
    """,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 4 · Three variables: sections

    A region may depend on three variables, or more. To draw it, fix the extra ones with `mi.section`:

    ```python
    mi.section(region, name=value)
    ```

    The name is that of the variable to fix, and the value can be a control: the slider then moves the cut through the
    solid. The domain (`on=`) describes the two variables that are left. A double cone, cut by horizontal planes:
    """)


@app.cell
def _(mi):
    cone = mi.region(lambda x, y, z: x**2 + y**2 < z**2, on=mi.plane(-2, 2))
    mi.section(cone, z=mi.param(1.0, (-2, 2)))


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Exercise 4 ★ · The space of triangles

    Three positive numbers $a, b, c$ are the sides of a triangle when each one is less than the sum of the other two.
    If $m$ is the largest side, the triangle is acute when $2m^2 < a^2 + b^2 + c^2$, and obtuse when $2m^2$ is greater.

    Colour the space of all $(a, b, c)$: **0** if there is no triangle, **1** if it is acute, **2** if it is obtuse. Then cut
    it at `c`, a control from $0.2$ to $3$, and draw $0 \le a, b \le 3$. Call the section `triangles`.
    """)


@app.cell
def _():
    triangles = ...
    triangles
    return (triangles,)


@app.cell(hide_code=True)
def _(check, control, mi, np, triangles, value):
    _a, _b, _c = np.random.default_rng(0).uniform(0.05, 3, (3, 800))
    _triangle = (_a < _b + _c) & (_b < _a + _c) & (_c < _a + _b)
    _obtuse = 2 * np.maximum(np.maximum(_a, _b), _c) ** 2 > _a**2 + _b**2 + _c**2

    def _kinds(o, where):
        """The colours at the triples selected by ``where``."""
        return np.array([int(np.ravel(value(o, np.array([a]), np.array([b]), c=c))[0])
                         for a, b, c in zip(_a[where][:150], _b[where][:150], _c[where][:150])])

    check(
        triangles,
        ("`triangles` should be a section of a region: `mi.section(mi.region(...), c=...)`.",
         lambda o: isinstance(o, mi.Region)),
        ("The domain should be $0 \\le a, b \\le 3$: `mi.plane(0, 3)`.", lambda o: o.on == mi.plane(0, 3)),
        ("Cut the region at the variable called `c`: `mi.section(region, c=...)`.",
         lambda o: "c" in o.params and len(o.state_names) == 2),
        ("The result should be an integer.", lambda o: o.data()["kind"] == "partition"),
        ("Some triples that are not triangles do not have the value 0.", lambda o: (_kinds(o, ~_triangle) == 0).all()),
        ("Some acute triangles do not have the value 1.", lambda o: (_kinds(o, _triangle & ~_obtuse) == 1).all()),
        ("Some obtuse triangles do not have the value 2.", lambda o: (_kinds(o, _triangle & _obtuse) == 2).all()),
        ("The colours are right. Now make `c` a control from 0.2 to 3.", lambda o: control(o, "c", 0.2, 3)),
        done="The borders between acute and obtuse are the right triangles: the circle $a^2 + b^2 = c^2$ and the two "
        "hyperbolas $a^2 + c^2 = b^2$, $b^2 + c^2 = a^2$.",
    )


@app.cell(hide_code=True)
def _(help_):
    help_(
        "Write a function of `a`, `b`, `c` with `def`. Compute the largest side with `np.maximum`, used twice, and choose the value with `np.where(is_triangle, np.where(is_obtuse, 2, 1), 0)`.",
        """
    def kind_of_triangle(a, b, c):
        m = np.maximum(np.maximum(a, b), c)
        is_triangle = (a < b + c) & (b < a + c) & (c < a + b)
        is_obtuse = 2 * m**2 > a**2 + b**2 + c**2
        return np.where(is_triangle, np.where(is_obtuse, 2, 1), 0)

    sides = mi.region(kind_of_triangle, on=mi.plane(0, 3))
    triangles = mi.section(sides, c=mi.param(1.5, (0.2, 3)))
    """,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## What you can do now

    - draw a set, a curve or a subdivision with `mi.region`: true or false, a real number, an integer;
    - let a point of the plane stand for something else: an equation, a triangle;
    - cut a region of three variables with `mi.section`.

    **To go on:** `on=mi.integers(1, 200)` gives the function an array of whole numbers, and the picture is a barcode.
    Which numbers are sums of two squares? Can you see why none of them leaves remainder 3 when divided by 4?

    **Next:** [Lesson 3 · Iteration](https://profconradi.github.io/mathillustrator/course-03-iteration.html), or `course/03_iteration.py` in the repository.
    """)


if __name__ == "__main__":
    app.run()
