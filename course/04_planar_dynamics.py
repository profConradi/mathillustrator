# /// script
# requires-python = ">=3.11"
# dependencies = ["marimo>=0.26,<0.27", "numpy", "mathillustrator"]
#
# [tool.uv.sources]
# mathillustrator = { path = "..", editable = true }
# ///

import marimo

__generated_with = "0.26.0"
app = marimo.App(width="medium", app_title="Course 4 · Dynamics in the plane · MathIllustrator")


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
    def value(obj, *point, **params):
        """The user's function at a point, whatever the names of its variables."""
        return obj.fn(**dict(zip(obj.state_names, point)), **params)

    def control(obj, name, lo, hi, integer=False):
        """Is the parameter ``name`` a slider from lo to hi?"""
        p = obj.params[name]
        return isinstance(p, mi.Param) and np.allclose(p.range, (lo, hi)) and (p.kind == "integer") == integer

    def step(obj, x, y, **params):
        """One step of a planar map from (x, y), as two arrays; the map may be written with z or with x, y."""
        out = value(obj, x + 1j * y, **params) if len(obj.state_names) == 1 else value(obj, x, y, **params)
        return np.stack(out) if isinstance(out, (tuple, list)) else np.stack([np.real(out), np.imag(out)])

    return control, step


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Lesson 4 · Dynamics in the plane

    The same constructor as in lesson 3, `mi.iterate`, now with points that move in a plane. Without seeds it asks *what
    happens to every point?*; with seeds, *where does this one go?*

    **First run the whole notebook**, with the ▶ button at the bottom right. Then replace each `...` and run its cell.

    ## 1 · The fate of every point

    ```python
    mi.iterate(T, on=mi.plane(-2, 2), name=value, ...)
    ```

    Every point of the plane is a starting value. If its orbit runs away to infinity, the colour says how soon
    (the *escape time*). If it stays bounded, the colour is different.

    `T` can be written in two ways: as a function of $z$ that returns a complex number, or as a function of `x, y` that
    returns a pair. A complex parameter made with `mi.param` is a point to drag. Drag `c`, and zoom in with the wheel:
    """)


@app.cell
def _(mi, np):
    mi.iterate(lambda z, c: c * np.sin(z), c=mi.param(1 + 0.3j), on=mi.plane(-4, 4))


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Exercise 1 · The burning ship

    Take the most famous map, $z \mapsto z^2 + c$, and before squaring replace both coordinates with their **absolute
    values**:

    $$x + iy \;\longmapsto\; \bigl(|x| + i\,|y|\bigr)^2 + c.$$

    Draw the fate of the points of $[-2, 2]^2$, with $c$ a point to drag, starting near $-0.6 - 0.5i$. Call the parameter
    `c` and the object `ship`.
    """)


@app.cell
def _():
    ship = ...
    ship
    return (ship,)


@app.cell(hide_code=True)
def _(check, mi, np, ship, step):
    _x, _y = np.random.default_rng(0).uniform(-2, 2, (2, 100))

    def _burning(c):
        w = (abs(_x) + 1j * abs(_y)) ** 2 + c
        return np.stack([w.real, w.imag])

    check(
        ship,
        ("`ship` should be an object made with `mi.iterate(...)`.", lambda o: isinstance(o, mi.Iterate)),
        ("The domain should be the square `mi.plane(-2, 2)`.", lambda o: o.on == mi.plane(-2, 2)),
        ("To see the fate of every point, leave out `seeds=`.", lambda o: o.seeds is None),
        ("The map needs a parameter called `c`.", lambda o: "c" in o.params),
        ("This is $z^2 + c$: take the absolute values of the two coordinates first.",
         lambda o: not np.allclose(step(o, _x, _y, c=0.0), [_x**2 - _y**2, 2 * _x * _y])),
        ("The map is not right. It should send $1 - 2i$ to $(1 + 2i)^2 + c = -3 + 4i + c$.",
         lambda o: all(np.allclose(step(o, _x, _y, c=c), _burning(c)) for c in (0.0, -0.6 - 0.5j))),
        ("The map is right. Now make `c` a point to drag: `mi.param` with a complex number.",
         lambda o: isinstance(o.params["c"], mi.Param) and o.params["c"].kind == "complex"),
        done="The absolute value folds the plane along the two axes, so the picture has both symmetries, and the corners "
        "that $z^2 + c$ never has. The map is not holomorphic, and it shows.",
    )


@app.cell(hide_code=True)
def _(help_):
    help_(
        "With $z$: the coordinates are `z.real` and `z.imag`, and `1j` is $i$. With `x, y` you would return the pair `(x**2 - y**2 + c.real, 2 * abs(x * y) + c.imag)`.",
        """
    ship = mi.iterate(
        lambda z, c: (abs(z.real) + 1j * abs(z.imag)) ** 2 + c,
        c=mi.param(-0.6 - 0.5j),
        on=mi.plane(-2, 2),
    )
    """,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2 · Single orbits

    With `seeds=` the picture shows the orbits of the points you choose, each in its own colour:

    - `seeds=[(1, 0), (0, 2)]` is a fixed list of points;
    - `seeds=mi.points([(1, 0)])` is a set of points to edit on the picture: **click** to add one, **right-click** to
      remove it, drag to move it;
    - `steps=1000` is the length of the orbits.

    Here every step turns the point by the angle $\alpha$ and brings it 1% closer to the origin. The *arms* you see are
    not there: no point moves along them.
    """)


@app.cell
def _(mi, np):
    mi.iterate(
        lambda z, alpha: 0.99 * np.exp(1j * alpha) * z,
        alpha=mi.param(0.8, (0, 3.14)),
        seeds=mi.points([(1.8, 0.0)]),
        steps=400,
        on=mi.plane(-2, 2),
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Exercise 2 · The gingerbread man

    One absolute value is enough for a complicated motion:

    $$x_{n+1} = 1 - y_n + |x_n|, \qquad y_{n+1} = x_n.$$

    Draw orbits of **at least 2000 steps** on $[-10, 10]^2$, with seeds that can be added with a click. Call the object
    `ginger`. Start with $(-0.1, 0)$, then click in different places: can you find orbits that fill a region, and orbits
    that visit only a few points?
    """)


@app.cell
def _():
    ginger = ...
    ginger
    return (ginger,)


@app.cell(hide_code=True)
def _(check, ginger, mi, np, step):
    _x, _y = np.random.default_rng(0).uniform(-8, 8, (2, 100))
    check(
        ginger,
        ("`ginger` should be an object made with `mi.iterate(...)`.", lambda o: isinstance(o, mi.Iterate)),
        ("The domain should be the square `mi.plane(-10, 10)`.", lambda o: o.on == mi.plane(-10, 10)),
        ("The map is not right: the new $x$ is $1 - y + |x|$ and the new $y$ is the old $x$.",
         lambda o: np.allclose(step(o, _x, _y), [1 - _y + abs(_x), _x])),
        ("The map is right. Now give it some seeds: `seeds=mi.points([...])`.", lambda o: o.seeds is not None),
        ("The seeds are fixed. With `mi.points([...])` you can add them on the picture.",
         lambda o: isinstance(o.seeds, mi.Param)),
        ("The orbits are short: use `steps=`.", lambda o: o.steps is not None and o.steps >= 2000),
        done="The point $(1, 1)$ stays where it is. Around it there is a hexagon where every point comes back "
        "after 6 steps; outside, chaotic orbits fill the body of the gingerbread man, and cannot enter the holes.",
    )


@app.cell(hide_code=True)
def _(help_):
    help_(
        "The function returns a pair: `(1 - y + abs(x), x)`.",
        """
    ginger = mi.iterate(
        lambda x, y: (1 - y + abs(x), x),
        seeds=mi.points([(-0.1, 0.0), (1.0, 2.5)]),
        steps=3000,
        on=mi.plane(-10, 10),
    )
    """,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 3 · Continuous time

    With `flow=True` the function is not the next point but the **velocity**: $(\dot x, \dot y) = F(x, y)$. The library
    solves the differential equation and draws the trajectories of the seeds over the field of velocities. `dt=` is the time
    step (0.01 if you leave it out), and `steps=` the number of steps.

    A rotation, with damping or growth depending on the sign of $a$:
    """)


@app.cell
def _(mi):
    mi.iterate(
        lambda x, y, a: (a * x - y, x + a * y),
        a=mi.param(-0.2, (-0.5, 0.5)),
        seeds=mi.points([(1.5, 0.0)]),
        flow=True,
        on=mi.plane(-2, 2),
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Exercise 3 · Predators and prey

    In the model of Lotka and Volterra $x$ is the number of prey and $y$ the number of predators (in suitable units):

    $$\dot x = x\,(a - y), \qquad \dot y = y\,(x - 1).$$

    Without predators the prey grow at the rate $a$; without prey the predators die out. Draw trajectories for
    $0 \le x, y \le 5$, with $a$ a control from $0.5$ to $3$ and at least one seed. Call the parameter `a` and the object
    `hunt`. Is there a starting point where nothing changes?
    """)


@app.cell
def _():
    hunt = ...
    hunt
    return (hunt,)


@app.cell(hide_code=True)
def _(check, control, hunt, mi, np, step):
    _x, _y = np.random.default_rng(0).uniform(0.1, 5, (2, 100))
    check(
        hunt,
        ("`hunt` should be an object made with `mi.iterate(...)`.", lambda o: isinstance(o, mi.Iterate)),
        ("The function gives velocities, not the next point: add `flow=True`.", lambda o: o.flow),
        ("The domain should be $0 \\le x, y \\le 5$: `mi.plane(0, 5)`.", lambda o: o.on == mi.plane(0, 5)),
        ("The flow needs a parameter called `a`.", lambda o: "a" in o.params),
        ("The velocities are not right: return the pair $x(a - y)$, $y(x - 1)$.",
         lambda o: all(np.allclose(step(o, _x, _y, a=a), [_x * (a - _y), _y * (_x - 1)]) for a in (1.0, 2.0))),
        ("The field is right. Choose at least one starting point with `seeds=`.", lambda o: o.seeds is not None),
        ("Now make `a` a control from 0.5 to 3.", lambda o: control(o, "a", 0.5, 3)),
        done="Every trajectory is a closed curve around the equilibrium $(1, a)$: the populations go up and down for "
        "ever, the predators always a little late. On each curve $x - \\ln x + y - a \\ln y$ is constant.",
    )


@app.cell(hide_code=True)
def _(help_):
    help_(
        "The function returns the pair `(x * (a - y), y * (x - 1))`. Do not forget `flow=True`.",
        """
    hunt = mi.iterate(
        lambda x, y, a: (x * (a - y), y * (x - 1)),
        a=mi.param(1.0, (0.5, 3)),
        seeds=mi.points([(1.0, 2.0), (1.0, 3.0)]),
        flow=True,
        on=mi.plane(0, 5),
    )
    """,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 4 · Who wins? Basins of attraction

    Back to the fate of every point, without seeds. When there are several attractors the library finds them, and gives
    each one a colour: the points with that colour form its *basin*. A darker shade means a slower approach.

    The map $z \mapsto z(3 - z^2)/2$ has two attracting fixed points, $1$ and $-1$. Almost all the other points escape to infinity:
    """)


@app.cell
def _(mi):
    mi.iterate(lambda z: z * (3 - z**2) / 2, on=mi.plane(-2.5, 2.5))


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Exercise 4 ★ · Halley's method

    Edmond Halley, the astronomer of the comet, solved equations $f(z) = 0$ with the iteration

    $$z \;\longmapsto\; z - \frac{2\, f(z)\, f'(z)}{2\, f'(z)^2 - f(z)\, f''(z)}.$$

    Apply it to $f(z) = z^4 - 1$, which has four roots, and draw the four basins on $[-2, 2]^2$. Call the object `halley`.
    """)


@app.cell
def _():
    halley = ...
    halley
    return (halley,)


@app.cell(hide_code=True)
def _(check, halley, mi, np, step):
    _x, _y = np.random.default_rng(0).uniform(-2, 2, (2, 100))
    _z = _x + 1j * _y
    _f, _f1, _f2 = _z**4 - 1, 4 * _z**3, 12 * _z**2

    def _pair(w):
        return np.stack([w.real, w.imag])

    check(
        halley,
        ("`halley` should be an object made with `mi.iterate(...)`.", lambda o: isinstance(o, mi.Iterate)),
        ("The domain should be the square `mi.plane(-2, 2)`.", lambda o: o.on == mi.plane(-2, 2)),
        ("To see the basins, leave out `seeds=`.", lambda o: o.seeds is None),
        ("This is Newton's method, $z - f/f'$. Halley's uses the second derivative too.",
         lambda o: not np.allclose(step(o, _x, _y), _pair(_z - _f / _f1))),
        ("The map is not right. The derivatives are $f' = 4z^3$ and $f'' = 12z^2$.",
         lambda o: np.allclose(step(o, _x, _y), _pair(_z - 2 * _f * _f1 / (2 * _f1**2 - _f * _f2)))),
        done="The basins have large smooth pieces and only thin chains of islands between them: Newton's method for the "
        "same equation is much more entangled. Near a root every step triples the number of correct digits, "
        "instead of doubling it.",
    )


@app.cell(hide_code=True)
def _(help_):
    help_(
        "Write the map with `def`, and compute `f`, `f1 = 4 * z**3` and `f2 = 12 * z**2` on separate lines.",
        """
    def halley_step(z):
        f, f1, f2 = z**4 - 1, 4 * z**3, 12 * z**2
        return z - 2 * f * f1 / (2 * f1**2 - f * f2)

    halley = mi.iterate(halley_step, on=mi.plane(-2, 2))
    """,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## What you can do now

    - see the fate of a whole plane: escape times and basins;
    - follow orbits from seeds that you place with the mouse;
    - draw the trajectories of a differential equation with `flow=True`.

    **To go on:** write Newton's method for the same equation, and put it next to Halley's with `mi.compare`.

    **Next:** [Lesson 5 · Generation](https://profconradi.github.io/mathillustrator/course-05-generation.html), or `course/05_generation.py` in the repository.
    """)


if __name__ == "__main__":
    app.run()
