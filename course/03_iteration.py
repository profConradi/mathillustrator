# /// script
# requires-python = ">=3.11"
# dependencies = ["marimo>=0.26,<0.27", "numpy", "mathillustrator"]
#
# [tool.uv.sources]
# mathillustrator = { path = "..", editable = true }
# ///

import marimo

__generated_with = "0.26.0"
app = marimo.App(width="medium", app_title="Course 3 · Iteration · MathIllustrator")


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
    # Lesson 3 · Iteration

    Apply a function, then apply it again to the result, and so on: $x_{n+1} = T(x_n)$. `mi.iterate` takes the function
    $T$ and shows what happens to the starting values.

    **First run the whole notebook**, with the ▶ button at the bottom right. Then replace each `...` and run its cell.

    ## 1 · Cobwebs

    ```python
    mi.iterate(T, seeds=[...], on=mi.interval(a, b), name=value, ...)
    ```

    - **`T`** is the function to repeat. Keywords are its parameters, as in `mi.map`.
    - **`seeds=`** is the list of starting values $x_0$.
    - With one real variable the picture is a *cobweb*. It shows the graph of $T$ and the diagonal $y = x$; from $x_0$
      go up to the graph, across to the diagonal, up or down to the graph again... Each turn is one step.

    The orbit can settle only where the graph meets the diagonal, because there $T(x) = x$. Press the cosine key of a
    calculator again and again, and this is what you see:
    """)


@app.cell
def _(mi, np):
    mi.iterate(lambda x: np.cos(x), seeds=[0.1], on=mi.interval(0, 1.5))


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Exercise 1 · Square roots in Babylon

    To find $\sqrt a$, take a guess $x$. If $x$ is too large then $a/x$ is too small, so the mean of the two is a better
    guess:

    $$x_{n+1} = \frac12\left(x_n + \frac{a}{x_n}\right).$$

    Draw the cobweb on the interval $[0.3, 5]$ from the seed $x_0 = 4$, with $a$ a control from $0.5$ to $9$. Call the
    parameter `a` and the object `babylon`.
    """)


@app.cell
def _():
    babylon = ...
    babylon
    return (babylon,)


@app.cell(hide_code=True)
def _(babylon, check, control, mi, np, value):
    _x = np.linspace(0.4, 5, 50)
    check(
        babylon,
        ("`babylon` should be an object made with `mi.iterate(...)`.", lambda o: isinstance(o, mi.Iterate)),
        ("The domain should be the interval from 0.3 to 5.", lambda o: o.on == mi.interval(0.3, 5)),
        ("The map needs a parameter called `a`.", lambda o: "a" in o.params),
        ("The function is not right: it should give the mean of $x$ and $a/x$.",
         lambda o: all(np.allclose(value(o, _x, a=a), (_x + a / _x) / 2) for a in (1.0, 2.0, 7.0))),
        ("The function is right. Start from 4: `seeds=[4.0]`.", lambda o: np.allclose(o.orbits(steps=1)[0], 4)),
        ("Now make `a` a control from 0.5 to 9.", lambda o: control(o, "a", 0.5, 9)),
        done="The graph is flat where it meets the diagonal. That is why a few steps are enough: near the root, every step "
        "doubles the number of correct digits.",
    )


@app.cell(hide_code=True)
def _(help_):
    help_(
        "The function is `(x + a / x) / 2`; the seeds are a list, even when there is only one.",
        """
    babylon = mi.iterate(
        lambda x, a: (x + a / x) / 2,
        a=mi.param(2.0, (0.5, 9)),
        seeds=[4.0],
        on=mi.interval(0.3, 5),
    )
    """,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2 · Maps of the integers

    With `on=mi.integers(lo, hi)` and no seeds, **every** integer of the range is a starting value. On a finite set an
    orbit must sooner or later repeat, so it ends in a cycle. The picture shows how many steps each integer takes to get
    there, with a colour for each cycle; the title lists the cycles.

    Two rules: `T` receives an array of integers, and it must return integers (`//` is the integer division, `%` the
    remainder). Squaring, and keeping the last two digits:
    """)


@app.cell
def _(mi):
    mi.iterate(lambda n: n**2 % 100, on=mi.integers(0, 99))


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Exercise 2 · Kaprekar's routine

    Take a number of four digits, for instance 3524. Write its digits in decreasing order, 5432, then in increasing order,
    2345, and subtract: 3087. Repeat. (Shorter numbers are filled with zeros: 18 is 0018, which gives $8100 - 0018$.)

    What happens to all the numbers from 1 to 9999? Call the object `kaprekar`.

    The two functions below are for you: `digits(n)` gives the four digits along the first axis, smallest place first, and
    `number(d)` goes back. `np.sort(d, axis=0)` sorts the digits of every number, in increasing order, and `d[::-1]` reverses
    them.
    """)


@app.cell
def _(np):
    def digits(n):
        """The digits of n as four rows: units, tens, hundreds, thousands."""
        return np.stack([n // 10**k % 10 for k in range(4)])

    def number(d):
        """The number with units d[0], tens d[1], hundreds d[2], thousands d[3]."""
        return d[0] + 10 * d[1] + 100 * d[2] + 1000 * d[3]

    number(np.sort(digits(np.array([3524, 18])), axis=0))


@app.cell
def _():
    kaprekar = ...
    kaprekar
    return (kaprekar,)


@app.cell(hide_code=True)
def _(check, kaprekar, mi, np, value):
    def _routine(n):
        d = np.sort(np.stack([n // 10**k % 10 for k in range(4)]), axis=0)
        weights = 10 ** np.arange(4)
        return weights @ d - weights @ d[::-1]

    _n = np.arange(1, 10000)
    check(
        kaprekar,
        ("`kaprekar` should be an object made with `mi.iterate(...)`.", lambda o: isinstance(o, mi.Iterate)),
        ("The domain should be the integers from 1 to 9999.", lambda o: o.on == mi.integers(1, 9999)),
        ("The map should return integers.", lambda o: np.asarray(value(o, _n)).dtype.kind in "iu"),
        ("The sign is wrong: subtract the number with increasing digits from the one with decreasing digits.",
         lambda o: not (value(o, _n) == -_routine(_n)).all()),
        ("The map is not right. It should send 3524 to 3087, and 18 to 8082.",
         lambda o: (value(o, _n) == _routine(_n)).all()),
        done="Every number ends at 6174, in at most 7 steps, except those with four equal digits, which give 0. "
        "Nobody needs to check the numbers one by one: the picture has checked them all.",
    )


@app.cell(hide_code=True)
def _(help_):
    help_(
        "Sort the digits once: `d = np.sort(digits(n), axis=0)`. The largest digit is then in the last row, the place of the thousands, so `number(d)` is already the number with decreasing digits.",
        """
    def routine(n):
        d = np.sort(digits(n), axis=0)
        return number(d) - number(d[::-1])

    kaprekar = mi.iterate(routine, on=mi.integers(1, 9999))
    """,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 3 · When the behaviour depends on a parameter

    An orbit may settle at one value, or jump for ever between 2, 4... values, or never repeat. The library can measure
    it: an *invariant* takes an object and returns a number.

    | | |
    |---|---|
    | `mi.period(obj)` | the period of the cycle that the orbit reaches (`nan` if there is none) |
    | `mi.lyapunov(obj)` | the Lyapunov exponent: negative if nearby orbits come together, positive if they separate (chaos) |
    | `obj.at(a=2.0)` | the same object, with the parameter `a` set to 2 |

    Move the slider of this map, and compare with the periods computed in the next cell:
    """)


@app.cell
def _(mi, np):
    sine = mi.iterate(lambda x, a: a * np.sin(x), a=mi.param(2.0, (0.5, 3.1)), seeds=[0.5], on=mi.interval(0, np.pi))
    sine
    return (sine,)


@app.cell
def _(mi, sine):
    {a: mi.period(sine.at(a=a)).item() for a in (2.0, 2.4, 2.7, 3.0)}


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Exercise 3 · A population that regulates itself

    In the model of Ricker (1954) a population of size $x$ grows when it is small and shrinks when it is crowded:

    $$x_{n+1} = x_n\, e^{\,r(1 - x_n)}.$$

    Draw the cobweb on $[0, 4]$ from the seed $0.5$, with the growth rate $r$ a control from $1$ to $3.5$. Call the
    parameter `r` and the object `ricker`. The equilibrium is always $x = 1$: for which $r$ does the population reach it?
    """)


@app.cell
def _():
    ricker = ...
    ricker
    return (ricker,)


@app.cell(hide_code=True)
def _(check, control, mi, np, ricker, value):
    _x = np.linspace(0, 4, 50)
    check(
        ricker,
        ("`ricker` should be an object made with `mi.iterate(...)`.", lambda o: isinstance(o, mi.Iterate)),
        ("The domain should be the interval from 0 to 4.", lambda o: o.on == mi.interval(0, 4)),
        ("The map needs a parameter called `r`.", lambda o: "r" in o.params),
        ("The function is not right: compare it with $x\\,e^{r(1-x)}$.",
         lambda o: all(np.allclose(value(o, _x, r=r), _x * np.exp(r * (1 - _x))) for r in (1.0, 2.5))),
        ("The function is right. Start from 0.5.", lambda o: np.allclose(o.orbits(steps=1)[0], 0.5)),
        ("Now make `r` a control from 1 to 3.5.", lambda o: control(o, "r", 1, 3.5)),
        done="The population settles at 1 as long as $r < 2$. There the slope of the graph at the equilibrium, $1 - r$, "
        "passes $-1$, and the population begins to alternate between a good year and a bad one.",
    )


@app.cell(hide_code=True)
def _(help_):
    help_(
        "The exponential is `np.exp`. The function is `x * np.exp(r * (1 - x))`.",
        """
    ricker = mi.iterate(
        lambda x, r: x * np.exp(r * (1 - x)),
        r=mi.param(1.8, (1, 3.5)),
        seeds=[0.5],
        on=mi.interval(0, 4),
    )
    """,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 4 · All the parameters at once: atlases

    ```python
    mi.atlas(obj, invariant, over="a")
    ```

    An *atlas* computes an invariant for every value of a parameter, over the range of its slider. Write the invariant
    without calling it: `mi.period`, not `mi.period(...)`. Besides the two above there is `mi.attractor`: the set of values
    the orbit keeps visiting after a long time.

    `mi.compare(first, second, ...)` puts objects side by side. They share their controls: **click on the atlas** and the
    cobweb moves to that value of `a`.
    """)


@app.cell
def _(mi, sine):
    mi.compare(mi.atlas(sine, mi.period, over="a"), sine)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Exercise 4 ★ · The road to chaos

    For the population of exercise 3 (finish it first: you need `ricker`), put side by side, in this order,

    1. the atlas of the **attractor** over $r$;
    2. the atlas of the **Lyapunov exponent** over $r$.

    Call the result `chaos`. Where the exponent touches zero, what happens to the attractor?
    """)


@app.cell
def _():
    chaos = ...
    chaos
    return (chaos,)


@app.cell(hide_code=True)
def _(chaos, check, mi, np, value):
    check(
        chaos,
        ("`chaos` should put two objects side by side: `mi.compare(..., ...)`.",
         lambda o: isinstance(o, mi.Compare) and len(o.objs) == 2),
        ("Both objects should be atlases.", lambda o: all(isinstance(a, mi.Atlas) for a in o.objs)),
        ("Both atlases should be about the map of exercise 3, `ricker`.",
         lambda o: all(np.isclose(value(a.obj, 2.0, r=1.5), 2 * np.exp(-1.5)) for a in o.objs)),
        ("Both atlases should be over the parameter `r`.", lambda o: all(a.names == ["r"] for a in o.objs)),
        ("The first atlas should show the attractor: `mi.attractor`.",
         lambda o: getattr(o.objs[0].invariant, "name", "") == "attractor"),
        ("The second atlas should show the Lyapunov exponent: `mi.lyapunov`.",
         lambda o: getattr(o.objs[1].invariant, "name", "") == "lyapunov"),
        done="One value splits into 2, then 4, then 8, at distances that shrink by a factor close to 4.669: at each "
        "splitting the exponent touches zero. Beyond $r \\approx 2.69$ it is mostly positive. The windows where it dips "
        "below zero are periodic again: the widest, near $r = 3.1$, has period 3.",
    )


@app.cell(hide_code=True)
def _(help_):
    help_(
        "Make two atlases of `ricker`, both with `over=\"r\"`, and pass them to `mi.compare`.",
        """
    chaos = mi.compare(
        mi.atlas(ricker, mi.attractor, over="r"),
        mi.atlas(ricker, mi.lyapunov, over="r"),
    )
    """,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## What you can do now

    - follow an orbit on a cobweb, and all the integers at once;
    - measure the long-time behaviour with `mi.period`, `mi.lyapunov` and `mi.attractor`;
    - see a whole family of maps with `mi.atlas`, next to one of its members with `mi.compare`.

    **To go on:** does Kaprekar's routine work with three digits? And with five? Write a version with `range(5)`.

    **Next:** [Lesson 4 · Dynamics in the plane](https://profconradi.github.io/mathillustrator/course-04-planar-dynamics.html), or `course/04_planar_dynamics.py` in the repository.
    """)


if __name__ == "__main__":
    app.run()
