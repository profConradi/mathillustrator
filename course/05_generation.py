# /// script
# requires-python = ">=3.11"
# dependencies = ["marimo>=0.26,<0.27", "numpy", "mathillustrator"]
#
# [tool.uv.sources]
# mathillustrator = { path = "..", editable = true }
# ///

import marimo

__generated_with = "0.26.0"
app = marimo.App(width="medium", app_title="Course 5 · Generation · MathIllustrator")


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

    return control, value


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Lesson 5 · Generation

    Some objects have no formula, but they have a *recipe*: a small rule, applied many times. `mi.generate` takes the rule,
    and the kind of rule decides how it is used.

    | the rule is | it is applied to |
    |---|---|
    | a function of the neighbouring cells | a row of cells, one generation after the other |
    | a text such as `"F -> F+F"` | a word, then drawn by a turtle |
    | a list of functions of $z$ | the points of a set |

    **First run the whole notebook**, with the ▶ button at the bottom right. Then replace each `...` and run its cell.

    ## 1 · Rows of cells

    ```python
    mi.generate(lambda l, c, r: ..., depth=rows)
    ```

    The first row is all 0 except for a 1 in the middle. Each new cell is computed from the three above it: `l` (left), `c`
    (centre), `r` (right), which are whole numbers. Time runs downwards, and `depth=` is the number of rows. Other arguments
    are parameters, as usual. Here a cell can have four states:
    """)


@app.cell
def _(mi):
    mi.generate(lambda l, c, r, a: (l + a * c + r) % 4, a=mi.param(2, (0, 3), integer=True), depth=100)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Exercise 1 · Pascal's triangle, in colour

    In Pascal's triangle each number is the sum of the two above it. Draw its remainders modulo $m$: the cell in the
    middle plays no part, because the rows are shifted by half a step.

    Let $m$ be a control on whole numbers from 2 to 7, and draw at least 64 rows. Call the parameter `m` and the object
    `pascal`. What is special about $m = 2, 3, 5, 7$, compared with $4$ and $6$?
    """)


@app.cell
def _():
    pascal = ...
    pascal
    return (pascal,)


@app.cell(hide_code=True)
def _(check, control, mi, np, pascal, value):
    _l, _c, _r = np.random.default_rng(0).integers(0, 2, (3, 60))
    check(
        pascal,
        ("`pascal` should be an object made with `mi.generate(...)`.", lambda o: isinstance(o, mi.Generate)),
        ("The rule should be a function of three cells, `l, c, r`.", lambda o: o.kind == "cells" and len(o.state_names) == 3),
        ("The rule needs a parameter called `m`.", lambda o: "m" in o.params),
        ("The rule is not right: it is the sum of the left and right cells, modulo $m$.",
         lambda o: all((value(o, _l * (m - 1), _c, _r, m=m) == (_l * (m - 1) + _r) % m).all() for m in (2, 3, 6))),
        ("The rule is right. Draw at least 64 rows: `depth=64`.", lambda o: len(o.data()["cells"]) >= 64),
        ("Now make `m` a control on whole numbers from 2 to 7.", lambda o: control(o, "m", 2, 7, integer=True)),
        done="When $m$ is prime the triangle repeats itself at scales $m, m^2, m^3, \\dots$ (a theorem of Lucas). For "
        "$m = 4$ and $m = 6$ the pattern is a mixture: 6 shows the triangles of 2 and of 3 together.",
    )


@app.cell(hide_code=True)
def _(help_):
    help_(
        "The remainder is `%`. The rule must accept `c` even if it does not use it.",
        """
    pascal = mi.generate(
        lambda l, c, r, m: (l + r) % m,
        m=mi.param(3, (2, 7), integer=True),
        depth=81,
    )
    """,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2 · Words and turtles

    ```python
    mi.generate("F -> F-F++F-F", start="F", depth=4, angle=60)
    ```

    Start from the word `F`. At each step, replace every letter that has a rule with the right-hand side of its rule.
    After `depth` steps a turtle reads the word:

    | `F`, `G` | `f` | `+`, `-` | `[`, `]` | other letters |
    |---|---|---|---|---|
    | step forward, drawing | step, without drawing | turn by `angle` degrees, to either side | save, go back | ignored |

    Several rules are separated by `;`. The letters that the turtle ignores are useful: they remember what to do at the next
    step, without drawing anything. `depth` can be a slider:
    """)


@app.cell
def _(mi):
    mi.generate("F -> F-F++F-F", start="F", depth=mi.param(3, (0, 5), integer=True), angle=60)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Exercise 2 · Hilbert's curve

    In 1891 Hilbert described a curve that visits every cell of a square. It can be drawn with two letters that the
    turtle ignores, `L` and `R`, one the mirror image of the other. `L` is replaced by

    > turn `+`, do `R`, step, turn `-`, do `L`, step, do `L`, turn `-`, step, do `R`, turn `+`

    and `R` by the same with `L` and `R` exchanged, and `+` and `-` exchanged. All the angles are right angles.

    Start from `L`, with the depth a control on whole numbers from 1 to 6. Call the object `hilbert`.
    """)


@app.cell
def _():
    hilbert = ...
    hilbert
    return (hilbert,)


@app.cell(hide_code=True)
def _(check, control, hilbert, mi, np):
    def _visits_the_square(o, depth=3):
        """Does the curve visit each cell of a 2^depth grid once, with steps of length 1?"""
        path = o.at(depth=depth).data()["lines"]
        cells = {(round(x), round(y)) for x, y in path}
        steps = np.hypot(*np.diff(path, axis=0).T)
        return len(path) == len(cells) == 4**depth and np.allclose(steps, 1)

    check(
        hilbert,
        ("`hilbert` should be an object made with `mi.generate(...)`.", lambda o: isinstance(o, mi.Generate)),
        ("The rules should be a text: `\"L -> ...; R -> ...\"`.", lambda o: o.kind == "rewrite"),
        ("The first word should be `L`: `start=\"L\"`.", lambda o: o.values()["start"] == "L"),
        ("The turtle should turn by 90 degrees: `angle=90`.", lambda o: o.values()["angle"] == 90),
        ("There should be a rule for each of the two letters.",
         lambda o: {r.split("->")[0].strip() for r in o.values()["rules"].split(";") if "->" in r} >= {"L", "R"}),
        ("The curve does not visit every cell of the square exactly once. Check the two rules letter by letter: each has "
         "three steps `F`, and the second is the first with `L`/`R` and `+`/`-` exchanged.", _visits_the_square),
        ("The curve is right. Now make the depth a control on whole numbers from 1 to 6.",
         lambda o: control(o, "depth", 1, 6, integer=True)),
        done="At depth $n$ the curve visits the $4^n$ cells of a square, each one once, moving only between neighbours. "
        "In the limit, it is a continuous curve that fills the square.",
    )


@app.cell(hide_code=True)
def _(help_):
    help_(
        "The rule for `L` is `L -> +RF-LFL-FR+`. Exchange the letters and the signs to get the rule for `R`.",
        """
    hilbert = mi.generate(
        "L -> +RF-LFL-FR+; R -> -LF+RFR+FL-",
        start="L",
        depth=mi.param(4, (1, 6), integer=True),
        angle=90,
    )
    """,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 3 · Maps that shrink

    ```python
    mi.generate([f, g, ...], on=mi.plane(...))
    ```

    If every function of the list brings points closer together, there is exactly one closed and bounded set $S$ made of its
    own images: $S = f(S) \cup g(S) \cup \dots$ That set is the picture. Each colour is the image of one function, so it is a
    small copy of the whole.

    Four maps, towards the four corners of a square. Each one divides the distances by 3:
    """)


@app.cell
def _(mi):
    mi.generate(
        [lambda z: z / 3, lambda z: (z + 2) / 3, lambda z: (z + 2j) / 3, lambda z: (z + 2 + 2j) / 3],
        on=mi.plane(-0.1, 1.1),
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Exercise 3 · A curious way to write numbers

    In base 2, the numbers $0.d_1 d_2 d_3\dots$ with digits 0 and 1 fill the interval $[0, 1]$. To put one more digit in
    front, add it and divide by the base: $x \mapsto (x + d)/2$. So the interval is made of two copies of itself, one for each
    first digit.

    Now take as base the complex number $b = -1 + i$, with the same digits 0 and 1. Which set do the numbers
    $0.d_1 d_2 d_3 \dots$ fill? Draw it on $[-1.5, 1.5]^2$ and call it `fractions`.
    """)


@app.cell
def _():
    fractions = ...
    fractions
    return (fractions,)


@app.cell(hide_code=True)
def _(check, fractions, mi, np):
    _z = np.random.default_rng(0).normal(size=(20, 2)) @ np.array([1, 1j])

    def _maps(o, **params):
        return [f(_z, **params) for f in o._maps]

    def _has(maps, target):
        return any(np.allclose(m, target) for m in maps)

    check(
        fractions,
        ("`fractions` should be an object made with `mi.generate(...)`.", lambda o: isinstance(o, mi.Generate)),
        ("The rule should be a list of functions of $z$, one for each digit.", lambda o: o.kind == "maps"),
        ("There should be two functions, one for the digit 0 and one for the digit 1.", lambda o: len(_maps(o)) == 2),
        ("The digit 0 should give the map $z \\mapsto z / b$ with $b = -1 + i$.",
         lambda o: _has(_maps(o), _z / (-1 + 1j))),
        ("The digit 1 should give the map $z \\mapsto (z + 1) / b$.", lambda o: _has(_maps(o), (_z + 1) / (-1 + 1j))),
        ("The maps are right. The domain should be the square `mi.plane(-1.5, 1.5)`.",
         lambda o: o.on == mi.plane(-1.5, 1.5)),
        done="This is the *twindragon*. Its area is 1, and its translates by the Gaussian integers $m + ni$ tile the "
        "plane. In base $-1 + i$ every complex number can be written with 0 and 1 alone, without a sign.",
    )


@app.cell(hide_code=True)
def _(help_):
    help_(
        "Two functions: `z / b` for the digit 0 and `(z + 1) / b` for the digit 1. Write $b$ as `(-1 + 1j)`.",
        """
    b = -1 + 1j
    fractions = mi.generate(
        [lambda z: z / b, lambda z: (z + 1) / b],
        on=mi.plane(-1.5, 1.5),
    )
    """,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 4 · Families of fractals

    The functions of the list may have parameters: they are arguments after $z$, and their values are passed by name, as in
    every other constructor. All the functions share them, and each one takes those it needs.

    Three maps towards the corners of a triangle, with the same ratio `s`. Above which value do the three copies touch?
    """)


@app.cell
def _(mi):
    mi.generate(
        [lambda z, s: s * z, lambda z, s: s * z + (1 - s), lambda z, s: s * z + 1j * (1 - s)],
        s=mi.param(0.4, (0.2, 0.7)),
        on=mi.plane(-0.1, 1.1),
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Exercise 4 ★ · One piece or dust?

    For a complex number $c$ with $|c| < 1$ consider the two maps

    $$z \mapsto cz - 1, \qquad z \mapsto cz + 1.$$

    Draw their set on $[-4, 4]^2$, with $c$ a point to drag, starting at $0.2 + 0.6i$ and limited to the square of side 1.4
    centred at the origin: `mi.param(0.2 + 0.6j, mi.plane(-0.7, 0.7))`. Call the parameter `c` and the object `pair`.

    Then explore: for which $c$ is the set in one piece, and for which is it dust?
    """)


@app.cell
def _():
    pair = ...
    pair
    return (pair,)


@app.cell(hide_code=True)
def _(check, mi, np, pair):
    _z = np.random.default_rng(1).normal(size=(20, 2)) @ np.array([1, 1j])

    def _images(o, c):
        return [f(_z, c=c) for f in o._maps]

    check(
        pair,
        ("`pair` should be an object made with `mi.generate(...)`.", lambda o: isinstance(o, mi.Generate)),
        ("The rule should be a list of two functions of $z$ and `c`.", lambda o: o.kind == "maps" and len(o._maps) == 2),
        ("The set needs a parameter called `c`, passed by name.", lambda o: "c" in o.params),
        ("The maps are not right: compare them with $cz - 1$ and $cz + 1$.",
         lambda o: all(any(np.allclose(m, c * _z + d) for m in _images(o, c)) for c in (0.5j, 0.3 + 0.4j) for d in (-1, 1))),
        ("The maps are right. The domain should be the square `mi.plane(-4, 4)`.", lambda o: o.on == mi.plane(-4, 4)),
        ("Now make `c` a point to drag: `mi.param(0.2 + 0.6j, mi.plane(-0.7, 0.7))`.",
         lambda o: isinstance(o.params["c"], mi.Param) and o.params["c"].kind == "complex"),
        done="If $|c| < 1/2$ the two copies are too small to touch, and the set is dust. If $|c| > 1/\\sqrt2$ it is always in "
        "one piece. For $c = \\frac{1+i}{2}$ you get the twindragon again. In between it depends on $c$, in an intricate way: the set of good values is the *Mandelbrot set for "
        "pairs of linear maps* of Barnsley and Harrington (1985).",
    )


@app.cell(hide_code=True)
def _(help_):
    help_(
        "The list is `[lambda z, c: c * z - 1, lambda z, c: c * z + 1]`; pass `c=mi.param(...)` by name.",
        """
    pair = mi.generate(
        [lambda z, c: c * z - 1, lambda z, c: c * z + 1],
        c=mi.param(0.2 + 0.6j, mi.plane(-0.7, 0.7)),
        on=mi.plane(-4, 4),
    )
    """,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## What you can do now

    - grow a pattern row by row, from a rule on neighbouring cells;
    - write a curve as rules on words, with letters that only remember;
    - draw the set made of its own images, for a whole family of maps.

    **To go on:** in exercise 3 change the base to $1 + i$, or use $b = -2 + i$ with the digits 0, 1, 2, 3, 4.

    **Next:** [Lesson 6 · Chance](https://profconradi.github.io/mathillustrator/course-06-chance.html), or `course/06_chance.py` in the repository.
    """)


if __name__ == "__main__":
    app.run()
