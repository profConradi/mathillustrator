import marimo

__generated_with = "0.26.0"
app = marimo.App(width="medium", app_title="Getting started · MathIllustrator")


@app.cell(hide_code=True)
async def _():
    # Setup. In the browser (WebAssembly) this installs MathIllustrator from the site.
    import sys

    import marimo as mo
    import numpy as np

    if sys.platform == "emscripten":
        import micropip

        await micropip.install(str(mo.notebook_location() / "public" / "mathillustrator-0.1.2-py3-none-any.whl"))
    import mathillustrator as mi
    return mi, mo, np


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    [MathIllustrator](index.html) · **Getting started** · [Concepts](concepts.html) · [Maps and regions](maps-and-regions.html) · [Dynamics](dynamics.html) · [Generation](generation.html) · [Random and relations](random-and-relations.html) · [Operators](operators.html) · [Colours](colours.html) · [Agents](agents.html) · [Course](course.html) · [Reference](reference.html) · [Gallery](gallery.html)

    *This page runs in your browser: every picture is computed here, in Python compiled to WebAssembly.
    To change the code, open the [editable version](getting-started.edit.html) and press ▶ (run all).*
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Getting started

    MathIllustrator draws a mathematical object from its definition. You write a Python function and a
    domain; the library chooses the picture, turns the parameters into controls, and keeps the picture
    responsive while you zoom and drag. It runs inside [marimo](https://marimo.io) notebooks.

    ## Install

    ```
    pip install mathillustrator      # or: uv add mathillustrator
    ```

    It needs Python ≥ 3.11, marimo 0.26, NumPy ≥ 2 and Pillow. To write definitions as formulas, install
    `mathillustrator[sympy]`. Then, in a notebook:

    ```python
    import mathillustrator as mi
    ```

    ## A first object

    A complex function on a square of the complex plane. The parameter `c` is declared with `mi.param`
    and passed by name; because its value is complex, it is a point you can drag.
    """)


@app.cell
def _(mi):
    c = mi.param(-0.75 + 0.1j)
    mi.map(lambda z, c: (z**3 - 1) / (z**2 + c), c=c, on=mi.plane(-2, 2))
    return (c,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    The picture is a *domain colouring*: the hue is the argument of $f(z)$, the bands are levels of
    $\log_2 |f(z)|$. All hues meet at zeros and poles: going counter-clockwise around a simple zero the
    argument increases through every hue once; around a simple pole it decreases.

    In every picture: **scroll** to zoom, **drag** to pan, **double-click** to reset, and drag the white
    points (complex parameters). The status line shows the coordinates under the cursor.

    ## The same parameter, another object

    Iterating $z \mapsto z^2 + c$ instead of evaluating a function draws the fate of every point: escape
    time outside, the filled Julia set in black. It uses the same `c`, so dragging `c` above redraws both.
    """)


@app.cell
def _(c, mi):
    julia = mi.iterate(lambda z, c: z**2 + c, c=c, on=mi.plane(-1.6, 1.6))
    julia
    return (julia,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## An invariant over the parameter

    `mi.atlas` evaluates an invariant of an object for every value of a parameter. The escape time of
    the critical point $0$ over the $c$-plane is the Mandelbrot set. **Click** the atlas: `c` moves there,
    and the Julia set for that `c` appears beside it.
    """)


@app.cell
def _(julia, mi):
    mi.atlas(julia, mi.escape_time(seed=0), over={"c": mi.plane(-2.2, 0.8, -1.4, 1.4)})


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Definitions as formulas

    A definition can also be a [SymPy](https://www.sympy.org) expression. A control made with `mi.param`
    goes straight into the formula, without `c=c`; the other symbols are the variables, in alphabetical
    order (`sp.Lambda((y, x), ...)` gives another order). The picture shows the formula above it.
    """)


@app.cell
def _(c, mi):
    import sympy as sp

    z = sp.Symbol("z")
    mi.iterate(z**2 + c, on=mi.plane(-1.6, 1.6))
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## What to keep in mind

    - **Definitions are vectorised.** The function receives NumPy arrays (a whole grid at once), so write
      `np.sin(z)`, `np.where(...)` rather than `math.sin` or `if`.
    - **Arguments are matched by name.** Keyword arguments of the constructor (`c=c`) are parameters; the
      other arguments of the function are the variables, and the domain says what they are. In a formula,
      the controls are the parameters and the other symbols the variables.
    - **The output decides the picture.** A complex result is a domain colouring, a pair `(x, y)` a vector
      field, a boolean a set, three components a surface in space ([Concepts](concepts.html)).
    - **The data is always there.** `obj.data()` returns the arrays behind a picture and
      `obj.at(c=0.3j)` the same object with a parameter fixed.

    Next: [Concepts](concepts.html), or go straight to a mode — [Maps and regions](maps-and-regions.html),
    [Dynamics](dynamics.html), [Generation](generation.html), [Random and relations](random-and-relations.html).
    """)


if __name__ == "__main__":
    app.run()
