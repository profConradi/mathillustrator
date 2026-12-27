import marimo

__generated_with = "0.26.0"
app = marimo.App(width="medium", app_title="Agents · MathIllustrator")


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
    [MathIllustrator](index.html) · [Getting started](getting-started.html) · [Concepts](concepts.html) · [Maps and regions](maps-and-regions.html) · [Dynamics](dynamics.html) · [Generation](generation.html) · [Random and relations](random-and-relations.html) · [Operators](operators.html) · [Colours](colours.html) · **Agents** · [Course](course.html) · [Reference](reference.html) · [Gallery](gallery.html)

    *This page runs in your browser: every picture is computed here, in Python compiled to WebAssembly.
    To change the code, open the [editable version](agents.edit.html) and press ▶ (run all).*
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Describing objects for agents

    A picture is not readable by a language model. `obj.describe()` is: a compact text with what the object
    is and what it shows, meant for an agent working in the notebook (marimo pair, or the chat's code mode)
    that wants to read the screen and propose the next exploration.

    It contains:

    - the **definition** as written (the text of the lambda, the source of the function, or the formula), the variables
      and the domain;
    - the **parameters**, with their current values and controls (kind, range);
    - what is **drawn** (domain colouring, fate of the plane, cobweb, chords, ...);
    - a **summary** of the evaluation at the current values — zeros and poles, attractors and their basins,
      cycles, area and components, sample moments, degrees and spectrum, the regimes and jumps of an atlas;
    - the **invariants that apply**, i.e. the explorations within reach.

    Composites (atlas, compare, animate, ...) describe their parts; an object already described is not
    repeated. Move `c` below and the description follows. (`c` is defined in a cell of its own: marimo re-runs
    the cells that use a control, never the cell that defines it.)
    """)


@app.cell
def _(mi):
    c = mi.param(-0.75 + 0.1j)  # in a cell of its own, so that the description below also re-runs
    return (c,)


@app.cell
def _(c, mi):
    rational = mi.map(lambda z, c: (z**3 - 1) / (z**2 + c), c=c, on=mi.plane(-2, 2))
    rational
    return (rational,)


@app.cell
def _(rational):
    rational.describe()
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    An atlas lists the regimes of its curve, and describes the object at the marker:
    """)


@app.cell
def _(mi):
    r = mi.param(3.5, (2.5, 4.0))
    return (r,)


@app.cell
def _(mi, r):
    bifurcation = mi.atlas(mi.iterate(lambda x, r: r * x * (1 - x), r=r, on=mi.interval(0, 1)), mi.attractor, over="r")
    bifurcation
    return (bifurcation,)


@app.cell
def _(bifurcation):
    bifurcation.describe()
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Text and data

    A description is a `str` (`mi.Description`), and also carries the same content as plain Python data:

    - `d.facts` — nested dictionaries and lists, for an agent that works in code;
    - `d.json()` — the same as JSON (complex numbers as strings, `"-0.75+0.1j"`).
    """)


@app.cell
def _(rational):
    d = rational.describe()
    {"summary": d.facts["summary"], "json starts with": d.json()[:60]}
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Limits

    Statistics are computed on modest grids (128 × 128 on a plane) at the current parameters; for an
    atlas, on the same grid the atlas is drawn with, so a displayed atlas is described from the cache. A
    statistic that fails is reported as `unavailable: ...` rather than raising. The description does not
    include pan and zoom in the browser, the rotation of a 3D scene, or the frame an animation is showing:
    it describes the home view.
    """)


if __name__ == "__main__":
    app.run()
