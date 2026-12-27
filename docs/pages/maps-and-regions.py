import marimo

__generated_with = "0.26.0"
app = marimo.App(width="medium", app_title="Maps and regions · MathIllustrator")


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
    [MathIllustrator](index.html) · [Getting started](getting-started.html) · [Concepts](concepts.html) · **Maps and regions** · [Dynamics](dynamics.html) · [Generation](generation.html) · [Random and relations](random-and-relations.html) · [Operators](operators.html) · [Colours](colours.html) · [Agents](agents.html) · [Course](course.html) · [Reference](reference.html) · [Gallery](gallery.html)

    *This page runs in your browser: every picture is computed here, in Python compiled to WebAssembly.
    To change the code, open the [editable version](maps-and-regions.edit.html) and press ▶ (run all).*
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Maps and regions

    `mi.map(f, on=...)` evaluates a function; `mi.region(p, on=...)` reads a function as a set, a partition
    or a curve. Both are drawn from what the function returns.

    ## Complex functions

    One variable on a plane is complex. The result is drawn by domain colouring: hue for the argument,
    bands for $\log_2 |f|$.
    """)


@app.cell
def _(mi):
    power = mi.param(5, (1, 12), integer=True)
    a = mi.param(0.5 + 0.5j)
    mi.map(lambda z, n, a: z**n - a / z**2, n=power, a=a, on=mi.plane(-1.6, 1.6))
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Functions and curves on an interval

    One variable on `mi.interval` is real. A real result is a graph; a complex result, or a pair
    `(x, y)`, is a parametric curve. Here the coefficients of $\gamma(t) = \sum_k a_k e^{ikt}$ are a complex
    array, so each is a point you can drag.
    """)


@app.cell
def _(mi, np):
    k = mi.param(3.0, (0.5, 10))
    mi.map(lambda x, k: np.sin(k * x) * np.exp(-x / 5), k=k, on=mi.interval(0, 20))
    return


@app.cell
def _(mi, np):
    def fourier_curve(t, coef):
        """Sum of coef[k] exp(i k t)."""
        return np.exp(1j * np.outer(t, np.arange(len(coef)))) @ coef

    coef = mi.param(np.array([0, 1, 0.35j, -0.2, 0.15 + 0.1j]), mi.plane(-1.5, 1.5))
    mi.map(fourier_curve, coef=coef, on=mi.interval(0, 2 * np.pi))
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Vector fields

    Two variables $(x, y)$ and a pair $(u, v)$ as result: a vector field, drawn as streamlines. To follow
    its trajectories, pass it to `mi.iterate` ([Dynamics](dynamics.html)).
    """)


@app.cell
def _(mi, np):
    friction = mi.param(0.2, (0.0, 1.0))
    mi.map(lambda x, y, d: (y, -np.sin(x) - d * y), d=friction, on=mi.plane(-7, 7, -3.5, 3.5))
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Surfaces and curves in space

    Three components make a 3D scene: a surface for two variables, a curve for one. **Drag to rotate**,
    scroll to zoom, double-click to reset; the view is kept when a parameter changes. Maps with more than
    three components are brought down with `mi.project` ([Operators](operators.html)).
    """)


@app.cell
def _(mi, np):
    twist = mi.param(1.0, (0.0, 3.0))
    mi.map(lambda u, v, w: ((1 + v / 2 * np.cos(w * u / 2)) * np.cos(u),
                            (1 + v / 2 * np.cos(w * u / 2)) * np.sin(u),
                            v / 2 * np.sin(w * u / 2)), w=twist, on=mi.plane(0, 2 * np.pi, -1, 1))
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Sets, curves and partitions

    `mi.region` reads the type of the result:

    - **bool** — a set (filled);
    - **real** — the curve where the function vanishes, with $\{g < 0\}$ lightly shaded;
    - **int** — a partition into labelled cells.

    The elliptic curves $y^2 = x^3 + ax + b$ have one or two real components:
    """)


@app.cell
def _(mi):
    a_coef = mi.param(-1.0, (-3, 3), label="a")
    b_coef = mi.param(0.5, (-3, 3), label="b")
    mi.region(lambda x, y, a, b: y**2 - x**3 - a * x - b, a=a_coef, b=b_coef, on=mi.plane(-3, 3))
    return a_coef, b_coef


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    The same curve written as a formula: with SymPy, `sp.Eq` states the equation itself, and the controls
    enter it directly. Both pictures follow the same two sliders.
    """)


@app.cell
def _(a_coef, b_coef, mi):
    import sympy as sp

    x, y = sp.symbols("x y")
    mi.region(sp.Eq(y**2, x**3 + a_coef*x + b_coef), on=mi.plane(-3, 3))
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    A function returning integers is a partition. With `mi.points` the sites form a set you edit on the
    picture: **click** to add a site, drag to move it, **right-click** to remove it.
    """)


@app.cell
def _(mi, np):
    sites = mi.points([0.4 + 0.3j, -0.6 + 0.2j, 0.1 - 0.5j])
    mi.region(lambda z, s: np.argmin(np.abs(z[..., None] - s), axis=-1), s=sites, on=mi.plane(-1, 1))
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Sets of integers

    On `mi.integers(lo, hi)` a predicate is a set of integers, drawn as a barcode. `mi.project` can then
    place its members anywhere: the primes on the Sacks spiral, $n \mapsto \sqrt n\, e^{2\pi i \sqrt n}$.
    """)


@app.cell
def _(mi, np):
    def isprime(n):
        p = n > 1
        for d in range(2, 101):
            p &= (n % d != 0) | (n == d)
        return p

    primes = mi.region(isprime, on=mi.integers(1, 10000))
    mi.compare(primes, mi.project(primes, lambda n: np.sqrt(n) * np.exp(2j * np.pi * np.sqrt(n))))
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## More than two variables

    A region of $(x, y, w)$ cannot be drawn directly. `mi.section` fixes $w$, which becomes a parameter —
    here a slider; an atlas could sweep it too ([Operators](operators.html)).
    """)


@app.cell
def _(mi, np):
    w = mi.param(0.0, (-1, 1))
    solid = mi.region(lambda x, y, w: (np.hypot(x, y) - 1.2) ** 2 + w**2 < 0.25 + 0.1 * np.cos(5 * np.arctan2(y, x)),
                      on=mi.plane(-2, 2))
    mi.section(solid, w=w)
    return


if __name__ == "__main__":
    app.run()
