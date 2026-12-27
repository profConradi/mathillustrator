import marimo

__generated_with = "0.26.0"
app = marimo.App(width="medium", app_title="Dynamics · MathIllustrator")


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
    [MathIllustrator](index.html) · [Getting started](getting-started.html) · [Concepts](concepts.html) · [Maps and regions](maps-and-regions.html) · **Dynamics** · [Generation](generation.html) · [Random and relations](random-and-relations.html) · [Operators](operators.html) · [Colours](colours.html) · [Agents](agents.html) · [Course](course.html) · [Reference](reference.html) · [Gallery](gallery.html)

    *This page runs in your browser: every picture is computed here, in Python compiled to WebAssembly.
    To change the code, open the [editable version](dynamics.edit.html) and press ▶ (run all).*
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Dynamics

    `mi.iterate(T, ...)` iterates a map $x_{n+1} = T(x_n)$, or integrates a field $\dot x = F(x)$ with
    `flow=True`. What is drawn depends on whether there are seeds:

    | Call | Picture |
    |:---|:---|
    | `mi.iterate(T, on=mi.plane(...))` | the fate of every point: escape time, and the basins of the attractors |
    | `mi.iterate(T, seeds=[...])` | the orbits of the seeds |
    | one real variable, `on=mi.interval(...)` | a cobweb diagram (a time series if `T` takes `n`) |
    | `on=mi.integers(lo, hi)`, no seeds | every integer: steps to reach a cycle, coloured by the cycle |
    | `start=lambda s, t: ...` on a plane | the fate of the state given at each point (a number, coordinates, a matrix) |

    Options: `steps=` (number of iterations; it can be a `mi.param`, for a slider), `dt=` (time step of a
    flow, RK4).

    ## The fate of the plane

    Newton's method for a polynomial with draggable roots: each point is coloured by the root it converges
    to, darker when it converges slowly. **Click** to add a root, right-click to remove one.
    """)


@app.cell
def _(mi, np):
    roots = mi.points([1, -0.5 + 0.8j, -0.5 - 0.8j, 0.4j])

    def newton(z, roots):
        p = np.poly(roots)
        return z - np.polyval(p, z) / np.polyval(np.polyder(p), z)

    mi.iterate(newton, roots=roots, on=mi.plane(-2, 2))
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    With a formula, SymPy computes the derivative: Newton's method for $f$ is $z - f/f'$, written as
    `z - f / f.diff(z)`. Here $f = (z^2 - 1)(z - w)$, and the root $w$ is a point you can drag.
    """)


@app.cell
def _(mi):
    import sympy as sp

    w = mi.param(0.3 + 0.6j)
    z = sp.Symbol("z")
    f = (z**2 - 1) * (z - w)
    mi.iterate(z - f / f.diff(z), on=mi.plane(-2, 2))
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### When the state is not the point: `start=`

    `start=` gives the initial state at each point of the plane, so the plane can be a slice of a larger
    space. Here the state is a matrix: Newton's method for a square root of
    $A = \begin{pmatrix}1 & 4\\ 0 & 1\end{pmatrix}$, started from $X_0 = \begin{pmatrix}s & t\\ t & 1\end{pmatrix}$
    (S. Northshield, *Square roots of 2 × 2 matrices*, 2010). Blue: $X_n \to \sqrt A$; grey: neither
    converging nor escaping after 20 steps, darker where $X_n$ is smaller. Points where $X_n$ is singular stop.
    """)


@app.cell
def _(mi, np):
    A = mi.param(np.array([[1.0, 4.0], [0.0, 1.0]]))
    mi.iterate(lambda X, A: (X + A @ np.linalg.inv(X)) / 2, A=A, steps=20,
               start=lambda s, t: [[s, t], [t, 1]], on=mi.plane(-100, 100))
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Orbits

    With `seeds=` the orbits are drawn as points. Seeds can be a list of points, a complex array, or a
    `mi.points` parameter — then **clicking** the picture adds an orbit. The standard map:
    """)


@app.cell
def _(mi, np):
    K = mi.param(0.97, (0.0, 2.5))
    seeds = mi.points([(3.0, 1.0), (1.0, 3.0), (3.1, 3.1)], mi.plane(0, 2 * np.pi))
    mi.iterate(lambda x, y, K: ((x + y + K * np.sin(x)) % (2 * np.pi), (y + K * np.sin(x)) % (2 * np.pi)),
               K=K, seeds=seeds, steps=1500, on=mi.plane(0, 2 * np.pi))
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Maps of the line

    One real variable on an interval gives a cobweb diagram. An argument named `n` receives the step index,
    so a map can change with time; then the orbit is drawn as a series. (If `n` is the *only* variable, it is
    the state instead — see the integers below.)
    """)


@app.cell
def _(mi):
    r = mi.param(3.5, (2.5, 4.0))
    mi.iterate(lambda x, r: r * x * (1 - x), r=r, seeds=[0.2], on=mi.interval(0, 1))
    return


@app.cell
def _(mi):
    mi.iterate(lambda x, n, a, b: (a if n % 2 == 0 else b) * x * (1 - x), a=3.4, b=3.8, seeds=[0.5], steps=60,
               on=mi.interval(0, 1))
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Flows

    A field made with `mi.map`, passed to `mi.iterate`, is integrated; `flow=True` does the same for a plain
    function. An argument named `t` receives the time. The Duffing oscillator, forced:
    """)


@app.cell
def _(mi, np):
    forcing = mi.param(0.3, (0.0, 0.6))
    mi.iterate(lambda x, y, t, d, g: (y, -d * y + x - x**3 + g * np.cos(1.2 * t)), flow=True,
               d=0.25, g=forcing, seeds=[(1.0, 0.0)], steps=8000, on=mi.plane(-2, 2))
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    A flow in three dimensions is projected to a 3D scene with `mi.project` (drag to rotate), and
    `mi.section(flow, z=27)` is its Poincaré section: where the orbits cross the plane $z = 27$ upwards,
    in the remaining coordinates. Seeds may be a function of the parameters (`seeds=lambda rho: ...`).
    """)


@app.cell
def _(mi):
    rho = mi.param(28.0, (20.0, 40.0))
    lorenz = mi.iterate(lambda x, y, z, rho: (10 * (y - x), x * (rho - z) - y, x * y - 8 / 3 * z), flow=True,
                        rho=rho, seeds=[(1.0, 1.0, 20.0), (-3.0, 2.0, 30.0)], dt=0.01, steps=8000)
    mi.compare(mi.project(lorenz, lambda x, y, z: (x, y, z), join=True), mi.section(lorenz, z=27))
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Maps of the integers

    On `mi.integers(lo, hi)` every integer is a seed. Cycles are found exactly; the picture shows how many
    steps each integer needs to reach its cycle, coloured by the cycle, and the title lists the cycles.
    The generalised Collatz map $n \mapsto (an + b)/2$ for odd $n$, $n/2$ for even $n$:
    """)


@app.cell
def _(mi, np):
    a = mi.param(3, (1, 9), integer=True)
    b = mi.param(1, (-5, 5), integer=True)
    mi.iterate(lambda n, a, b: np.where(n % 2 == 1, (a * n + b) // 2, n // 2), a=a, b=b, on=mi.integers(1, 3000))
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Orbits that leave every bound, or find no cycle within `steps`, are drawn as escaping. A map on the
    integers must return integers (use `//`, not `/`).

    The numbers behind these pictures — period, Lyapunov exponent, attractor, escape time — are invariants,
    and `mi.atlas` draws them over a parameter ([Operators](operators.html)).
    """)


if __name__ == "__main__":
    app.run()
