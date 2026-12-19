import marimo

__generated_with = "0.26.0"
app = marimo.App(width="medium", app_title="Operators · MathIllustrator")


@app.cell(hide_code=True)
async def _():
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
    mo.md(r"""
    [MathIllustrator](index.html) · [Getting started](getting-started.html) · [Concepts](concepts.html) · [Maps and regions](maps-and-regions.html) · [Dynamics](dynamics.html) · [Generation](generation.html) · [Random and relations](random-and-relations.html) · **Operators** · [Colours](colours.html) · [Agents](agents.html) · [Course](course.html) · [Reference](reference.html) · [Gallery](gallery.html)

    *This page runs in your browser: every picture is computed here, in Python compiled to WebAssembly.
    To change the code, open the [editable version](operators.edit.html) and press ▶ (run all).*
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Operators

    Operators take objects and give objects: they display themselves, and compose.

    | Operator | Gives |
    |:---|:---|
    | `mi.atlas(obj, invariant, over=...)` | an invariant over parameter space |
    | `mi.contact_sheet(obj, over={...})` | thumbnails over parameter values |
    | `mi.compare(a, b, ...)` / `mi.overlay(a, b, ...)` | views side by side / in one view |
    | `mi.section(obj, name=value)` | a slice; for a flow, a Poincaré section |
    | `mi.project(obj, f)` | the points of an object mapped to the plane or to space |
    | `mi.animate(obj, name, path)` | a parameter moving along a path, and its video |

    ## Atlases

    `mi.atlas` evaluates an invariant for every value of one or two parameters. `over` is a parameter name
    (its slider range is used), a list of two names, or a dictionary with explicit ranges:
    `{"c": mi.plane(...)}` for a complex parameter, `{"a": (0, 1)}` for a real one. One real parameter gives
    a curve — or a density, when the invariant returns a set of values per parameter; two parameters, or a
    complex one, give a map.

    **Click an atlas** to set the parameter there; every view that uses the parameter follows. The logistic
    map and three invariants, all linked by `r`:
    """)


@app.cell
def _(mi):
    r = mi.param(3.5, (2.8, 4.0))
    logistic = mi.iterate(lambda x, r: r * x * (1 - x), r=r, on=mi.interval(0, 1))
    mi.compare(mi.atlas(logistic, mi.attractor, over="r"), mi.atlas(logistic, mi.lyapunov, over="r"))
    return (logistic,)


@app.cell
def _(logistic, mi):
    mi.atlas(logistic, mi.period, over="r")
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Two parameters give a map. The Lyapunov exponent of the logistic map whose rate alternates between $a$
    and $b$ (Markus–Lyapunov fractal); the sequence is a text field.
    """)


@app.cell
def _(mi):
    seq = mi.param("AB")
    markus = mi.iterate(lambda x, a, b, seq, n: (a if seq[n % len(seq)] == "A" else b) * x * (1 - x),
                        a=3.4, b=3.8, seq=seq, seeds=[0.5])
    mi.atlas(markus, mi.lyapunov(transient=100, steps=200), over={"a": (2, 4), "b": (2, 4)})
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Invariants

    | Invariant | Applies to | Value per parameter |
    |:---|:---|:---|
    | `mi.period` | `mi.iterate` | period of the attractor reached (time between crossings for a flow) |
    | `mi.lyapunov` | `mi.iterate` | largest Lyapunov exponent |
    | `mi.attractor` | `mi.iterate` | the points visited after a transient (a set: a density) |
    | `mi.escape_time` | `mi.iterate` (maps) | smooth escape time of a seed (`seed=0`) |
    | `mi.components`, `mi.area` | `mi.region` | connected components; area |
    | `mi.largest` | `mi.sample` (lattices), `mi.region` | largest component, as a fraction |
    | `mi.spectrum` | `mi.relation` | eigenvalues of the adjacency matrix (a set) |

    Calling an invariant with keywords configures it: `mi.period(transient=5000)`, `mi.escape_time(seed=0)`.

    **Your own invariant** is any function `obj -> array`. The atlas calls it once, with the swept
    parameter set to the array of all its values ($M$ of them); it returns $M$ numbers (or $M$ rows of
    values, for a set). Here the argument principle counts the zeros minus the poles of
    $f(z) = (z^3 - c)/(z - 2c)$ inside the unit circle:
    """)


@app.cell
def _(mi, np):
    def winding(obj):
        """Zeros minus poles inside |z| = 1, for each value of c."""
        z = np.exp(2j * np.pi * np.linspace(0, 1, 1025))
        return np.array([np.round(np.sum(np.diff(np.unwrap(np.angle(obj.at(c=c)(z))))) / (2 * np.pi))
                         for c in obj.values()["c"]])

    c = mi.param(0.7, (0.05, 1.5))
    f = mi.map(lambda z, c: (z**3 - c) / (z - 2 * c), c=c, on=mi.plane(-1.6, 1.6))
    mi.compare(mi.atlas(f, winding, over="c"), f)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Contact sheets

    `mi.contact_sheet(obj, over={...})` draws thumbnails over one or two parameters; **click** a thumbnail
    to open it. Values are a list or range, `(lo, hi, n)`, or one entry of an array parameter
    (`{"A[1, 0, 1]": np.linspace(-0.2, 0.2, 9)}`). The generalised Collatz map over $(a, b)$:
    """)


@app.cell
def _(mi, np):
    collatz = mi.iterate(lambda n, a, b: np.where(n % 2 == 1, (a * n + b) // 2, n // 2), a=3, b=1,
                         on=mi.integers(1, 1000))
    mi.contact_sheet(collatz, over={"a": [1, 3, 5, 7], "b": [-3, -1, 1, 3]})
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Compare, overlay, project

    `mi.compare` places views side by side; shared parameters drive all of them, and views of the same
    planar domain share pan and zoom. `mi.overlay` draws several objects in one view. `mi.project(obj, f)`
    maps the points of an object with `f`, which names the coordinates it needs and returns a complex
    number, `(x, y)` or `(x, y, z)`.

    The billiard in a disc, in Birkhoff coordinates $(\varphi, \alpha)$: on the left the phase space
    (**click** to add an orbit), on the right the same orbits on the table.
    """)


@app.cell
def _(mi, np):
    shots = mi.points([(0.3, 0.8), (1.0, 1.3)], mi.plane(0, 2 * np.pi, 0, np.pi))
    disc = mi.iterate(lambda phi, alpha: ((phi + 2 * alpha) % (2 * np.pi), alpha), seeds=shots, steps=60,
                      on=mi.plane(0, 2 * np.pi, 0, np.pi))
    table = mi.map(lambda t: np.exp(1j * t), on=mi.interval(0, 2 * np.pi))
    mi.compare(disc, mi.overlay(table, mi.project(disc, lambda phi: np.exp(1j * phi), join=True)))
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    `f` may take parameters of its own. The Clifford torus lives on the unit sphere of $\mathbb{R}^4$; a
    rotation by $\theta$ followed by stereographic projection brings it to a 3D scene (drag to rotate):
    """)


@app.cell
def _(mi, np):
    def rotate_and_project(x, y, z, w, theta):
        x, w = np.cos(theta) * x - np.sin(theta) * w, np.sin(theta) * x + np.cos(theta) * w
        return x / (1 - w), y / (1 - w), z / (1 - w)

    theta = mi.param(0.4, (0.0, 1.5))
    h = 1 / np.sqrt(2)
    clifford = mi.map(lambda u, v: (h * np.cos(u), h * np.sin(u), h * np.cos(v), h * np.sin(v)),
                      on=mi.plane(0, 2 * np.pi))
    mi.project(clifford, rotate_and_project, theta=theta)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Sections

    `mi.section(obj, name=value)` fixes a coordinate, which becomes a parameter: a planar slice of a region
    of three variables ([Maps and regions](maps-and-regions.html)), or — for a flow — the Poincaré section
    at that level ([Dynamics](dynamics.html)). Sections compose with atlases: the components of the slice
    as the level moves.
    """)


@app.cell
def _(mi, np):
    level = mi.param(0.0, (-1.0, 1.0))
    solid = mi.region(lambda x, y, w: (np.hypot(x, y) - 1.2) ** 2 + w**2 < 0.25 + 0.1 * np.cos(5 * np.arctan2(y, x)),
                      on=mi.plane(-2, 2))
    slice_ = mi.section(solid, w=level)
    mi.compare(slice_, mi.atlas(slice_, mi.components, over="w"))
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Animations and video

    `mi.animate(obj, name, path)` moves a parameter along a path: a pair `(lo, hi)` (there and back), a list
    of values (a closed polygon), or a function of $t \in [0, 1)$. Frames stream in as they are computed.
    The **video** button under the animation downloads it; from code, `anim.save("file.mp4")` (mp4 and
    webm need ffmpeg; otherwise, and in the browser, a GIF) or `anim.video()` for the bytes.
    """)


@app.cell
def _(mi, np):
    julia = mi.iterate(lambda z, c: z**2 + c, c=-0.8 + 0.156j, on=mi.plane(-1.6, 1.6))
    mi.animate(julia, "c", lambda t: 0.7885 * np.exp(2j * np.pi * t), frames=36)
    return


if __name__ == "__main__":
    app.run()
