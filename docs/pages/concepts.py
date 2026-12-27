import marimo

__generated_with = "0.26.0"
app = marimo.App(width="medium", app_title="Concepts · MathIllustrator")


@app.cell(hide_code=True)
async def _():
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
    mo.md(r"""
    [MathIllustrator](index.html) · [Getting started](getting-started.html) · **Concepts** · [Maps and regions](maps-and-regions.html) · [Dynamics](dynamics.html) · [Generation](generation.html) · [Random and relations](random-and-relations.html) · [Operators](operators.html) · [Colours](colours.html) · [Agents](agents.html) · [Course](course.html) · [Reference](reference.html) · [Gallery](gallery.html)

    *This page runs in your browser: every picture is computed here, in Python compiled to WebAssembly.
    To change the code, open the [editable version](concepts.edit.html) and press ▶ (run all).*
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Concepts

    ## Six modes

    An object is made by one of six constructors. Each reads a definition in a different way:

    | Constructor | The definition is | Example |
    |:---|:---|:---|
    | `mi.map(f)` | a function $f(x)$ to evaluate | domain colouring, curves, vector fields, surfaces |
    | `mi.region(p)` | a predicate, a labelling or a function that vanishes | sets, partitions, implicit curves |
    | `mi.iterate(T)` | a map to iterate, or a field to integrate | Julia sets, orbits, flows, Collatz |
    | `mi.generate(g)` | generators, rewriting rules or a local rule | IFS, Kleinian groups, L-systems, automata |
    | `mi.sample(s)` | a random sampler, or a random process | random polynomials, percolation, DLA |
    | `mi.relation(r)` | a relation between elements | times tables, Cayley graphs, geometric graphs |

    Operators combine objects: `mi.atlas`, `mi.contact_sheet`, `mi.compare`, `mi.overlay`, `mi.section`,
    `mi.project` and `mi.animate` ([Operators](operators.html)).

    ## Variables and parameters

    Arguments are matched **by name**. Those passed as keywords to the constructor are *parameters*; the
    remaining positional arguments of the definition are the *variables*.

    ```python
    mi.map(lambda z, c: z**2 + c, c=0.3j)          # variable z, parameter c
    mi.region(lambda x, y, a: y**2 < x**3 + a, a=1)  # variables x, y, parameter a
    ```

    A function receives only the parameters it declares, and naming a parameter that the function does not
    take is an error. A few names are reserved:

    | Name | Where | Meaning |
    |:---|:---|:---|
    | `n` | `mi.iterate` | the step index — unless `n` is the only variable, then it is the state (`lambda n: n // 2`) |
    | `t` | `mi.iterate(..., flow=True)` | the time, for non-autonomous fields |
    | `rng` | `mi.sample` | the first argument: a NumPy random generator |
    | `steps` | `mi.sample` with a generator function | how many states the process advances |

    ### Definitions as formulas

    `mi.map`, `mi.region`, `mi.iterate` and `mi.relation` also accept a [SymPy](https://www.sympy.org)
    formula (`pip install mathillustrator[sympy]`). A control made with `mi.param` is written in the formula
    itself; the other symbols are the variables, in alphabetical order.

    ```python
    z, x, y = sp.symbols("z x y")
    mi.iterate(z**2 + c)                      # variable z, parameter c (a control)
    mi.region(sp.Eq(y**2, x**3 + a))          # variables x, y: the curve where the two sides are equal
    mi.map(sp.Lambda((y, x), x - y))          # sp.Lambda fixes the order of the variables
    ```

    A relation is a set, a tuple a state of several variables or a vector field. The picture shows the
    formula above it. The library only turns the formula into a function: a derivative such as
    `f.diff(z)` is computed by SymPy, and special functions (`sp.zeta`) by SciPy, or more slowly by mpmath.

    ## Parameters become controls

    `mi.param(default, range)` declares a parameter. Its kind follows the default value; displayed, it is
    a control, and every object that uses it redraws when it changes.
    """)


@app.cell
def _(mi, mo, np):
    mo.hstack([
        mi.param(0.5, (0, 1), label="real"),
        mi.param(3, (2, 12), integer=True, label="integer"),
        mi.param(0.3 + 0.2j, label="complex"),
        mi.param(np.array([0.5, -0.4 + 0.3j, 0.6j]), label="complex array"),
        mi.points([0.4 + 0.1j, -0.2 - 0.5j], label="point set"),
    ], justify="start", wrap=True)


@app.cell
def _(mi, mo, np):
    mo.hstack([
        mi.param(np.array([[0.5, 0.0, 0.0], [0.0, 0.5, 0.0]]), label="real array"),
        mi.param("F -> F+F-F", label="string"),
        mi.param("sin", choices=["sin", "cos", "tan"], label="choice"),
    ], justify="start", wrap=True)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    | Default value | Control | Value in the definition |
    |:---|:---|:---|
    | `0.5` with a range `(lo, hi)` | slider | `float` |
    | `3` with `integer=True` | stepped slider | `int` |
    | `0.3 + 0.2j` | a point to drag, in a pad and on every planar view | `complex` |
    | an array of complex numbers | several points | complex array |
    | `mi.points([...])` | points that can be added (click) and removed (right-click) | complex array, variable length |
    | a real array (vector, matrix, stack of matrices) | editable cells: drag sideways, double-click to type | real array |
    | a string | a text field | `str` |
    | `choices=[...]` | a dropdown | the chosen value |

    The range of a complex parameter is a plane: `mi.param(0.3j, mi.plane(-1, 1))`. A parameter's value
    is `p.value`; it cannot be assigned from code (it changes when you interact with it).

    **Where to define a parameter.** marimo re-runs the cells that *use* a control, never the cell that
    defines it. An object displayed in the cell that creates its parameter still redraws (it listens to the
    parameter), but other outputs of that cell do not. When something else must follow the parameter —
    `obj.describe()`, a computed number, a second cell — define the parameter in a cell of its own.

    ## Domains

    The domain says what the variables are.

    | Domain | Variables |
    |:---|:---|
    | `mi.plane(x0, x1, y0, y1)` (`mi.plane(-2, 2)` is a square) | one variable: complex $z$; two: real $(x, y)$ |
    | `mi.interval(lo, hi)` | one real variable $t$ |
    | `mi.integers(lo, hi)` | integers, both ends included |
    | `mi.cycle(n)` | residues mod $n$, placed on a circle (relations) |
    | a list or array | the elements themselves (relations) |

    ## The output decides the picture

    No argument says "draw a vector field". The picture follows from what the definition returns:

    | Mode | Returns | Picture |
    |:---|:---|:---|
    | map | complex | domain colouring |
    | map | real (on an interval) | graph |
    | map | complex or `(x, y)` (on an interval) | parametric curve |
    | map | `(u, v)` on a plane | vector field |
    | map | 3 components | curve or surface in space, a 3D scene (drag to rotate) |
    | region | `bool` / `int` / real | set / partition / curve $g = 0$ |
    | iterate | — | fate of the plane without seeds; orbits with `seeds=`; cobweb or series in 1D; cycles on the integers |
    | sample | complex or `(x, y)` / real / 2D array | density / histogram / lattice |
    | relation | images / predicate / matrix | chords on a cycle, a graph elsewhere |

    ## Every object

    Every object displays itself, and has the same small interface:
    """)


@app.cell
def _(mi):
    henon = mi.iterate(lambda x, y, a, b: (1 - a * x**2 + y, b * x), a=1.4, b=0.3, seeds=[(0.1, 0.1)], steps=5000)
    orbit = henon.data()["orbits"]  # (steps + 1, coordinates, seeds)
    {
        "data()": f"orbits, shape {orbit.shape}",
        "at(a=1.2)": repr(henon.at(a=1.2)),
        "render()": [type(layer).__name__ for layer in henon.render().layers],
        "describe()": henon.describe().splitlines()[:4],
    }


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    - `obj.data()` — the arrays behind the picture (orbits, the field on a grid, the samples, ...).
    - `obj.at(name=value)` — the same object with parameters fixed; `obj.at(**{"A[1, 0]": 0.3})` changes
      one entry of an array parameter.
    - `obj.render(extent, size)` — the intermediate form: rasters, lines and points in world coordinates.
      `obj.render().to_png()` gives a PNG.
    - `obj.describe()` — a text description for agents ([Agents](agents.html)).
    - `mi.static(obj)` — a static image, for PDF exports and slides.

    ## Colours

    The library chooses the picture, and one line in the setup cell chooses the colours of the whole notebook:

    ```python
    mi.theme("dark")                                      # or "print", "colorblind"
    mi.theme(escape="ember", phase="circuit")             # only some roles
    mi.theme("dark", basins=["#1b9e77", "#d95f02"])       # your own colours
    ```

    Colours are given to what a picture means (`escape`, `basins`, `values`, `signed`, `phase`, `density`,
    `undecided`, `line`), not to a single object. See [Colours](colours.html) for the roles and the palettes.

    Put the line in the setup cell, or in the cell that imports `mi`: the other cells depend on it, so they run after it
    and are drawn again when it changes.

    ## Speed

    Definitions are evaluated on whole arrays with NumPy. A picture is drawn coarse first and refined while
    you look; zooming and panning recompute only the visible window. Results are cached by the definition,
    the parameter values and the domain; expensive atlases are also saved next to the notebook, in
    `__marimo__/mathillustrator` (set `MATHILLUSTRATOR_DISK_CACHE=0` to turn this off).

    In the browser (WebAssembly, as on these pages) there is one thread, so long computations take longer
    than on a local kernel, and video export produces an animated GIF (there is no ffmpeg).
    """)


if __name__ == "__main__":
    app.run()
