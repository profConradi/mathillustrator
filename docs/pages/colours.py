import marimo

__generated_with = "0.26.0"
app = marimo.App(width="medium", app_title="Colours · MathIllustrator")


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    [MathIllustrator](index.html) · [Getting started](getting-started.html) · [Concepts](concepts.html) · [Maps and regions](maps-and-regions.html) · [Dynamics](dynamics.html) · [Generation](generation.html) · [Random and relations](random-and-relations.html) · [Operators](operators.html) · **Colours** · [Agents](agents.html) · [Course](course.html) · [Reference](reference.html) · [Gallery](gallery.html)

    *This page runs in your browser: every picture is computed here, in Python compiled to WebAssembly.
    To change the code, open the [editable version](colours.edit.html) and press ▶ (run all).*
    """)


@app.cell
async def _():
    # Setup. In the browser (WebAssembly) this installs MathIllustrator from the site.
    import sys

    import marimo as mo
    import numpy as np

    if sys.platform == "emscripten":
        import micropip

        await micropip.install(str(mo.notebook_location() / "public" / "mathillustrator-0.1.1-py3-none-any.whl"))
    import mathillustrator as mi

    mi.theme("dark")  # the colours of this whole page: change it in the editable version
    return mi, mo, np


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Colours

    A definition contains no graphics. The library chooses the picture, and one line chooses the colours of the
    whole notebook:

    ```python
    mi.theme("dark")
    ```

    Put it in the setup cell, or in the cell that imports `mi`, as above. The other cells depend on that cell, so they
    run after it, and they are drawn again when you change the line. Delete it to go back to the default colours.

    There are four themes: `default`, `dark`, `print` (shades of grey) and `colorblind`.

    ## Roles

    Colours are given to what a picture **means**, not to the function that draws it:

    | Role | What it colours |
    |:---|:---|
    | `escape` | escape times |
    | `basins` | basins, attractors, categories |
    | `values` | real values |
    | `signed` | real values of both signs; zero is the middle colour |
    | `phase` | the argument of a complex number; the colours should form a cycle |
    | `density` | densities of points |
    | `undecided` | points that neither escape nor converge |
    | `line` | curves and sets |

    `phase`: the argument of a complex function.
    """)


@app.cell
def _(mi):
    mi.map(lambda z: (z**3 - 1) / (z**2 + 0.75), on=mi.plane(-2, 2))


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    `escape` and `undecided`: a Julia set.
    """)


@app.cell
def _(mi):
    mi.iterate(lambda z: z**2 - 0.75 + 0.1j, on=mi.plane(-1.6, 1.6))


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    `basins`: Newton's method for $z^3 = 1$.
    """)


@app.cell
def _(mi):
    mi.iterate(lambda z: z - (z**3 - 1) / (3 * z**2), on=mi.plane(-2, 2))


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    `signed`: a real function of both signs.
    """)


@app.cell
def _(mi, np):
    mi.map(lambda x, y: np.sin(3 * x) * np.cos(2 * y) + 0.3 * x, on=mi.plane(-2, 2))


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    `density`: eigenvalues of random $5 \times 5$ matrices with entries $-1, 0, 1$.
    """)


@app.cell
def _(mi, np):
    mi.sample(lambda rng: np.linalg.eigvals(rng.choice([-1, 0, 1], (20000, 5, 5))).ravel())


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Choosing the colours of a role

    Start from a theme and change some roles. Each call starts again from the named theme (`default` if there is no
    name), so one line says everything:

    ```python
    mi.theme(escape="ember", phase="circuit")
    mi.theme("dark", basins=["#1b9e77", "#d95f02", "#7570b3"])
    mi.theme(line="navy", undecided="black")
    ```

    A role takes the **name of a palette** or a **list of colours**: `"#1b9e77"`, a CSS name such as `"navy"`, or three
    numbers between 0 and 1. A list is interpolated where a continuous scale is needed. Add `_r` to the name of a
    palette to reverse it: `"ember_r"`.

    If the colours given to `phase` do not close into a cycle, `mi.theme` warns you: the picture would show a jump
    where the argument passes from $2\pi$ to $0$, and that jump is not in the function.

    ## Palettes
    """)


@app.cell(hide_code=True)
def _(mi, mo):
    def _swatches():
        T = mi._theme

        def bar(name, kind, role):
            _, c = T._named(role, name, (kind,))
            hexa = ["#%02x%02x%02x" % tuple(int(v) for v in rgb) for rgb in (c if len(c) < 32 else c[::15])]
            if kind == "categorical":
                fill = "".join(f'<span style="flex:1;background:{h}"></span>' for h in hexa)
                style = "display:flex"
            else:
                fill, style = "", f"background:linear-gradient(90deg,{','.join(hexa)})"
            return (f'<div style="display:flex;align-items:center;gap:12px;margin:4px 0"><code style="width:8.5em">{name}</code>'
                    f'<div style="flex:1;height:22px;border-radius:3px;overflow:hidden;{style}">{fill}</div></div>')

        titles = [("sequential", "escape", "Sequential, for <code>escape</code>, <code>values</code>, <code>density</code>"),
                  ("cyclic", "phase", "Cyclic, for <code>phase</code> (they also work for the sequential roles)"),
                  ("diverging", "signed", "Diverging, for <code>signed</code>"),
                  ("categorical", "basins", "Separate colours, for <code>basins</code>")]
        return "".join(f'<p style="margin:18px 0 6px"><b>{t}</b></p>' + "".join(bar(n, k, r) for n in T.names(k))
                       for k, r, t in titles)

    mo.Html(_swatches())


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Limits

    - The theme holds for the whole notebook: two pictures of the same kind cannot have different palettes.
    - `dark` makes the pictures dark, not the page: curves and sets stay on a white background.
    - There is no `cmap=` option. Written in a constructor, it would be read as a parameter of your definition.
    """)


if __name__ == "__main__":
    app.run()
