# /// script
# requires-python = ">=3.11"
# dependencies = ["marimo>=0.26,<0.27", "numpy", "sympy>=1.13", "scipy>=1.15", "mathillustrator"]
#
# [tool.uv.sources]
# mathillustrator = { path = "..", editable = true }
# ///

import marimo

__generated_with = "0.26.0"
app = marimo.App(width="medium")

with app.setup:
    import marimo as mo
    import sympy as sp

    import mathillustrator as mi

    z, x, y = sp.symbols("z x y")


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    # Definitions as formulas

    A definition can be a SymPy expression instead of a Python function. The variables are the
    symbols of the formula; a control made with `mi.param` can be used in the formula directly.
    """)
    return


@app.cell
def _():
    c = mi.param(-0.75 + 0.1j)
    a = mi.param(1.0, (-2, 2))
    b = mi.param(1.4, (1.0, 1.42))
    return a, b, c


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## A Julia set: $z \mapsto z^2 + c$
    """)
    return


@app.cell
def _(c):
    mi.iterate(z**2 + c, on=mi.plane(-2, 2))
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## Newton's method, with the derivative computed by SymPy
    """)
    return


@app.cell
def _(c):
    f = z**3 - c
    mi.iterate(z - f / f.diff(z), on=mi.plane(-2, 2))
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## A curve and a set, written as relations
    """)
    return


@app.cell
def _(a):
    mi.region(sp.Eq(y**2, x**3 - a*x), on=mi.plane(-2, 2))
    return


@app.cell
def _(a):
    mi.region(sp.And(x**2 + y**2 < 1, y > x**2 - a), on=mi.plane(-1.5, 1.5))
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## Riemann's zeta function: SymPy knows it, SciPy computes it
    """)
    return


@app.cell
def _():
    mi.map(sp.zeta(z), on=mi.plane(-4, 5, 10, 26))
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## The Hénon map: a state of two variables
    """)
    return


@app.cell
def _(b):
    mi.iterate((1 - b*x**2 + y, 3*x/10), seeds=[0j], steps=20000)
    return


if __name__ == "__main__":
    app.run()
