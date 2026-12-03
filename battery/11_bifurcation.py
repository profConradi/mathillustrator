# /// script
# requires-python = ">=3.11"
# dependencies = ["marimo>=0.25.2", "numpy", "mathillustrator"]
#
# [tool.uv.sources]
# mathillustrator = { path = "..", editable = true }
# ///

import marimo

__generated_with = "0.26.0"
app = marimo.App(width="medium")

with app.setup:
    import marimo as mo
    import numpy as np

    import mathillustrator as mi


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    # 11 · Bifurcation diagram of the logistic map

    The attractor of $x \mapsto r x (1 - x)$ as a function of $r$ (a set-valued invariant).
    Click to see the cobweb at that $r$; scroll to zoom into the cascade.
    """)


@app.cell
def _():
    # battery
    r = mi.param(3.5, (2.5, 4))
    return (r,)


@app.cell
def _(r):
    # battery
    logistic = mi.iterate(lambda x, r: r * x * (1 - x), r=r, on=mi.interval(0, 1))
    mi.atlas(logistic, mi.attractor, over="r")


if __name__ == "__main__":
    app.run()
