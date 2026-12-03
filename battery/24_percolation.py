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
    # 24 · Site percolation

    Each site of a $128 \times 128$ lattice is open with probability $p$. The atlas shows the size of the largest
    cluster (4-connected, as a fraction of the lattice) over $p$: the mean of 8 realisations with one standard
    deviation. The transition is at $p_c \approx 0.593$; click the atlas to see a lattice.
    """)


@app.cell
def _():
    # battery
    p = mi.param(0.59, (0.0, 1.0))
    return (p,)


@app.cell
def _(p):
    # battery
    P = mi.sample(lambda rng, p: rng.random((128, 128)) < p, p=p)
    mi.atlas(P, mi.largest, over="p")


if __name__ == "__main__":
    app.run()
