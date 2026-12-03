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

    rng = np.random.default_rng(1)
    points = rng.random(300) + 1j * rng.random(300)


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    # 27 · A random geometric graph and its spectrum

    300 random points of the unit square, joined when closer than $r$. Left: the graph. Right: the eigenvalues
    of its adjacency matrix for every $r$ (click to set $r$). As the graph fills in, the top eigenvalue
    separates from the bulk.
    """)


@app.cell
def _():
    # battery
    r = mi.param(0.12, (0.02, 0.4))
    return (r,)


@app.cell
def _(r):
    # battery
    G = mi.relation(lambda p, q, r: np.abs(p - q) < r, on=points, r=r)
    mi.compare(G, mi.atlas(G, mi.spectrum, over="r"))


if __name__ == "__main__":
    app.run()
