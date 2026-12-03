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
    # 07 · Voronoi diagram with a variable set of sites

    Each point is labelled by its nearest site: a function returning integers is a partition.
    Drag the sites; click to add one; right-click to remove it.
    """)


@app.cell
def _():
    # battery
    sites = mi.points([0.3 + 0.2j, -0.5 + 0.1j, 0.1 - 0.6j, -0.2 + 0.7j, 0.7 - 0.3j])
    return (sites,)


@app.cell
def _(sites):
    # battery
    mi.region(lambda z, s: np.argmin(np.abs(z[..., None] - s), axis=-1), s=sites, on=mi.plane(-1, 1))


if __name__ == "__main__":
    app.run()
