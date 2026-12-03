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
    # 09 · Chirikov standard map

    Click the picture to add a seed: its orbit appears. Drag a seed to move it, right-click to remove it.
    """)


@app.cell
def _():
    # battery
    K = mi.param(0.97, (0, 2.5))
    seeds = mi.points([(3.0, 1.0), (1.0, 3.0), (3.1, 3.1)], mi.plane(0, 2 * np.pi))
    return K, seeds


@app.cell
def _(K, seeds):
    # battery
    mi.iterate(lambda x, y, K: ((x + y + K * np.sin(x)) % (2 * np.pi), (y + K * np.sin(x)) % (2 * np.pi)),
               K=K, seeds=seeds, steps=1500, on=mi.plane(0, 2 * np.pi))


if __name__ == "__main__":
    app.run()
