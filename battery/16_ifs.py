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
    # 16 · An IFS of four affine maps

    Four editable $2 \times 3$ matrices $[A \mid b]$ (drag a cell sideways). The attractor is drawn as a
    density, coloured by the last map applied. The contact sheet varies one entry of the second map.
    """)


@app.cell
def _():
    # battery
    A = mi.param(np.array([[[0, 0, 0], [0, 0.16, 0]], [[0.85, 0.04, 0], [-0.04, 0.85, 1.6]],
                           [[0.2, -0.26, 0], [0.23, 0.22, 1.6]], [[-0.15, 0.28, 0], [0.26, 0.24, 0.44]]]))
    return (A,)


@app.cell
def _(A):
    # battery
    F = mi.generate(A, on=mi.plane(-3, 3, -0.5, 10.5))
    mi.contact_sheet(F, over={"generators[1, 0, 1]": np.linspace(-0.12, 0.12, 9)})


if __name__ == "__main__":
    app.run()
