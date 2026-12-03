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
    # 1 · Domain colouring

    $f(z) = \dfrac{z^3 - 1}{z^2 + c}$ with $c$ draggable — on the picture or in the pad.
    Hue is $\arg f$, the bands are level sets of $\log_2 |f|$: zeros and poles are where all colours meet.
    """)


@app.cell
def _():
    # battery
    c = mi.param(-0.75 + 0.1j)
    return (c,)


@app.cell
def _(c):
    # battery
    mi.map(lambda z, c: (z**3 - 1) / (z**2 + c), c=c, on=mi.plane(-2, 2))


if __name__ == "__main__":
    app.run()
