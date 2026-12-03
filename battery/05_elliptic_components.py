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
    # 05 · Real components of $y^2 = x^3 + ax + b$

    The curve is an implicit object (the zero set of a function); the atlas counts its
    connected components over the $(a, b)$ plane. Click the atlas to see the curve there.
    """)


@app.cell
def _():
    # battery
    a = mi.param(-1.0, (-3, 3))
    b = mi.param(0.5, (-3, 3))
    return a, b


@app.cell
def _(a, b):
    # battery
    E = mi.region(lambda x, y, a, b: y**2 - x**3 - a * x - b, a=a, b=b, on=mi.plane(-3, 3))
    mi.atlas(E, mi.components, over=["a", "b"])


if __name__ == "__main__":
    app.run()
