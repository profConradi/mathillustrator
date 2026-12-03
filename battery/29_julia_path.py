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
    # 29 · Julia sets along the main cardioid

    $c$ travels once around the boundary of the main cardioid of the Mandelbrot set,
    $c(t) = \tfrac12 e^{2\pi i t} - \tfrac14 e^{4\pi i t}$. Frames appear as they are computed.
    """)


@app.cell
def _():
    # battery
    c = mi.param(-0.8 + 0.156j)
    return (c,)


@app.cell
def _(c):
    # battery
    J = mi.iterate(lambda z, c: z**2 + c, c=c, on=mi.plane(-1.6, 1.6))
    mi.animate(J, "c", lambda t: 0.5 * np.exp(2j * np.pi * t) - 0.25 * np.exp(4j * np.pi * t))


if __name__ == "__main__":
    app.run()
