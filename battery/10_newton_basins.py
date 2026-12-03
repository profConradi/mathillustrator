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
    # 10 · Newton basins with draggable roots

    Each point is coloured by the root Newton's method reaches from it (darker = slower).
    Drag the roots on the picture.
    """)


@app.function
def newton(z, roots):
    """One Newton step for the monic polynomial with the given roots."""
    p = np.poly(roots)
    return z - np.polyval(p, z) / np.polyval(np.polyder(p), z)


@app.cell
def _():
    # battery
    roots = mi.param(np.array([1, -0.5 + 0.8j, -0.5 - 0.8j, 0.4j]))
    return (roots,)


@app.cell
def _(roots):
    # battery
    mi.iterate(newton, roots=roots, on=mi.plane(-2, 2))


if __name__ == "__main__":
    app.run()
