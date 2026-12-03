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
    # 06 · Cubics with all roots in the unit disc

    The set of $(a, b, c)$ such that every root of $x^3 + ax^2 + bx + c$ lies in $|x| < 1$,
    seen through planar sections $c = \text{const}$.
    """)


@app.function
def stable(a, b, c):
    """All roots of x^3 + a x^2 + b x + c inside the unit disc (companion-matrix eigenvalues)."""
    a, b, c = np.broadcast_arrays(a, b, c)
    C = np.zeros(a.shape + (3, 3))
    C[..., 0, 0], C[..., 0, 1], C[..., 0, 2] = -a, -b, -c
    C[..., 1, 0] = C[..., 2, 1] = 1
    return np.all(np.abs(np.linalg.eigvals(C)) < 1, axis=-1)


@app.cell
def _():
    # battery
    c = mi.param(0.0, (-1, 1))
    return (c,)


@app.cell
def _(c):
    # battery
    R = mi.region(stable, on=mi.plane(-3, 3))
    mi.section(R, c=c)


if __name__ == "__main__":
    app.run()
