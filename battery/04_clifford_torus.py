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
    # 04 · The Clifford torus in $\mathbb{R}^4$

    The flat torus $\tfrac{1}{\sqrt 2}(\cos u, \sin u, \cos v, \sin v)$ lies on the unit sphere $S^3$. A rotation by
    $\theta$ in the $(x, w)$ plane followed by the stereographic projection from $(0, 0, 0, 1)$ gives a torus of
    revolution in $\mathbb{R}^3$ that turns inside out as $\theta$ varies, passing through infinity.
    Drag the picture to rotate it.
    """)


@app.function
def clifford(u, v):
    """The Clifford torus on the unit sphere of R^4."""
    r = 1 / np.sqrt(2)
    return r * np.cos(u), r * np.sin(u), r * np.cos(v), r * np.sin(v)


@app.function
def rotate_and_project(x, y, z, w, theta):
    """Rotate S^3 by theta in the (x, w) plane, then project stereographically from (0, 0, 0, 1)."""
    x, w = np.cos(theta) * x - np.sin(theta) * w, np.sin(theta) * x + np.cos(theta) * w
    return x / (1 - w), y / (1 - w), z / (1 - w)


@app.cell
def _():
    # battery
    theta = mi.param(0.4, (0.0, 2 * np.pi))
    return (theta,)


@app.cell
def _(theta):
    # battery
    T = mi.map(clifford, on=mi.plane(0, 2 * np.pi))
    mi.project(T, rotate_and_project, theta=theta)


if __name__ == "__main__":
    app.run()
