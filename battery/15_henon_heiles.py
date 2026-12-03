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
    # 15 · Poincaré sections of the Hénon–Heiles system

    $H = \tfrac12(p_x^2 + p_y^2) + \tfrac12(x^2 + y^2) + x^2 y - \tfrac13 y^3$. The orbits start on the energy
    surface $H = E$ and are cut by the plane $x = 0$ (crossed with $x$ increasing); the section is drawn in $(y, p_y)$.
    As $E$ grows towards $1/6$ the invariant curves break up into a chaotic sea.
    """)


@app.function
def henon_heiles(x, y, px, py):
    """Hamilton's equations of the Hénon–Heiles Hamiltonian."""
    return px, py, -x - 2 * x * y, -y - x**2 + y**2


@app.function
def on_shell(E, n=8):
    """Initial conditions with x = 0 on the energy surface H = E: a grid of (y, py), with px > 0."""
    y, py = np.meshgrid(np.linspace(-0.5, 0.8, n), np.linspace(-0.5, 0.5, n))
    r = 2 * E - py**2 - y**2 + 2 * y**3 / 3
    ok = r > 0
    return np.stack([0 * y[ok], y[ok], np.sqrt(r[ok]), py[ok]], -1)


@app.cell
def _():
    # battery
    E = mi.param(0.125, (0.02, 0.166))
    return (E,)


@app.cell
def _(E):
    # battery
    H = mi.iterate(henon_heiles, flow=True, seeds=on_shell, E=E, dt=0.05, steps=16000)
    S = mi.project(mi.section(H, x=0), lambda y, py: (y, py))
    S
    return (S,)


@app.cell
def _(S):
    # battery
    mi.animate(S, "E", (0.04, 0.166), frames=30)


if __name__ == "__main__":
    app.run()
