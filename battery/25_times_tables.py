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
    # 25 · Times tables on a circle

    The residues mod 200 on a circle, each $k$ joined to $m k \bmod 200$. The multiplier $m$ is real, so the chords
    move continuously: $m = 2$ is a cardioid, $m = 3$ a nephroid.
    """)


@app.cell
def _():
    # battery
    m = mi.param(2.0, (0.0, 60.0))
    return (m,)


@app.cell
def _(m):
    # battery
    T = mi.relation(lambda k, m: m * k, on=mi.cycle(200), m=m)
    T
    return (T,)


@app.cell
def _(T):
    # battery
    mi.animate(T, "m", (2, 34), frames=120, fps=15)


if __name__ == "__main__":
    app.run()
