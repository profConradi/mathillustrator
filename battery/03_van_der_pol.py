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
    # 3 · Van der Pol: field, flow, period of the limit cycle

    $\dot x = y,\ \dot y = \mu (1 - x^2) y - x$. The map on the left is the period of the limit cycle
    as a function of $\mu$; click it to set $\mu$ and see the flow.
    """)


@app.cell
def _():
    # battery
    mu = mi.param(1.0, (0.1, 5))
    return (mu,)


@app.cell
def _(mu):
    # battery
    vdp = mi.map(lambda x, y, mu: (y, mu * (1 - x**2) * y - x), mu=mu, on=mi.plane(-4, 4, -6, 6))
    flow = mi.iterate(vdp, seeds=[(2, 0)])
    mi.atlas(flow, mi.period, over="mu")


if __name__ == "__main__":
    app.run()
