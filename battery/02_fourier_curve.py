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
    # 02 · A closed curve with seven complex coefficients

    $\gamma(t) = \sum_{k=-3}^{3} a_k e^{ikt}$. The coefficients are a vector of complex numbers:
    drag them in the pad.
    """)


@app.function
def curve(t, a):
    """Sum of a[k] exp(i (k - 3) t) for the seven coefficients."""
    k = np.arange(len(a)) - len(a) // 2
    return np.exp(1j * np.outer(t, k)) @ a


@app.cell
def _():
    # battery
    a = mi.param(np.array([0.12 + 0.05j, -0.2j, 0.1 + 0.1j, 0.02, 1, 0.25j, -0.15]))
    return (a,)


@app.cell
def _(a):
    # battery
    mi.map(curve, a=a, on=mi.interval(0, 2 * np.pi))


if __name__ == "__main__":
    app.run()
