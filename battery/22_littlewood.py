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
    # 22 · Roots of Littlewood polynomials

    Roots of polynomials of degree $n$ with every coefficient $\pm 1$, drawn at random: two million roots
    for each degree. The animation runs over $n$; the holes near the unit circle sharpen as $n$ grows.
    """)


@app.function
def roots(c):
    """Roots of the polynomials whose coefficient rows are c (batched companion matrices)."""
    n = c.shape[1] - 1
    C = np.zeros((len(c), n, n))
    C[:, 0, :] = -c[:, 1:] / c[:, :1]
    C[:, 1:, :-1] = np.eye(n - 1)
    return np.linalg.eigvals(C).ravel()


@app.cell
def _():
    # battery
    n = mi.param(16, (2, 24), integer=True)
    return (n,)


@app.cell
def _(n):
    # battery
    L = mi.sample(lambda rng, n: roots(rng.choice([-1.0, 1.0], (8000, n + 1))), n=n, on=mi.plane(-1.6, 1.6), size=2_000_000)
    L
    return (L,)


@app.cell
def _(L):
    # battery
    mi.animate(L, "n", (4, 22), frames=38, quality=0.6)


if __name__ == "__main__":
    app.run()
