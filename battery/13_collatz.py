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
    # 13 · Generalised Collatz maps

    $n \mapsto (an + b)/2$ for odd $n$, $n/2$ for even $n$, on the integers $1, \dots, 3000$. Each point is a
    starting value $n$ at the height of the number of steps it takes to reach a cycle; the colour says which cycle.
    For $(a, b) = (3, 1)$ every orbit reaches $1 \to 2 \to 1$; for $a = 5$ there are several cycles and most orbits
    escape (dark, at the top). The contact sheet runs over $(a, b)$: click one to open it.
    """)


@app.cell
def _():
    # battery
    a = mi.param(3, (1, 9), integer=True)
    b = mi.param(1, (-5, 5), integer=True)
    return a, b


@app.cell
def _(a, b):
    # battery
    C = mi.iterate(lambda n, a, b: np.where(n % 2 == 1, (a * n + b) // 2, n // 2), a=a, b=b, on=mi.integers(1, 3000))
    mi.contact_sheet(C, over={"a": [1, 3, 5, 7], "b": [-3, -1, 1, 3]})


if __name__ == "__main__":
    app.run()
