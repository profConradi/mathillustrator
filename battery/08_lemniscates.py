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
    # 08 · Lemniscates $|p(z)| = r$

    Level sets of $|p|$ for a polynomial with draggable zeros. They change topology as $r$ crosses
    the critical values; the animation sweeps $r$.
    """)


@app.cell
def _():
    # battery
    zeros = mi.param(np.array([-0.8 + 0j, 0.8, 0.5j]))
    r = mi.param(0.6, (0.05, 2))
    return r, zeros


@app.cell
def _(r, zeros):
    # battery
    L = mi.region(lambda z, zeros, r: np.abs(np.prod(z[..., None] - zeros, axis=-1)) - r, zeros=zeros, r=r)
    L
    return (L,)


@app.cell
def _(L):
    # battery
    mi.animate(L, "r", (0.05, 1.5))


if __name__ == "__main__":
    app.run()
