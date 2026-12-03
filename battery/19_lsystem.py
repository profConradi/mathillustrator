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
    # 19 · An L-system with editable rules

    Rewriting rules applied `depth` times to the start word, drawn by a turtle
    (`F` draws, `+`/`-` turn by the angle, `[`/`]` save and restore). Edit the rules: several are
    separated by `;`, e.g. `X -> F+[[X]-X]-F[-FX]+X; F -> FF` with start `X`.
    """)


@app.cell
def _():
    # battery
    rules = mi.param("F -> FF+[+F-F-F]-[-F+F+F]")
    angle = mi.param(22.5, (0, 90))
    depth = mi.param(4, (1, 6), integer=True)
    return angle, depth, rules


@app.cell
def _(angle, depth, rules):
    # battery
    mi.generate(rules, start="F", depth=depth, angle=angle)


if __name__ == "__main__":
    app.run()
