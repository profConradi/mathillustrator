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
    # 18 · The 256 elementary cellular automata

    A local rule of the three cells $(l, c, r)$, numbered by Wolfram's code. The contact sheet shows all 256;
    click one to open it.
    """)


@app.cell
def _():
    # battery
    rule = mi.param(30, (0, 255), integer=True)
    return (rule,)


@app.cell
def _(rule):
    # battery
    ca = mi.generate(lambda l, c, r, rule: (rule >> (4 * l + 2 * c + r)) & 1, rule=rule)
    mi.contact_sheet(ca, over={"rule": range(256)})


if __name__ == "__main__":
    app.run()
