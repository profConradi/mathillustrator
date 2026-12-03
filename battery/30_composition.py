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

    import importlib
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).parent))
    stable = importlib.import_module("06_stable_cubics").stable  # problem 6, not rewritten


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    # 30 · Composition: the object of problem 6 in the atlas of problem 5

    The region of cubics $x^3 + ax^2 + bx + c$ with all roots in the unit disc, *imported unchanged* from
    problem 6, is cut at $c$ by `mi.section`; the section goes into the atlases of problem 5 (number of
    components) and of its area, over $c$. Click to move the slice.
    """)


@app.cell
def _():
    # battery
    c = mi.param(0.0, (-1.2, 1.2))
    return (c,)


@app.cell
def _(c):
    # battery
    S = mi.section(mi.region(stable, on=mi.plane(-3, 3)), c=c)
    mi.compare(S, mi.atlas(S, mi.components, over="c"), mi.atlas(S, mi.area, over="c"))


if __name__ == "__main__":
    app.run()
