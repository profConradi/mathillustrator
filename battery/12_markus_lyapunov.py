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
    # 12 · Markus–Lyapunov fractal

    The logistic map with $r_n$ taken from the sequence: `A` → $a$, `B` → $b$.
    Colour is the Lyapunov exponent over the $(a, b)$ plane (yellow/brown stable, blue chaotic). Edit the sequence.
    Below, a contact sheet of the same atlas over several sequences: click one to select it.
    """)


@app.function
def markus(x, a, b, seq, n):
    """Logistic step whose rate follows the sequence (n is the step index)."""
    r = a if seq[n % len(seq)] == "A" else b
    return r * x * (1 - x)


@app.cell
def _():
    # battery
    seq = mi.param("AB")
    return (seq,)


@app.cell
def _(seq):
    # battery
    L = mi.iterate(markus, a=3.4, b=3.8, seq=seq, seeds=[0.5])
    mi.atlas(L, mi.lyapunov, over={"a": (2, 4), "b": (2, 4)})
    return (L,)


@app.cell
def _(L):
    # battery
    mi.contact_sheet(mi.atlas(L, mi.lyapunov, over={"a": (2, 4), "b": (2, 4)}),
                     over={"seq": ["AB", "AAB", "ABB", "AABB", "AAAB", "AABAB"]})


if __name__ == "__main__":
    app.run()
