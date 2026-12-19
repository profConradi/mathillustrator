# /// script
# requires-python = ">=3.11"
# dependencies = ["marimo>=0.26,<0.27", "numpy", "mathillustrator"]
#
# [tool.uv.sources]
# mathillustrator = { path = "..", editable = true }
# ///

import marimo

__generated_with = "0.26.0"
app = marimo.App(width="medium")

with app.setup:
    from fractions import Fraction
    from math import floor

    import marimo as mo
    import numpy as np

    import mathillustrator as mi


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    # The Calkin–Wilf tree

    Start from $1$ and give every fraction two children:

    $$\frac ab \;\longmapsto\; \frac{a}{a+b}, \qquad \frac{a+b}{b},
    \qquad\text{that is}\qquad q \;\longmapsto\; \frac{q}{1+q}, \qquad 1+q.$$

    Every positive rational number appears in the tree exactly once, already in lowest terms
    (N. Calkin, H. Wilf, *Recounting the rationals*, 2000).
    """)


@app.function
def newman(q):
    """The fraction after q, reading the tree row by row (M. Newman)."""
    return 1 / (2 * floor(q) - q + 1)


@app.function
def rationals(n):
    """The first n fractions of the tree, row by row."""
    q = [Fraction(1)]
    while len(q) < n:
        q.append(newman(q[-1]))
    return q


@app.cell
def _():
    rows = mi.param(5, (1, 8), integer=True, label="rows")
    rows
    return (rows,)


@app.cell
def _(rows):
    mi.relation(lambda q: [q / (1 + q), 1 + q], on=rationals(2**rows.value - 1))


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    The root $1$ is at the centre. **Blue** edges go to $q/(1+q)$, a number below 1; **orange** edges go to
    $1+q$, a number above 1. With more than six rows the fractions are not written; `labels=False` takes them
    away from the smaller trees too.

    The set of nodes is not built by following the edges: it is the sequence of the next section. The edges
    then connect all of it into one tree, with no node missing and none repeated.

    ## All the rationals, one after the other

    Read row by row, the tree is a sequence, $1, \tfrac12, 2, \tfrac13, \tfrac32, \tfrac23, 3, \dots$, and
    each term gives the next one, with no need of the tree (M. Newman):

    $$f(q) = \frac{1}{2\lfloor q\rfloor - q + 1}.$$

    So the orbit of $1$ under this one function passes through every positive rational, once.
    """)


@app.cell
def _():
    n = mi.param(30, (1, 254), integer=True, label="steps")
    n
    return (n,)


@app.cell
def _(n):
    # 1e-9: a float just below an integer must count as that integer
    mi.iterate(lambda q: 1 / (2 * np.floor(q + 1e-9) - q + 1), seeds=[1.0], steps=n, on=mi.interval(0, 8))


if __name__ == "__main__":
    app.run()
