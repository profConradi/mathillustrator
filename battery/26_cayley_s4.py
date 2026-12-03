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
    # 26 · Cayley graph of $S_4$

    Permutations of $\{0, 1, 2, 3\}$, generated from the identity by the chosen generators in cycle notation
    (one edge colour per generator). Try `(0 1), (1 2), (2 3)` (the permutohedron), `(0 1 2 3), (0 1 2)` or a
    single generator, which gives a subgroup.
    """)


@app.function
def perm(cycle, n=4):
    """A permutation in cycle notation, '(0 1 2)', as the tuple of images."""
    img = list(range(n))
    nums = [int(c) for c in cycle.strip().strip("()").split()]
    for a, b in zip(nums, nums[1:] + nums[:1]):
        img[a] = b
    return tuple(img)


@app.function
def compose(p, q):
    """The permutation p after q."""
    return tuple(p[i] for i in q)


@app.cell
def _():
    # battery
    gens = mi.param("(0 1), (0 1 2 3)")
    return (gens,)


@app.cell
def _(gens):
    # battery
    mi.relation(lambda g, gens: [compose(g, perm(c)) for c in gens.split(",")], start=(0, 1, 2, 3), gens=gens)


if __name__ == "__main__":
    app.run()
