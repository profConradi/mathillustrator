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
    # 21 · Eigenvalues of Bohemian matrices

    All eigenvalues of matrices whose entries come from a small set (click in the pad to add an entry,
    right-click to remove one). Left: $10^6$ eigenvalues of random $5 \times 5$ matrices. Right: *every*
    $3 \times 3$ matrix -- `exhaustive=True` says the sampler enumerates every matrix, so it is called once.
    """)


@app.function
def all_matrices(entries, n):
    """Every n x n matrix with entries from the given set."""
    e = np.asarray(entries)
    idx = np.indices((len(e),) * (n * n)).reshape(n * n, -1).T
    return e[idx].reshape(-1, n, n)


@app.cell
def _():
    # battery
    entries = mi.points([1, -1, 1j, -1j], mi.plane(-1.5, 1.5))
    return (entries,)


@app.cell
def _(entries):
    # battery
    B = mi.sample(lambda rng, entries: np.linalg.eigvals(rng.choice(entries, (20000, 5, 5))).ravel(), entries=entries, on=mi.plane(-3.5, 3.5))
    X = mi.sample(lambda rng, entries: np.linalg.eigvals(all_matrices(entries, 3)).ravel(), entries=entries, on=mi.plane(-3.5, 3.5), exhaustive=True)
    mi.compare(B, X)


if __name__ == "__main__":
    app.run()
