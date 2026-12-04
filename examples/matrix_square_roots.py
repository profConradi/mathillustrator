# /// script
# requires-python = ">=3.11"
# dependencies = ["marimo>=0.26,<0.27", "numpy", "mathillustrator"]
#
# [tool.uv.sources]
# mathillustrator = { path = "..", editable = true }
# ///

import marimo

__generated_with = "0.26.0"
app = marimo.App(width="full")

with app.setup:
    import marimo as mo
    import numpy as np

    import mathillustrator as mi


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    # Newton's method for square roots of 2 × 2 matrices

    From S. Northshield, *Square roots of 2 × 2 matrices*, Contemporary Mathematics 517 (2010). To find a
    square root of $A$, iterate $X_{n+1} = \tfrac12\left(X_n + A X_n^{-1}\right)$. If $X_0$ commutes with
    $A$, then $X_n \to \sqrt A$ (Theorem 2); if not, the starting point matters. The paper draws slices of
    the set of starting matrices for which $X_n$ (apparently) converges, for
    $A = \begin{pmatrix}1 & 4\\ 0 & 1\end{pmatrix}$, $\sqrt A = \begin{pmatrix}1 & 2\\ 0 & 1\end{pmatrix}$.
    Its Figure 1 is the slice $X_0 = \begin{pmatrix}s & t\\ t & 1\end{pmatrix}$, $(s, t) \in [-100, 100]^2$.

    `start=` gives the starting matrix at each point $(s, t)$ of the plane; the definition receives $X$ as a
    matrix.
    """)


@app.cell
def _():
    A = mi.param(np.array([[1.0, 4.0], [0.0, 1.0]]), label="A")
    steps = mi.param(20, (1, 200), integer=True, label="steps")
    #mo.hstack([A, steps], justify="start")
    return A, steps


@app.cell
def _(A, steps):
    mi.iterate(lambda X, A: (X + A @ np.linalg.inv(X)) / 2, A=A, steps=steps,
               start=lambda s, t: [[s, t], [t, 1]], on=mi.plane(-100, 100))


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    **Blue:** the starting matrices from which $X_n$ really converges, to $\sqrt A$ (the basin of the
    attractor). **Grey:** points where $X_n$ neither converges nor escapes within `steps` steps, darker where
    $X_n$ is smaller. With 20 steps the dark arms are the black arms of the paper's figure.

    Increase `steps`: the arms fade. Along them $X_n$ does not converge, it grows slowly (about linearly, as in
    the paper's example $X_0 = \begin{pmatrix}1 & 0\\ c & 2\end{pmatrix}$, $c > 5/6$). The paper's "apparently
    converges" means "is still small after a few steps". Zoom in to see the structure of the arms.

    Questions from the paper: if $X_0 \in S$ then $-X_0 \in S$ (the map is odd). Is $S$ invariant under
    multiplication by 2? Is a two-dimensional slice of $S$ a true fractal? Change the slice in `start`, for
    example `[[s, t], [-t, 1]]` or `[[1, s], [t, 1]]`.
    """)


@app.cell
def _():
    return


if __name__ == "__main__":
    app.run()
