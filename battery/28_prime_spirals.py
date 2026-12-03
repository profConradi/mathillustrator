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
    # 28 · Primes on the Ulam and Sacks spirals

    The same object -- the set of primes up to 40 000 -- drawn in two ways: the integers laid out on Ulam's
    square spiral and on Sacks' spiral $n \mapsto \sqrt n\, e^{2\pi i \sqrt n}$. The layout is a function the user
    writes; the diagonals and curves are the prime-rich quadratic polynomials.
    """)


@app.function
def isprime(n):
    """Primality by trial division, vectorised."""
    n = np.asarray(n)
    p = n > 1
    for d in range(2, int(np.sqrt(n.max())) + 1):
        p &= (n % d != 0) | (n == d)
    return p


@app.function
def ulam(n):
    """Position of n on Ulam's square spiral (1 at the origin)."""
    n = np.asarray(n, float)
    k = np.ceil((np.sqrt(n) - 1) / 2)
    t = 2 * k
    m = (2 * k + 1) ** 2
    side = [n >= m - t, n >= m - 2 * t, n >= m - 3 * t]
    x = np.select(side, [k - (m - n), -k, -k + (m - n - 2 * t)], k)
    y = np.select(side, [-k, -k + (m - n - t), k], k - (m - n - 3 * t))
    return x + 1j * y


@app.function
def sacks(n):
    """Position of n on Sacks' spiral."""
    return np.sqrt(n) * np.exp(2j * np.pi * np.sqrt(n))


@app.cell
def _():
    # battery
    P = mi.region(isprime, on=mi.integers(1, 40000))
    mi.compare(mi.project(P, ulam), mi.project(P, sacks))


if __name__ == "__main__":
    app.run()
