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
    import marimo as mo
    import numpy as np

    import mathillustrator as mi


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    # Feigenbaum's universal function in the complex plane

    The period doublings of $f(x) = 1 - \mu x^2$ accumulate at $\mu_\infty = 1.401155\ldots$ There, $f^{2^n}$
    looks the same at every scale near the critical point. Rescaled, it converges to a universal function, the
    even solution with $g(0) = 1$ of the Cvitanović–Feigenbaum equation:

    $$g(z) = \lim_{n\to\infty} \frac{f^{2^n}(s_n z)}{s_n}, \quad s_n = f^{2^n}(0),
    \qquad g(z) = \alpha\, g\big(g(z/\alpha)\big), \quad \alpha = \frac1{g(1)} = -2.502907\ldots$$

    The definition below is this limit, stopped at a finite $n$.
    """)


@app.function
def g(z, n=6):
    def f_iterated(w):
        for _ in range(2 ** int(n)):
            w = 1 - 1.401155189092050604 * w * w
        return w

    s = f_iterated(0.0)
    return f_iterated(s * z) / s


@app.cell
def _():
    n = mi.param(6, (1, 9), integer=True, label="n")
    return (n,)


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## On the real line
    """)


@app.cell
def _(n):
    mi.map(lambda x, n: g(x, n), n=n, on=mi.interval(-6, 6))


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## In the complex plane

    Hue is $\arg g$, the bands are level sets of $\log_2 |g|$. All colours meet at the zeros.

    **White** is where the approximation overflows. It is not simply "outside the domain" of $g$: the maximal
    domain of analyticity is open, simply connected and *dense* in $\mathbb C$, and its complement has empty
    interior (H. Epstein; C. McMullen; X. Buff, *Geometry of the Feigenbaum map*, 1999). The white regions are
    crossed by parts of the domain thinner than a pixel. Zoom out, or zoom in on the edge, to see the hairs.
    """)


@app.cell
def _(n):
    mi.map(lambda z, n: g(z, n), n=n, on=mi.plane(-6, 6))


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## The functional equation

    Left: $g(z)$. Right: $\alpha\, g(g(z/\alpha))$. The second picture is the first function applied twice,
    and it is the same picture. Pan and zoom are linked. With $n = 1$ or $2$ the two differ, since $g$ is
    not yet close to the fixed point.
    """)


@app.cell
def _(n):
    mi.compare(
        mi.map(lambda z, n: g(z, n), n=n, on=mi.plane(-6, 6)),
        mi.map(lambda z, n: g(g(z * g(1.0, n), n), n) / g(1.0, n), n=n, on=mi.plane(-6, 6)),
    )


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## The dynamics of $g$

    Now iterate $g$ itself. The colour is the escape time: the bright web is made of the points that stay
    bounded longest. On $[-1, 1]$ the orbits never escape: almost all of them are attracted to a Cantor set,
    the Feigenbaum attractor.
    """)


@app.cell
def _(n):
    mi.iterate(lambda z, n: g(z, n), n=n, on=mi.plane(-4, 4))


if __name__ == "__main__":
    app.run()
