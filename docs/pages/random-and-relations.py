import marimo

__generated_with = "0.26.0"
app = marimo.App(width="medium", app_title="Random and relations · MathIllustrator")


@app.cell(hide_code=True)
async def _():
    # Setup. In the browser (WebAssembly) this installs MathIllustrator from the site.
    import sys

    import marimo as mo
    import numpy as np

    if sys.platform == "emscripten":
        import micropip

        await micropip.install(str(mo.notebook_location() / "public" / "mathillustrator-0.1.0-py3-none-any.whl"))
    import mathillustrator as mi
    return mi, mo, np


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    [MathIllustrator](index.html) · [Getting started](getting-started.html) · [Concepts](concepts.html) · [Maps and regions](maps-and-regions.html) · [Dynamics](dynamics.html) · [Generation](generation.html) · **Random and relations** · [Operators](operators.html) · [Colours](colours.html) · [Agents](agents.html) · [Course](course.html) · [Reference](reference.html) · [Gallery](gallery.html)

    *This page runs in your browser: every picture is computed here, in Python compiled to WebAssembly.
    To change the code, open the [editable version](random-and-relations.edit.html) and press ▶ (run all).*
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Random objects and relations

    ## Samplers

    `mi.sample(s, ...)` calls a sampler `s(rng, **params)` — `rng` is a NumPy random generator — until it has
    `size` samples (default $10^6$). What it returns decides the picture:

    | `s` returns | Picture |
    |:---|:---|
    | complex numbers, or pairs `(x, y)` | a density on the plane |
    | real numbers | a histogram |
    | a 2D array of `bool` or `int` | one realisation of a lattice |

    The roots of random polynomials with coefficients $\pm 1$ (Littlewood polynomials). A batch of 4000
    polynomials per call, as companion-matrix eigenvalues:
    """)


@app.cell
def _(mi, np):
    def roots(coef):
        """Roots of each row of coefficients (highest degree first)."""
        n = coef.shape[1] - 1
        C = np.zeros((len(coef), n, n))
        C[:, 0, :] = -coef[:, 1:] / coef[:, :1]
        C[:, 1:, :-1] = np.eye(n - 1)
        return np.linalg.eigvals(C).ravel()

    degree = mi.param(14, (4, 20), integer=True)
    mi.sample(lambda rng, n: roots(rng.choice([-1.0, 1.0], (4000, n + 1))), n=degree, size=300_000,
              on=mi.plane(-1.6, 1.6))
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Real samples make a histogram — here the eigenvalues of random symmetric $\pm 1$ matrices, scaled by
    $\sqrt n$: Wigner's semicircle.
    """)


@app.cell
def _(mi, np):
    def wigner(rng, dim):
        A = rng.choice([-1.0, 1.0], (500, dim, dim))
        return np.linalg.eigvalsh(np.triu(A) + np.triu(A, 1).transpose(0, 2, 1)).ravel() / np.sqrt(dim)

    dim = mi.param(30, (4, 80), integer=True)
    mi.sample(wigner, dim=dim, size=60_000)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    A boolean array is a lattice: site percolation on a $128 \times 128$ grid. Invariants of random objects
    — such as `mi.largest`, the largest cluster — are computed on several independent realisations
    (`repeats=`, default 8), and an atlas draws their mean ± one standard deviation
    ([Operators](operators.html)).
    """)


@app.cell
def _(mi):
    p = mi.param(0.59, (0.0, 1.0))
    mi.sample(lambda rng, p: rng.random((128, 128)) < p, p=p)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **Enumerations.** A sampler that returns *every* sample in one call (all $3 \times 3$ matrices with
    given entries, say) is declared with `exhaustive=True`; it is called once.

    ## Processes

    A sampler written as a generator function — with `yield` — is a sequential process: each `yield` is the
    next state, and the reserved parameter `steps` says how many states to advance. Going forward continues
    the run; going back uses snapshots, so animating `steps` costs one run. Langton's ant:
    """)


@app.cell
def _(mi, np):
    def ant(rng, size=100):
        grid = np.zeros((size, size), np.int8)
        i = j = size // 2
        di, dj = -1, 0
        while True:
            di, dj = (dj, -di) if grid[i, j] == 0 else (-dj, di)  # turn right on white, left on black
            grid[i, j] ^= 1
            i, j = (i + di) % size, (j + dj) % size
            yield grid

    walk = mi.param(11000, (0, 12000), integer=True)
    mi.sample(ant, steps=walk)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Relations

    `mi.relation(r, on=...)` draws a relation on a set. The number of arguments of `r` decides how it is read:

    | `r` | Read as |
    |:---|:---|
    | `r(k)` returns an element, or a list of elements | the image(s) of `k`: a function graph (a list gives one colour per relation) |
    | `r(p, q)` returns `bool` | a predicate on pairs, evaluated on all pairs at once |
    | an array | an adjacency matrix |

    The set is `on=`: `mi.cycle(n)` (points on a circle; images need not be integers), `mi.integers(lo, hi)`,
    a list of any elements, or an array of complex points (which are also the positions). With `start=`,
    the set is the closure of `start` under the relation. Without positions, the graph is laid out from its
    distances.

    A small graph laid out this way has its elements written on the nodes (at most 63, if they are short).
    `labels=False` removes them, `labels=True` always writes them.

    Times tables on a circle: $k \mapsto mk \bmod 200$.
    """)


@app.cell
def _(mi):
    m = mi.param(2.0, (0.0, 60.0))
    mi.relation(lambda k, m: m * k, on=mi.cycle(200), m=m)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    A predicate on random points: the random geometric graph, $p \sim q$ when $|p - q| < r$.
    """)


@app.cell
def _(mi, np):
    rng = np.random.default_rng(1)
    cloud = rng.random(200) + 1j * rng.random(200)
    radius = mi.param(0.12, (0.02, 0.3))
    mi.relation(lambda p, q, r: np.abs(p - q) < r, on=cloud, r=radius)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    A closure: the Cayley graph of the symmetric group $S_4$, generated by the permutations typed in the text
    field (in cycle notation). Permutations are tuples, the relation gives their images under each generator.
    """)


@app.cell
def _(mi):
    def compose(p, q):
        return tuple(p[i] for i in q)

    def perm(cycles, n=4):
        """'(0 1 2)' in cycle notation -> the permutation as a tuple."""
        out = list(range(n))
        for c in cycles.replace(")", "").split("("):
            k = [int(x) for x in c.split()]
            for a, b in zip(k, k[1:] + k[:1]):
                out[a] = b
        return tuple(out)

    gens = mi.param("(0 1), (0 1 2 3)")
    mi.relation(lambda g, gens: [compose(g, perm(c)) for c in gens.split(",")], start=(0, 1, 2, 3), gens=gens)
    return


if __name__ == "__main__":
    app.run()
