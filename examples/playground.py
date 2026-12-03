# /// script
# requires-python = ">=3.11"
# dependencies = ["marimo>=0.25.2", "numpy", "mathillustrator"]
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
    # MathIllustrator — playground (phases 1, 2 and 3)

    Every example is a mathematical definition and nothing else. Edit the
    definitions, the domains and the parameter ranges; add your own cells.

    **In every picture:** scroll to zoom · drag to pan · double-click to reset ·
    drag the white points (complex parameters) · the status line shows the cursor coordinates.

    Sections 1–9: explicit objects (`mi.map`), iterative ones (`mi.iterate`), parameters
    (`mi.param`), `mi.atlas` and `mi.animate`. Sections 10–17 (phase 2): implicit objects
    (`mi.region`), generative ones (`mi.generate`), array and point-set parameters,
    `mi.section`, `mi.contact_sheet`, `mi.compare`, `mi.overlay` and `mi.project`.
    Sections 18–24 (phase 3): curves and surfaces in $\mathbb{R}^n$ (drag to rotate in 3D), maps on
    the integers, Poincaré sections of flows, random samplers and processes (`mi.sample`), relations
    (`mi.relation`) and video export (the **video** button under every animation).
    """)


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 1 · A complex function, two parameters

    Domain colouring of $f(z) = z^n - a / z^2$: hue is $\arg f$, the bands are levels of $\log_2|f|$.

    *Try:* drag $a$ on the picture; change $n$; replace the function by
    `np.sin(z) / (z - a)` or `np.exp(1 / (z - a))` and zoom into the essential singularity.
    """)


@app.cell
def _():
    n = mi.param(5, (1, 12), integer=True)
    a = mi.param(0.5 + 0.5j)
    return a, n


@app.cell
def _(a, n):
    mi.map(lambda z, n, a: z**n - a / z**2, n=n, a=a, on=mi.plane(-1.6, 1.6))


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 2 · A real function: one variable on an interval gives a graph

    *Try:* change the interval, or return a pair `(np.cos(t), np.sin(3 * t))` to get a parametric curve.
    """)


@app.cell
def _():
    k = mi.param(3.0, (0.5, 10))
    return (k,)


@app.cell
def _(k):
    mi.map(lambda x, k: np.sin(k * x) * np.exp(-x / 5), k=k, on=mi.interval(0, 20))


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 3 · A closed curve with draggable coefficients

    $\gamma(t) = \sum_k a_k e^{ikt}$: a complex function of a real variable is drawn as a curve.
    The coefficients are a vector of complex numbers, so they become points in the pad.

    *Try:* add coefficients to the array; use `np.exp(1j * k * t)` with negative `k`.
    """)


@app.function
def fourier_curve(t, coef):
    """Sum of coef[k] * exp(i k t)."""
    k = np.arange(len(coef))
    return np.exp(1j * np.outer(t, k)) @ coef


@app.cell
def _():
    coef = mi.param(np.array([0, 1, 0.35j, -0.2, 0.15 + 0.1j]), mi.plane(-1.5, 1.5))
    return (coef,)


@app.cell
def _(coef):
    mi.map(fourier_curve, coef=coef, on=mi.interval(0, 2 * np.pi))


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 4 · Mandelbrot set as the atlas of the Julia sets

    The same object $z \mapsto z^2 + c$; the atlas draws the escape time of the critical
    point $0$ over the $c$-plane. **Click the map**: $c$ moves (also in the cell above)
    and the Julia set for that $c$ appears on the right. Zoom the map to explore.

    *Try:* `z**3 + c` (then the critical point is still 0), or `z**2 + c + 0.1 / z**2`
    with `seed=1` — invariants are generic, not tied to this family.
    """)


@app.cell
def _():
    c = mi.param(-0.75 + 0.1j)
    return (c,)


@app.cell
def _(c):
    julia = mi.iterate(lambda z, c: z**2 + c, c=c, on=mi.plane(-1.7, 1.7))
    mi.atlas(julia, mi.escape_time(seed=0), over={"c": mi.plane(-2.2, 0.8, -1.4, 1.4)})


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 5 · Orbits of a planar map: the Hénon attractor

    With `seeds=` an iteration draws orbits (here 20 000 points from one seed).

    *Try:* $a$ near 1.06 (a periodic window); several seeds `seeds=[(0.1, 0.1), (-0.5, 0.2)]`;
    the standard map `lambda x, y, K: ((x + y + K*np.sin(x)) % (2*np.pi), (y + K*np.sin(x)) % (2*np.pi))`.
    """)


@app.cell
def _():
    ha = mi.param(1.4, (1.0, 1.42))
    return (ha,)


@app.cell
def _(ha):
    mi.iterate(lambda x, y, a, b: (1 - a * x**2 + y, b * x), a=ha, b=0.3, seeds=[(0.1, 0.1)], steps=20000)


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 6 · A forced flow: Duffing oscillator

    `flow=True` integrates the field (RK4). An argument named `t` receives the time,
    so non-autonomous systems need no special syntax (for maps the reserved name is `n`).
    The faint streamlines are the field at $t = 0$.

    *Try:* raise $\gamma$ towards 0.5 and watch the orbit become chaotic; then make an atlas
    of `mi.lyapunov` over `"g"` (copy the pattern of section 7).
    """)


@app.cell
def _():
    g = mi.param(0.3, (0.0, 0.6))
    return (g,)


@app.cell
def _(g):
    mi.iterate(lambda x, y, t, d, g: (y, -d * y + x - x**3 + g * np.cos(1.2 * t)), flow=True,
               d=0.25, g=g, seeds=[(1, 0)], steps=8000, on=mi.plane(-2, 2))


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 7 · One object, several invariants

    The logistic map once, three atlases over the same parameter: the attractor
    (a set: bifurcation diagram), the period (a number) and the Lyapunov exponent.
    They share the control $r$, so clicking any of them moves all three markers.
    """)


@app.cell
def _():
    r = mi.param(3.5, (2.8, 4))
    return (r,)


@app.cell
def _(r):
    logistic = mi.iterate(lambda x, r: r * x * (1 - x), r=r, on=mi.interval(0, 1))
    return (logistic,)


@app.cell
def _(logistic):
    mi.atlas(logistic, mi.attractor, over="r")


@app.cell
def _(logistic):
    mi.atlas(logistic, mi.period, over="r")


@app.cell
def _(logistic):
    mi.atlas(logistic, mi.lyapunov, over="r")


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 8 · Animation along a path

    A parameter travels along a path — a function of $t \in [0, 1)$, a pair `(lo, hi)`
    (there and back), or a list of values (a closed polygon). Frames stream in as they are computed.
    The **video** button exports an mp4 (`anim.save("file.mp4")` does the same from code).
    """)


@app.cell
def _(a, n):
    rotating = mi.map(lambda z, n, a: z**n - a / z**2, n=n, a=a, on=mi.plane(-1.6, 1.6))
    mi.animate(rotating, "a", lambda t: 0.7 * np.exp(2j * np.pi * t), frames=48)


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 9 · Escape hatch: the raw data is always there

    `obj.data()` returns arrays, `obj.render()` the intermediate form (raster / lines / points),
    `obj.at(name=value)` the same object with a parameter fixed, and any function
    `obj -> array` works as an invariant in `mi.atlas`.
    """)


@app.cell
def _():
    hen = mi.iterate(lambda x, y, a, b: (1 - a * x**2 + y, b * x), a=1.4, b=0.3, seeds=[(0.1, 0.1)], steps=5000)
    orbit = hen.data()["orbits"]  # (steps + 1, 2 coordinates, 1 seed)
    layers = hen.render()
    {"orbit shape": orbit.shape, "x range": (orbit[:, 0].min(), orbit[:, 0].max()),
     "layers": [type(l).__name__ for l in layers.layers], "extent": layers.extent}


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 10 · Implicit curves: a function that vanishes

    A region whose function returns real numbers is the curve where it vanishes
    ($\{g < 0\}$ is lightly shaded). Here the Cassini ovals $|z - 1|\,|z + 1| = k$;
    the atlas counts the components as $k$ and $e$ vary: one oval, or two.

    *Try:* `lambda x, y, k: x**4 + y**4 - k * x * y - 1`; a predicate such as
    `np.sin(x * y) > k / 3` (a set); `mi.area` instead of `mi.components`.
    """)


@app.cell
def _():
    level = mi.param(0.9, (0.1, 2), label="k")
    foci = mi.param(1.0, (0.2, 1.5), label="e")
    return foci, level


@app.cell
def _(foci, level):
    cassini = mi.region(lambda z, k, e: np.abs(z - e) * np.abs(z + e) - k, k=level, e=foci, on=mi.plane(-2, 2))
    mi.atlas(cassini, mi.components, over={"k": (0.1, 2), "e": (0.2, 1.5)})


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 11 · A point set that grows: a partition by nearest site

    `mi.points` is a set of points of variable size. **Click** the picture to add one,
    drag to move, **right-click** to remove. A function returning integers is a partition.

    *Try:* `np.argmin(np.abs(z[..., None] - s) ** 1.5 ...)`, or label by the *second* nearest site
    `np.argsort(np.abs(z[..., None] - s), axis=-1)[..., 1]`.
    """)


@app.cell
def _():
    sites = mi.points([0.4 + 0.3j, -0.6 + 0.2j, 0.1 - 0.5j])
    return (sites,)


@app.cell
def _(sites):
    mi.region(lambda z, s: np.argmin(np.abs(z[..., None] - s), axis=-1), s=sites, on=mi.plane(-1, 1))


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 12 · Sections of a region in three dimensions

    A predicate of $(x, y, w)$ cannot be drawn directly; `mi.section` fixes $w$, which
    becomes an ordinary parameter (a slider here, and something an atlas could sweep).
    This is a slice of a torus-like surface thickened into a solid.
    """)


@app.cell
def _():
    w = mi.param(0.0, (-1, 1))
    return (w,)


@app.cell
def _(w):
    solid = mi.region(lambda x, y, w: (np.hypot(x, y) - 1.2) ** 2 + w**2 < 0.25 + 0.1 * np.cos(5 * np.arctan2(y, x)),
                      on=mi.plane(-2, 2))
    mi.section(solid, w=w)


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 13 · An iterated function system with editable matrices

    Three affine maps $[A \mid b]$ as a stack of $2 \times 3$ matrices: **drag a cell sideways**
    to change it (shift for fine steps, double-click to type). The contact sheet varies one entry.

    *Try:* add a fourth matrix; make one map a rotation by 90°.
    """)


@app.cell
def _():
    T = mi.param(np.array([[[0.5, 0, 0], [0, 0.5, 0]], [[0.5, 0, 0.5], [0, 0.5, 0]], [[0.5, 0, 0.25], [0, 0.5, 0.5]]]))
    return (T,)


@app.cell
def _(T):
    gasket = mi.generate(T, on=mi.plane(-0.1, 1.1, -0.1, 1.1))
    mi.contact_sheet(gasket, over={"generators[2, 0, 1]": np.linspace(-0.3, 0.3, 6)})


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 14 · Rewriting rules and a turtle

    The dragon curve. Rules are separated by `;`. `F`/`G` draw, `f` moves, `+`/`-` turn by the angle,
    `[`/`]` save and restore the turtle.

    *Try:* the Hilbert curve `X -> +YF-XFX-FY+; Y -> -XF+YFY+FX-` with start `X` and angle 90.
    """)


@app.cell
def _():
    rules = mi.param("F -> F+G; G -> F-G")
    depth = mi.param(10, (1, 14), integer=True)
    return depth, rules


@app.cell
def _(depth, rules):
    mi.generate(rules, start="F", depth=depth, angle=90)


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 15 · A cellular automaton with five neighbours

    The local rule takes as many cells as it declares: here the *totalistic* rules of width 5,
    where the new state depends on the sum of the five cells. The contact sheet shows the 64 codes.
    """)


@app.cell
def _():
    code = mi.param(10, (0, 63), integer=True)
    return (code,)


@app.cell
def _(code):
    ca5 = mi.generate(lambda a, b, c, d, e, code: (code >> (a + b + c + d + e)) & 1, code=code, depth=80)
    mi.contact_sheet(ca5, over={"code": range(64)})


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 16 · Two views of the same orbits: `compare`, `overlay`, `project`

    The billiard in a disc, in Birkhoff coordinates $(\varphi, \alpha)$: $\varphi \mapsto \varphi + 2\alpha$.
    On the right, the same orbits projected to the table, over the table itself.
    **Click** on the left to add an orbit.
    """)


@app.cell
def _():
    shots = mi.points([(0.3, 0.8), (1.0, 1.3)], mi.plane(0, 2 * np.pi, 0, np.pi))
    return (shots,)


@app.cell
def _(shots):
    disc = mi.iterate(lambda phi, alpha: ((phi + 2 * alpha) % (2 * np.pi), alpha), seeds=shots, steps=60,
                      on=mi.plane(0, 2 * np.pi, 0, np.pi))
    table = mi.map(lambda t: np.exp(1j * t), on=mi.interval(0, 2 * np.pi))
    mi.compare(disc, mi.overlay(table, mi.project(disc, lambda phi: np.exp(1j * phi), join=True)))


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 17 · Linked views

    Two objects on the same domain share pan and zoom: zoom one, the other follows.
    A function and its derivative.
    """)


@app.cell
def _():
    mi.compare(mi.map(lambda z: np.sin(z) / z, on=mi.plane(-6, 6)),
               mi.map(lambda z: (z * np.cos(z) - np.sin(z)) / z**2, on=mi.plane(-6, 6)))


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 18 · Curves and surfaces in space

    A map with three components is a curve (one variable) or a surface (two) in $\mathbb{R}^3$, drawn
    as a 3D scene: **drag to rotate**, scroll to zoom. With more components, `mi.project` brings it down:
    here the Lorenz attractor, an orbit in $\mathbb{R}^3$, is projected *as is*.

    *Try:* `lambda u, v: (np.cos(u) * np.cosh(v), np.sin(u) * np.cosh(v), v)` (a catenoid) on `mi.plane(0, 2 * np.pi, -1, 1)`.
    """)


@app.cell
def _():
    twist = mi.param(1.0, (0.0, 3.0))
    return (twist,)


@app.cell
def _(twist):
    strip = mi.map(lambda u, v, twist: ((1 + v / 2 * np.cos(twist * u / 2)) * np.cos(u),
                                        (1 + v / 2 * np.cos(twist * u / 2)) * np.sin(u),
                                        v / 2 * np.sin(twist * u / 2)),
                   twist=twist, on=mi.plane(0, 2 * np.pi, -1, 1))
    lorenz = mi.iterate(lambda x, y, z: (10 * (y - x), x * (28 - z) - y, x * y - 8 / 3 * z), flow=True,
                        seeds=[(1.0, 1.0, 20.0)], dt=0.01, steps=6000)
    mi.compare(strip, mi.project(lorenz, lambda x, y, z: (x, y, z), join=True))


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 19 · A map on the integers

    On `mi.integers(lo, hi)` every integer is a seed: the picture shows how many steps it takes to reach
    a cycle, coloured by the cycle (the title lists them). Here the sum of the squares of the digits:
    the *happy numbers* reach $1$, all the others the cycle through $4$.

    *Try:* the sum of the cubes of the digits (`d ** 3`): several cycles appear.
    """)


@app.function
def digit_power_sum(n, k=2):
    """Sum of the k-th powers of the decimal digits of n (vectorised)."""
    n = np.asarray(n).copy()
    out = np.zeros_like(n)
    while np.any(n > 0):
        out += (n % 10) ** k
        n //= 10
    return out


@app.cell
def _():
    mi.iterate(lambda n: digit_power_sum(n), on=mi.integers(1, 2000))


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 20 · Poincaré section of a flow

    `mi.section(flow, z=27)` records where each orbit crosses the plane $z = 27$ upwards and shows the
    remaining coordinates. The seeds may be a **function of the parameters** — here they depend on $\rho$
    only through the definition, so moving $\rho$ re-integrates everything.
    """)


@app.cell
def _():
    rho = mi.param(28.0, (20.0, 40.0))
    return (rho,)


@app.cell
def _(rho):
    lorenz_rho = mi.iterate(lambda x, y, z, rho: (10 * (y - x), x * (rho - z) - y, x * y - 8 / 3 * z), flow=True,
                            rho=rho, seeds=[(1.0, 1.0, 20.0), (-3.0, 2.0, 30.0)], dt=0.01, steps=20000)
    mi.section(lorenz_rho, z=27)


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 21 · Random samples: a histogram and a density

    A sampler gets a random generator `rng` and the parameters. Real numbers are drawn as a histogram,
    complex numbers (or pairs) as a density on the plane. Left: eigenvalues of random symmetric $\pm 1$
    matrices, scaled by $\sqrt n$ (Wigner's semicircle). Right: eigenvalues of the non-symmetric ones
    (the circular law, with real eigenvalues piling up on the axis).
    """)


@app.cell
def _():
    dim = mi.param(40, (4, 120), integer=True)
    return (dim,)


@app.cell
def _(dim):
    def symmetric_signs(rng, dim):
        A = rng.choice([-1.0, 1.0], (2000, dim, dim))
        return np.linalg.eigvalsh(np.triu(A) + np.triu(A, 1).transpose(0, 2, 1)).ravel() / np.sqrt(dim)

    semicircle = mi.sample(symmetric_signs, dim=dim, size=200_000)
    circle = mi.sample(lambda rng, dim: np.linalg.eigvals(rng.choice([-1.0, 1.0], (500, dim, dim))).ravel()
                       / np.sqrt(dim), dim=dim, size=200_000, on=mi.plane(-1.3, 1.3))
    mi.compare(semicircle, circle)


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 22 · A process: Langton's ant

    A generator function is a sequential process: each `yield` is the next state, and `steps` says how
    far to go. A 2D array of integers is drawn as a lattice. The ant turns right on white, left on black,
    flips the cell and moves on; after about 10 000 steps of chaos it builds a "highway".
    """)


@app.function
def langton(rng, size=120):
    """Langton's ant on a torus; yields the grid after every step."""
    grid = np.zeros((size, size), np.int8)
    i = j = size // 2
    di, dj = -1, 0
    while True:
        if grid[i, j] == 0:
            di, dj = dj, -di  # turn right
        else:
            di, dj = -dj, di  # turn left
        grid[i, j] ^= 1
        i, j = (i + di) % size, (j + dj) % size
        yield grid


@app.cell
def _():
    ant = mi.sample(langton, steps=11000)
    mi.animate(ant, "steps", (0, 12000), frames=60)


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 23 · Relations: a predicate on arbitrary elements

    The elements can be anything — here the 2-element subsets of $\{0, \dots, 4\}$ — and the relation a
    predicate on pairs: two subsets are joined when they are disjoint. That is the Petersen graph, laid out
    by stress majorisation on graph distances.

    *Try:* 3-subsets of $\{0, \dots, 6\}$ joined when they meet in exactly one element.
    """)


@app.cell
def _():
    import itertools

    subsets = list(itertools.combinations(range(5), 2))
    mi.relation(lambda p, q: not set(p) & set(q), on=subsets)


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 24 · A spectrum as an atlas

    Any invariant that returns several numbers per parameter value is drawn as a density over the
    parameter: here the eigenvalues of the circulant graph joining $k$ to $k \pm 1$ and $k \pm s$ on
    $\mathbb{Z}/60$, as the step $s$ varies. Click to see the graph.
    """)


@app.cell
def _():
    step = mi.param(7, (2, 29), integer=True)
    return (step,)


@app.cell
def _(step):
    circulant = mi.relation(lambda i, j, s: np.isin((i - j) % 60, (1, 59, s, 60 - s)), on=mi.integers(0, 59), s=step)
    mi.atlas(circulant, mi.spectrum, over="s")



@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 25 · Describing an object (for agents)

    `obj.describe()` is a compact text that an agent can read: the definition as written, the parameters
    with their controls, what is drawn, and summary statistics at the current values. `.facts` holds the
    same as data (`.json()` as JSON). Move the slider: the description follows the parameter.

    *Try:* `print(circulant.describe())` from section 24, or describe an atlas — it lists the regimes of
    its curve and describes the object at the marker.
    """)


@app.cell
def _():
    shift = mi.param(-0.75 + 0.1j)
    return (shift,)


@app.cell
def _(shift):
    rational = mi.map(lambda z, shift: (z**3 - 1) / (z**2 + shift), shift=shift, on=mi.plane(-2, 2))
    mi.compare(rational, mi.atlas(mi.iterate(lambda x, r: r * x * (1 - x), r=mi.param(3.5, (2.5, 4.0)),
                                             on=mi.interval(0, 1)), mi.attractor, over="r"))
    return (rational,)


@app.cell
def _(rational):
    rational.describe()


if __name__ == "__main__":
    app.run()
