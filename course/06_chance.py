# /// script
# requires-python = ">=3.11"
# dependencies = ["marimo>=0.26,<0.27", "numpy", "mathillustrator"]
#
# [tool.uv.sources]
# mathillustrator = { path = "..", editable = true }
# ///

import marimo

__generated_with = "0.26.0"
app = marimo.App(width="medium", app_title="Course 6 · Chance · MathIllustrator")


@app.cell(hide_code=True)
async def _():
    # Press ▶ at the bottom right to start the lesson.
    # Setup. In the browser (WebAssembly) this installs MathIllustrator from the site.
    import sys

    import marimo as mo
    import numpy as np

    if sys.platform == "emscripten":
        import micropip

        await micropip.install(str(mo.notebook_location() / "public" / "mathillustrator-0.1.1-py3-none-any.whl"))
    import mathillustrator as mi

    return mi, mo, np


@app.cell(hide_code=True)
def _(mo):
    # The machinery of the exercises (the same in every lesson): no need to read it.
    import textwrap

    def check(obj, *tests, done=""):
        """Show the message of the first (message, test) that fails, or ``done``."""
        if obj is ...:
            return mo.callout(mo.md("**Not started.** Replace the `...` above and run the cell."))
        for message, test in tests:
            try:
                passed = bool(test(obj))
            except Exception:  # an object of another kind: the message says what is expected
                passed = False
            if not passed:
                return mo.callout(mo.md(f"**Not yet.** {message}"), kind="warn")
        return mo.callout(mo.md(f"**Correct.** {done}"), kind="success")

    def help_(hint, solution):
        code = textwrap.dedent(solution).strip()
        return mo.accordion({"Hint": mo.md(hint), "Solution": mo.md(f"```python\n{code}\n```")})

    return check, help_


@app.cell(hide_code=True)
def _(mi, np):
    # Used by the checks of this lesson: no need to read it.
    def value(obj, *point, **params):
        """The user's function at a point, whatever the names of its variables."""
        return obj.fn(**dict(zip(obj.state_names, point)), **params)

    def control(obj, name, lo, hi, integer=False):
        """Is the parameter ``name`` a slider from lo to hi?"""
        p = obj.params[name]
        return isinstance(p, mi.Param) and np.allclose(p.range, (lo, hi)) and (p.kind == "integer") == integer

    return (control,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Lesson 6 · Chance

    To study something random, repeat it many times and look at the whole. With `mi.sample` you write one experiment, and
    the library repeats it.

    **First run the whole notebook**, with the ▶ button at the bottom right. Then replace each `...` and run its cell.

    ## 1 · Random numbers

    ```python
    mi.sample(experiment, size=200_000, name=value, ...)
    ```

    The first argument of the experiment is `rng`, a random number generator of NumPy. Use it for all the randomness:

    | | |
    |---|---|
    | `rng.random(5)` | five numbers between 0 and 1 |
    | `rng.integers(1, 7, 5)` | five whole numbers from 1 to 6 (the 7 is excluded) |
    | `rng.normal(size=5)` | five numbers with a Gaussian distribution |

    Each takes a *shape* too: `rng.random((1000, 3))` is a table with 1000 rows and 3 columns.

    To be fast, the experiment should return **many** results at each call, as an array. The library calls it again until it
    has `size` of them, and draws real numbers as a histogram. The $k$-th power of a random number:
    """)


@app.cell
def _(mi):
    mi.sample(lambda rng, k: rng.random(20_000) ** k, k=mi.param(2.0, (0.2, 4)), size=200_000)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Exercise 1 · Many dice

    Roll $n$ dice and add them up. Draw the distribution of the sum, with $n$ a control on whole numbers from 1 to 10. Call the
    parameter `n` and the object `dice`; `size=200_000` is enough. From which $n$ does it begin to look like a bell?
    """)


@app.cell
def _():
    dice = ...
    dice
    return (dice,)


@app.cell(hide_code=True)
def _(check, control, dice, mi, np):
    _rolls = {}

    def _sum_of(o, n):
        """Values for n dice (computed once)."""
        if n not in _rolls:
            _rolls[n] = np.asarray(o.at(n=n).data()["values"], float)
        return _rolls[n]

    check(
        dice,
        ("`dice` should be an object made with `mi.sample(...)`.", lambda o: isinstance(o, mi.Sample)),
        ("The experiment needs a parameter called `n`.", lambda o: "n" in o.params),
        ("The experiment should return one real number for each roll of the $n$ dice.",
         lambda o: "values" in o.at(n=2).data()),
        ("With one die the results should be 1, 2, 3, 4, 5, 6. (Remember that `rng.integers` excludes the upper end.)",
         lambda o: set(np.unique(_sum_of(o, 1))) == set(range(1, 7))),
        ("One die is right. With $n$ dice, the sums should go from $n$ to $6n$, with mean $3.5\\,n$.",
         lambda o: _sum_of(o, 3).min() >= 3 and _sum_of(o, 3).max() <= 18 and abs(_sum_of(o, 3).mean() - 10.5) < 0.1),
        ("The sums are too spread out: is it one die multiplied by $n$, instead of $n$ different dice?",
         lambda o: abs(_sum_of(o, 3).var() - 8.75) < 0.4),
        ("The experiment is right. Now make `n` a control on whole numbers from 1 to 10.",
         lambda o: control(o, "n", 1, 10, integer=True)),
        done="One die is flat, two make a triangle, and from three or four on you see the bell of the central limit theorem. "
        "Its width grows like $\\sqrt n$, while the mean grows like $n$.",
    )


@app.cell(hide_code=True)
def _(help_):
    help_(
        "Roll a table of dice, with one row for each experiment: `rng.integers(1, 7, (20_000, n))`. Then add along the rows with `.sum(axis=1)`.",
        """
    dice = mi.sample(
        lambda rng, n: rng.integers(1, 7, (20_000, n)).sum(axis=1),
        n=mi.param(2, (1, 10), integer=True),
        size=200_000,
    )
    """,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2 · Random points

    If the experiment returns complex numbers, or a pair `(x, y)` of arrays, the picture is the **density** of the points in
    the plane: darker where there are more.

    Choosing a point "at random" in a disc is less obvious than it seems. Here the angle and the radius are both uniform,
    and the points crowd at the centre. With `k = 0.5` they are spread evenly: do you see why?
    """)


@app.cell
def _(mi, np):
    def in_a_disc(rng, k):
        angle = 2 * np.pi * rng.random(20_000)
        radius = rng.random(20_000) ** k
        return radius * np.exp(1j * angle)

    mi.sample(in_a_disc, k=mi.param(1.0, (0.2, 2)), size=200_000)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Exercise 2 · The drunkard's walk

    In 1905 Karl Pearson asked in *Nature*: somebody takes $n$ steps of length 1, each in a direction chosen at random.
    Where are they at the end?

    Draw the density of the **final points** of walks that start at the origin, with $n$ a control on whole numbers from 1
    to 30. Call the parameter `n` and the object `ends`. Look at $n = 1, 2, 3$ first.
    """)


@app.cell
def _():
    ends = ...
    ends
    return (ends,)


@app.cell(hide_code=True)
def _(check, control, ends, mi, np):
    _final = {}

    def _points(o, n):
        """Final points of walks of n steps (computed once)."""
        if n not in _final:
            _final[n] = np.asarray(o.at(n=n).data()["points"]).ravel()
        return _final[n]

    check(
        ends,
        ("`ends` should be an object made with `mi.sample(...)`.", lambda o: isinstance(o, mi.Sample)),
        ("The experiment needs a parameter called `n`.", lambda o: "n" in o.params),
        ("The experiment should return points: complex numbers, or a pair `(x, y)`.",
         lambda o: "points" in o.at(n=1).data()),
        ("After one step the distance from the origin should be 1.", lambda o: np.allclose(abs(_points(o, 1)), 1, atol=1e-5)),
        ("Every direction should be possible, with the same probability.",
         lambda o: abs(np.mean(_points(o, 1))) < 0.02 and abs(np.mean(_points(o, 1) ** 4)) < 0.05),
        ("One step is right. After $n$ steps the mean of the square of the distance should be $n$: take $n$ independent "
         "directions for each walk, and add.", lambda o: abs(np.mean(abs(_points(o, 5)) ** 2) - 5) < 0.2),
        ("The experiment is right. Now make `n` a control on whole numbers from 1 to 30.",
         lambda o: control(o, "n", 1, 30, integer=True)),
        done="One step gives a circle, two a disc with a dense centre, three a disc with a sharp ring at distance 1. "
        "Then the Gaussian takes over, as with the dice: the typical distance is only $\\sqrt n$.",
    )


@app.cell(hide_code=True)
def _(help_):
    help_(
        "A step in a random direction is `np.exp(2j * np.pi * rng.random())`. Make a table with one row for each walk and `n` columns, and add along the rows.",
        """
    def final_points(rng, n):
        directions = 2 * np.pi * rng.random((20_000, n))
        return np.exp(1j * directions).sum(axis=1)

    ends = mi.sample(final_points, n=mi.param(3, (1, 30), integer=True), size=300_000)
    """,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 3 · Processes: one step after the other

    Until now each result was independent. To follow **one** random object as it evolves, write the experiment with `yield`:

    ```python
    def process(rng):
        state = ...                # the beginning
        while True:
            yield state            # show the state, and wait
            state = ...            # one step
    ```

    The special parameter `steps=` says how many steps to make. If it is a control, you can run the process forwards and
    backwards. If the state is an array of complex numbers, the picture shows all its points (as squares of side 1).

    500 particles start at the origin, and at every step each one moves to a neighbouring point:
    """)


@app.cell
def _(mi, np):
    def diffusion(rng):
        particles = np.zeros(500, complex)
        while True:
            yield particles
            particles = particles + rng.choice([1, -1, 1j, -1j], 500)

    mi.sample(diffusion, steps=mi.param(50, (0, 500), integer=True))


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Exercise 3 · The path of one walker

    Now a single walker on the same grid: it starts at 0, and each step is $1$, $-1$, $i$ or $-i$, with equal probabilities.
    The state is the **whole path so far**: an array that starts as $[0]$ and gets one point longer at every step.

    Let `steps` be a control on whole numbers from 0 to 2000. Call the object `walk`.
    """)


@app.cell
def _():
    walk = ...
    walk
    return (walk,)


@app.cell(hide_code=True)
def _(check, control, mi, np, walk):
    def _path(o, steps):
        return np.asarray(o.at(steps=steps).data()["state"]).ravel()

    check(
        walk,
        ("`walk` should be an object made with `mi.sample(...)`.", lambda o: isinstance(o, mi.Sample)),
        ("The experiment should be a process: a function with `yield`.", lambda o: o.process),
        ("The process needs `steps=`.", lambda o: "steps" in o.params),
        ("The state should be an array of complex numbers.", lambda o: _path(o, 20).dtype.kind == "c"),
        ("The state should be the whole path: it should get one point longer at every step.",
         lambda o: len(_path(o, 50)) - len(_path(o, 20)) == 30),
        ("The path should start at 0.", lambda o: _path(o, 50)[0] == 0),
        ("Consecutive points of the path should be neighbours: their difference is 1, -1, $i$ or $-i$.",
         lambda o: np.allclose(abs(np.diff(_path(o, 400))), 1) and
         np.allclose(np.diff(_path(o, 400)) ** 4, 1)),
        ("The walker should use all four directions.", lambda o: len(set(np.diff(_path(o, 400)))) == 4),
        ("The walk is right. Now make `steps` a control on whole numbers from 0 to 2000.",
         lambda o: control(o, "steps", 0, 2000, integer=True)),
        done="Every point of the grid will be visited sooner or later, with probability 1 (Pólya, 1921). In three dimensions "
        "this is false: a drunk bird may never come home.",
    )


@app.cell(hide_code=True)
def _(help_):
    help_(
        "`np.append(path, p)` is the array `path` with one more point `p` at the end; the last point is `path[-1]`.",
        """
    def walker(rng):
        path = np.array([0j])
        while True:
            yield path
            path = np.append(path, path[-1] + rng.choice([1, -1, 1j, -1j]))

    walk = mi.sample(walker, steps=mi.param(500, (0, 2000), integer=True))
    """,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 4 · Random lattices

    If the state is a **table** of `True`/`False` or of whole numbers, the picture is a grid of coloured cells. To compare every
    cell with its neighbours, without loops, move the whole table: `np.roll(s, 1, axis=0)` shifts it down by one row, and what
    falls off the edge comes back on the opposite side.

    A table filled at random; then each cell takes the colour of the majority of the 9 cells around it, itself included:
    """)


@app.cell
def _(mi, np):
    def majority(rng):
        s = rng.random((64, 64)) < 0.5
        while True:
            yield s
            s = sum(np.roll(s, (i, j), (0, 1)).astype(int) for i in (-1, 0, 1) for j in (-1, 0, 1)) >= 5

    mi.sample(majority, steps=mi.param(1, (0, 20), integer=True))


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Exercise 4 ★ · The voter model

    In a village of $64 \times 64$ houses everyone has one of two opinions, at first chosen at random. Every day each person,
    with probability $1/2$, copies the opinion of **one** of the four neighbours (up, down, left, right), chosen at random;
    otherwise nothing changes. The opposite sides of the village are joined.

    Let `steps` be a control on whole numbers from 0 to 300. Call the object `village`. How is it different from the
    majority?
    """)


@app.cell
def _():
    village = ...
    village
    return (village,)


@app.cell(hide_code=True)
def _(check, control, mi, np, village):
    def _state(o, steps):
        return np.asarray(o.at(steps=steps).data()["state"]).astype(int)

    def _changes(o, pairs=4):
        """How often a person changes opinion, by the number of neighbours who disagree (0 to 4)."""
        changed, total = np.zeros(5), np.zeros(5)
        for n in range(1, 1 + pairs):
            s, after = _state(o, n), _state(o, n + 1)
            disagree = sum((np.roll(s, d, a) != s).astype(int) for d in (1, -1) for a in (0, 1))
            for k in range(5):
                changed[k] += ((after != s) & (disagree == k)).sum()
                total[k] += (disagree == k).sum()
        return changed / total

    check(
        village,
        ("`village` should be an object made with `mi.sample(...)`.", lambda o: isinstance(o, mi.Sample)),
        ("The experiment should be a process: a function with `yield`.", lambda o: o.process and "steps" in o.params),
        ("The state should be a table of 64 by 64 cells with two values.",
         lambda o: _state(o, 1).shape == (64, 64) and len(np.unique(_state(o, 1))) == 2),
        ("The states do not change: compute a new table at every step, instead of changing the old one in place.",
         lambda o: (_state(o, 1) != _state(o, 2)).any()),
        ("Someone whose four neighbours all agree with them should never change opinion.", lambda o: _changes(o)[0] == 0),
        ("Someone with only one neighbour who disagrees should change with probability $\\frac12 \\cdot \\frac14$.",
         lambda o: abs(_changes(o)[1] - 1 / 8) < 0.045),
        ("Someone surrounded by the other opinion should change with probability $\\frac12$.",
         lambda o: abs(_changes(o)[4] - 1 / 2) < 0.1),
        ("The model is right. Now make `steps` a control on whole numbers from 0 to 300.",
         lambda o: control(o, "steps", 0, 300, integer=True)),
        done="Large groups form, as with the majority, but their borders stay ragged and never stop moving. In the end one "
        "opinion takes the whole village, and the probability that it wins is the share it had on the first day.",
    )


@app.cell(hide_code=True)
def _(help_):
    help_(
        "Make a list with the four shifted tables, using `np.roll`. Choose a neighbour for everyone with `which = rng.integers(0, 4, s.shape)`, and pick it with `np.select([which == 0, which == 1, which == 2, which == 3], tables)`. Finally `np.where(rng.random(s.shape) < 0.5, copied, s)`.",
        """
    def voters(rng):
        s = rng.random((64, 64)) < 0.5
        while True:
            yield s
            neighbours = [np.roll(s, 1, 0), np.roll(s, -1, 0), np.roll(s, 1, 1), np.roll(s, -1, 1)]
            which = rng.integers(0, 4, s.shape)
            copied = np.select([which == k for k in range(4)], neighbours)
            s = np.where(rng.random(s.shape) < 0.5, copied, s)

    village = mi.sample(voters, steps=mi.param(50, (0, 300), integer=True))
    """,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## What you can do now

    - draw the distribution of a random number, and the density of random points;
    - follow one random process step by step, with `yield` and `steps=`;
    - work on whole tables at once, with `np.roll`.

    **To go on:** start the village with 30% of one opinion instead of 50%. Press the slider `steps` and use the arrow keys.

    **Next:** [Lesson 7 · Relations](https://profconradi.github.io/mathillustrator/course-07-relations.html), or `course/07_relations.py` in the repository.
    """)


if __name__ == "__main__":
    app.run()
