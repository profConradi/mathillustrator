# /// script
# requires-python = ">=3.11"
# dependencies = ["marimo>=0.26,<0.27", "numpy", "mathillustrator"]
#
# [tool.uv.sources]
# mathillustrator = { path = "..", editable = true }
# ///

import marimo

__generated_with = "0.26.0"
app = marimo.App(width="medium", app_title="Course 7 · Relations · MathIllustrator")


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

    return control, value


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Lesson 7 · Relations

    Who divides whom, which squares a knight can reach, which number follows another: these are *relations* between the
    elements of a set. `mi.relation` draws the elements as points and joins those that are related.

    **First run the whole notebook**, with the ▶ button at the bottom right. Then replace each `...` and run its cell.

    ## 1 · A condition on two elements

    ```python
    mi.relation(lambda a, b: condition, on=set)
    ```

    A function of **two** variables is read as a question: are `a` and `b` related? It receives arrays with all the pairs at
    once, so use NumPy functions, and join conditions with `&` and `|`. An element is never joined to itself.

    `on=mi.integers(1, 15)` is the set of whole numbers from 1 to 15. The library finds a good position for the points, and
    writes the elements on them when there are not too many (`labels=False` removes them, `labels=True` forces them).

    Join two numbers when their sum is a perfect square. Can you write the numbers from 1 to 15 in a row, so that each two
    neighbours add up to a square? The picture answers:
    """)


@app.cell
def _(mi, np):
    mi.relation(lambda a, b: np.isin(a + b, [4, 9, 16, 25]), on=mi.integers(1, 15))


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Exercise 1 · Divisors

    On the whole numbers from 1 to 24, join $a$ and $b$ when **$a$ divides $b$**. Call the object `divisors`.

    Which number is joined to all the others? Which ones are joined only to that?
    """)


@app.cell
def _():
    divisors = ...
    divisors
    return (divisors,)


@app.cell(hide_code=True)
def _(check, divisors, mi, np, value):
    _a, _b = (v.ravel() for v in np.meshgrid(np.arange(1, 25), np.arange(1, 25)))
    _off = _a != _b
    check(
        divisors,
        ("`divisors` should be an object made with `mi.relation(...)`.", lambda o: isinstance(o, mi.Relation)),
        ("The set should be the whole numbers from 1 to 24: `on=mi.integers(1, 24)`.",
         lambda o: o.on == mi.integers(1, 24)),
        ("The function should have two variables, `a` and `b`.", lambda o: len(o.state_names) == 2),
        ("The result should be true or false: compare the remainder with 0.",
         lambda o: np.asarray(value(o, _a, _b)).dtype == bool),
        ("The condition is not right: $a$ divides $b$ when the remainder of $b$ divided by $a$ is 0.",
         lambda o: (value(o, _a, _b) == (_b % _a == 0))[_off].all() or (value(o, _a, _b) == (_a % _b == 0))[_off].all()
         or (value(o, _a, _b) == ((_b % _a == 0) | (_a % _b == 0)))[_off].all()),
        done="1 is joined to everything. Joined only to 1 are 13, 17, 19 and 23: the primes whose double is beyond 24.",
    )


@app.cell(hide_code=True)
def _(help_):
    help_(
        "The remainder of `b` divided by `a` is `b % a`.",
        """
    divisors = mi.relation(lambda a, b: b % a == 0, on=mi.integers(1, 24))
    """,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2 · Elements of any kind

    `on=` can be a **list**: of pairs, words, sets... If the elements are pairs, then `p[0]` and `p[1]` are their first and
    second components, again for all the pairs of elements at once.

    ```python
    [(i, j) for i in range(3) for j in range(3)]     # the nine squares of a 3 × 3 board
    ```

    A king moves by one square in any direction:
    """)


@app.cell
def _(mi, np):
    mi.relation(
        lambda p, q: np.maximum(abs(p[0] - q[0]), abs(p[1] - q[1])) == 1,
        on=[(i, j) for i in range(3) for j in range(3)],
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Exercise 2 · The knight

    A knight moves by two squares in one direction and by one in the other. On a $4 \times 4$ board, join two squares when a
    knight can go from one to the other. Call the object `knight`.

    The library does not know that it is a chessboard. What shape does it find?
    """)


@app.cell
def _():
    knight = ...
    knight
    return (knight,)


@app.cell(hide_code=True)
def _(check, knight, mi, np):
    _squares = [(i, j) for i in range(4) for j in range(4)]
    _jumps = np.array([[abs((i - k) * (j - m)) == 2 for k, m in _squares] for i, j in _squares], float)

    check(
        knight,
        ("`knight` should be an object made with `mi.relation(...)`.", lambda o: isinstance(o, mi.Relation)),
        ("The set should have 16 elements, the squares of the board.", lambda o: len(o.elements()) == 16),
        ("The moves are not right. From the corner `(0, 0)` a knight should reach `(1, 2)` and `(2, 1)`, and nothing else.",
         lambda o: np.allclose(np.linalg.eigvalsh(np.asarray(o.adjacency(), float)), np.linalg.eigvalsh(_jumps))),
        done="Every move changes the colour of the square. On this board a knight cannot visit every square once: two "
        "opposite corners are joined to the same two squares, as the picture shows, and so are the other two.",
    )


@app.cell(hide_code=True)
def _(help_):
    help_(
        "The differences of the two coordinates, in absolute value, must be 1 and 2, in some order. Only then is their product 2.",
        """
    knight = mi.relation(
        lambda p, q: abs((p[0] - q[0]) * (p[1] - q[1])) == 2,
        on=[(i, j) for i in range(4) for j in range(4)],
    )
    """,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 3 · Functions on a circle

    A function of **one** variable is read differently: it gives the element that *follows* `k`, and each `k` is joined to its
    image. The set `mi.cycle(n)` is $0, 1, \dots, n - 1$ placed around a circle, with $n$ in the same place as 0, as on a
    clock. So there is no need to take remainders: the circle does it.

    Join $k$ to $s - k$:
    """)


@app.cell
def _(mi):
    mi.relation(lambda k, s: s - k, s=mi.param(30, (0, 100), integer=True), on=mi.cycle(101))


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Exercise 3 · Powers around the clock

    On a clock with 101 hours, join $k$ to $k^p$, with $p$ a control on whole numbers from 2 to 7. Call the parameter `p`
    and the object `powers`. (With larger exponents $k^p$ has too many digits for the computer, and the lines would end in the
    wrong places.)

    For some exponents the picture is full and tidy, for others many points receive no line at all. Why?
    """)


@app.cell
def _():
    powers = ...
    powers
    return (powers,)


@app.cell(hide_code=True)
def _(check, control, mi, np, powers, value):
    _k = np.arange(101, dtype=np.int64)  # in the browser the default is 32 bits
    check(
        powers,
        ("`powers` should be an object made with `mi.relation(...)`.", lambda o: isinstance(o, mi.Relation)),
        ("The set should be a clock with 101 hours: `on=mi.cycle(101)`.", lambda o: o.on == mi.cycle(101)),
        ("The function needs a parameter called `p`.", lambda o: "p" in o.params),
        ("The function should have one variable, $k$.", lambda o: len(o.state_names) == 1),
        ("The image of $k$ is not right: it should be $k^p$.",
         lambda o: all(((np.asarray(value(o, _k, p=p)) - _k**p) % 101 == 0).all() for p in (2, 3, 5))),
        ("The function is right. Now make `p` a control on whole numbers from 2 to 7.",
         lambda o: control(o, "p", 2, 7, integer=True)),
        done="Since 101 is prime, $k \\mapsto k^p$ reaches every number exactly when $p$ has no factor in common with 100: "
        "here 3 and 7. This is the idea of the RSA cipher, where a power hides a number and another power "
        "finds it again.",
    )


@app.cell(hide_code=True)
def _(help_):
    help_(
        "The power is `k**p`, and the circle takes care of the remainder.",
        """
    powers = mi.relation(
        lambda k, p: k**p,
        p=mi.param(2, (2, 7), integer=True),
        on=mi.cycle(101),
    )
    """,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 4 · Everything that can be reached

    Sometimes you do not know the set in advance: you know one element, and the moves. Then use `start=` instead of `on=`,
    and let the function return the **list** of the elements that can be reached in one move. It receives one element at a
    time, and the library collects all of them. Each move has its own colour.

    An old puzzle: you have a jug of 3 litres, one of 5, and a tap. Can you measure exactly 4 litres? A state is the pair of
    the litres in the two jugs; the six moves are to fill a jug, to empty one, and to pour one into the other. Look for a 4
    in the second place, and follow the lines back to `00`:
    """)


@app.cell
def _(mi):
    def moves(state):
        a, b = state
        to_b, to_a = min(a, 5 - b), min(b, 3 - a)
        return [(3, b), (a, 5), (0, b), (a, 0), (a - to_b, b + to_b), (a + to_a, b - to_a)]

    mi.relation(moves, start=(0, 0))


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Exercise 4 ★ · The symmetries of a polygon

    A regular polygon with $n$ sides has $2n$ symmetries: $n$ rotations, and $n$ rotations of the polygon turned over. Write
    each one as a pair $(k, s)$: first turn the polygon over if $s = 1$ (leave it if $s = 0$), then rotate it by $k$ steps,
    with $k$ a remainder modulo $n$.

    Multiplying by the rotation $r$ or by the flip $f$ moves from one symmetry to another:

    $$(k, s)\, r = \begin{cases}(k + 1,\ 0) & \text{if } s = 0\\ (k - 1,\ 1) & \text{if } s = 1\end{cases} \qquad\qquad
      (k, s)\, f = (k,\ 1 - s).$$

    Draw everything that can be reached from $(0, 0)$ with these two moves. Let $n$ be a control on whole numbers from 3 to 12;
    call the parameter `n` and the object `symmetries`.
    """)


@app.cell
def _():
    symmetries = ...
    symmetries
    return (symmetries,)


@app.cell(hide_code=True)
def _(check, control, mi, symmetries, value):
    def _moves(o, g, n):
        return [tuple(int(v) for v in h) for h in value(o, g, n=n)]

    def _is(o, rule, n=5):
        """Do the moves agree with the rule, in either order?"""
        def agrees(i, j):
            return all((_moves(o, (k, s), n)[i], _moves(o, (k, s), n)[j]) == rule(k, s, n)
                       for k in range(n) for s in (0, 1))
        return agrees(0, 1) or agrees(1, 0)

    check(
        symmetries,
        ("`symmetries` should be an object made with `mi.relation(...)`.", lambda o: isinstance(o, mi.Relation)),
        ("The set is not known in advance: use `start=(0, 0)` instead of `on=`.", lambda o: o.start is not None),
        ("The relation needs a parameter called `n`.", lambda o: "n" in o.params),
        ("The function should return the list of the two elements reached by $r$ and by $f$, as pairs.",
         lambda o: len(_moves(o, (0, 0), 5)) == 2 and all(len(h) == 2 for h in _moves(o, (0, 0), 5))),
        ("The rotation should go backwards when the polygon is turned over: look at the case $s = 1$.",
         lambda o: not _is(o, lambda k, s, n: (((k + 1) % n, s), (k, 1 - s)))),
        ("The moves are not right. Remember to take the first component modulo $n$.",
         lambda o: _is(o, lambda k, s, n: (((k + 1 - 2 * s) % n, s), (k, 1 - s)))),
        ("The moves are right. Now make `n` a control on whole numbers from 3 to 12.",
         lambda o: control(o, "n", 3, 12, integer=True)),
        done="Two rings of $n$ elements, one for each side of the polygon, followed in opposite directions and joined by the "
        "flips. This is the *Cayley graph* of the dihedral group. Going around one of the small squares shows that "
        "$r f r f = 1$.",
    )


@app.cell(hide_code=True)
def _(help_):
    help_(
        "Unpack the element with `k, s = g`. The two cases can be written together: the step is `1 - 2 * s`, which is $1$ or $-1$.",
        """
    def apply(g, n):
        k, s = g
        return [((k + 1 - 2 * s) % n, s), (k, 1 - s)]

    symmetries = mi.relation(apply, n=mi.param(6, (3, 12), integer=True), start=(0, 0))
    """,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## What you can do now

    - draw a relation given by a condition on two elements, of any kind;
    - draw a function on a set, in particular on the clock `mi.cycle(n)`;
    - explore what can be reached from one element, with `start=`.

    **To go on:** measure 4 litres with jugs of 3 and 6 litres. What does the picture say?

    **Next:** [Lesson 8 · Operators](https://profconradi.github.io/mathillustrator/course-08-operators.html), or `course/08_operators.py` in the repository.
    """)


if __name__ == "__main__":
    app.run()
