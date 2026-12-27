"""The lessons of the course: as delivered, with the published solutions, and with wrong answers."""

import ast
import html
import importlib.util
import json
import re
import textwrap
from pathlib import Path

import pytest

import mathillustrator as mi

LESSONS = sorted((Path(__file__).parent.parent / "course").glob("[0-9][0-9]_*.py"))
KINDS = (mi.MathObject, mi.Atlas, mi.Animation, mi.ContactSheet, mi.Compare, mi.Overlay, mi.Projection,
         mi.PoincareSection)
EXERCISE = re.compile(r"^    (\w+) = \.\.\.$", re.M)

each_lesson = pytest.mark.parametrize("path", LESSONS, ids=lambda p: p.stem)


def run(source: str, where: Path):
    """Run the source of a lesson: (outputs, definitions)."""
    where.write_text(source)
    spec = importlib.util.spec_from_file_location(f"lesson_{abs(hash(source))}", where)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.app.run()


def solutions(source: str) -> dict[str, str]:
    """The published solutions, by the name of the object they define."""
    calls = [n for n in ast.walk(ast.parse(source)) if isinstance(n, ast.Call) and getattr(n.func, "id", "") == "help_"]
    codes = [textwrap.dedent(n.args[1].value).strip() for n in calls]
    names = EXERCISE.findall(source)
    assert len(codes) == len(names), "one help_ for each exercise, in the same order"
    for name, code in zip(names, codes):
        assert re.search(rf"^{name} = ", code, re.M), f"the solution does not define {name}"
    return dict(zip(names, codes))


def solve(source: str, answers: dict[str, str]) -> str:
    """The lesson with ``name = ...`` replaced by an answer; its cell asks for what the answer uses."""
    shared = {"mi", "np"} | set(re.findall(r"\w+", " ".join(re.findall(r"^    return (.+)$", source, re.M))))
    for name, code in answers.items():
        body = "\n".join("    " + line if line else "" for line in code.split("\n"))
        before = f"def _():\n    {name} = ...\n"
        assert before in source, name
        names = [n for n in ast.walk(ast.parse(code)) if isinstance(n, ast.Name)]
        uses = sorted({n.id for n in names} & shared - {n.id for n in names if isinstance(n.ctx, ast.Store)})
        source = source.replace(before, f"def _({', '.join(uses)}):\n{body}\n")
    return source


def boxes(outputs) -> list[str]:
    """The text of the check boxes, in order."""
    out = []
    for o in outputs:
        m = re.match(r"<marimo-callout-output data-html='(.*?)'", getattr(o, "text", "") or "", re.S)
        if m:
            out.append(re.sub(r"<[^>]+>", "", json.loads(html.unescape(m.group(1)))))
    return out


def verdicts(outputs) -> list[str]:
    return [re.match(r"\s*(Not started|Not yet|Correct)\.", t).group(1) for t in boxes(outputs)]


@each_lesson
def test_as_delivered_nothing_is_started(path, tmp_path):
    source = path.read_text()
    outputs, _ = run(source, tmp_path / path.name)
    assert verdicts(outputs) == ["Not started"] * len(EXERCISE.findall(source)) != []
    for o in [o for o in outputs if isinstance(o, KINDS)]:  # the examples of the explanations
        assert o.render(size=(48, 48), quality=0.5).layers


@each_lesson
def test_published_solutions_are_correct(path, tmp_path):
    source = path.read_text()
    answers = solutions(source)
    outputs, defs = run(solve(source, answers), tmp_path / path.name)
    assert verdicts(outputs) == ["Correct"] * len(answers)
    for name in answers:
        o = defs[name]
        assert o.render(size=(48, 48), quality=0.5).layers
        o._display_()
        assert "unavailable" not in o.describe()


WRONG = ["42", "mi.map(lambda z: z, on=mi.plane(-1, 1))", "mi.region(lambda x, y: x < y, on=mi.plane(-1, 1))",
         "mi.iterate(lambda x: x / 2, on=mi.interval(0, 1))"]


@each_lesson
@pytest.mark.parametrize("wrong", WRONG)
def test_wrong_answers_get_a_message(path, wrong, tmp_path):
    source = path.read_text()
    names = EXERCISE.findall(source)
    outputs, _ = run(solve(source, {n: f"{n} = {wrong}" for n in names}), tmp_path / path.name)
    assert verdicts(outputs) == ["Not yet"] * len(names)


def test_the_machinery_is_the_same_in_every_lesson():
    cells = {re.search(r"def _\(mo\):\n    # The machinery.*?return check, help_\n", p.read_text(), re.S).group()
             for p in LESSONS}
    assert len(cells) == 1


@each_lesson
def test_solutions_are_short(path):
    """At most five statements use the library, as in the gallery."""
    for name, code in solutions(path.read_text()).items():
        uses = [s for s in ast.walk(ast.parse(code)) if isinstance(s, (ast.Assign, ast.Expr, ast.Return))
                and any(isinstance(n, ast.Name) and n.id == "mi" for n in ast.walk(s))]
        assert 1 <= len(uses) <= 5, name


# answers that are nearly right: the message must point at what is missing
NEARLY = {
    "01_maps": [
        ("beats", "mi.map(lambda x, k: np.sin(k * x) + np.sin((k + 1) * x), k=8, on=mi.interval(0, 20))", "control"),
        ("beats", "mi.map(lambda x, k: np.sin(k * x), k=8, on=mi.interval(0, 20))", "formula is not right"),
        ("rose", "mi.map(lambda t, k: np.cos(k * t), k=mi.param(5, (1, 9), integer=True), on=mi.interval(0, 2 * np.pi))",
         "returns a real number"),
        ("rose", "mi.map(lambda t, k: (np.cos(k * t) * np.cos(t), np.cos(k * t) * np.sin(t)), k=5, on=mi.interval(0, 2 * np.pi))",
         "The curve is right"),
        ("designed", "mi.map(lambda z, a, b: (z - b)**2 / (z - a), a=mi.param(1j), b=mi.param(1 + 0j), on=mi.plane(-2, 2))",
         "the other way round"),
        ("designed", "mi.map(lambda z, a, b: (z - a) / (z - b), a=mi.param(1j), b=mi.param(1 + 0j), on=mi.plane(-2, 2))",
         "make a zero double"),
        ("bending", "mi.map(lambda u, v, s: (np.cosh(v) * np.cos(u), np.cosh(v) * np.sin(u), v + 0 * s), "
         "s=mi.param(0.0, (0, 1)), on=mi.plane(-np.pi, np.pi, -1.5, 1.5))", "The catenoid is right"),
    ],
    "02_regions": [
        ("ball", "mi.region(lambda x, y, p: abs(x)**p + abs(y)**p - 1, p=2.0, on=mi.plane(-1.5, 1.5))", "true or false"),
        ("ball", "mi.region(lambda x, y, p: x**p + y**p < 1, p=mi.param(2.0, (0.5, 8)), on=mi.plane(-1.5, 1.5))",
         "absolute values"),
        ("roots", "mi.region(lambda b, c: np.where(b**2 > 4 * c, 2, 0), on=mi.plane(-3, 3))", "exactly one root"),
        ("triangles", "mi.section(mi.region(lambda a, b, c: ((a < b + c) & (b < a + c) & (c < a + b)).astype(int), "
         "on=mi.plane(0, 3)), c=mi.param(1.0, (0.2, 3)))", "obtuse triangles"),
    ],
    "03_iteration": [
        ("babylon", "mi.iterate(lambda x, a: (x + a / x) / 2, a=mi.param(2.0, (0.5, 9)), seeds=[1.0], "
         "on=mi.interval(0.3, 5))", "Start from 4"),
        ("kaprekar", "mi.iterate(lambda n: n - n[::-1] * 0, on=mi.integers(1, 9999))", "3524 to 3087"),
    ],
    "04_planar_dynamics": [
        ("ship", "mi.iterate(lambda z, c: z**2 + c, c=mi.param(0.1j), on=mi.plane(-2, 2))", "absolute values"),
        ("ginger", "mi.iterate(lambda x, y: (1 - y + abs(x), x), seeds=[(1, 2)], steps=3000, on=mi.plane(-10, 10))",
         "seeds are fixed"),
        ("hunt", "mi.iterate(lambda x, y, a: (x * (a - y), y * (x - 1)), a=1.0, on=mi.plane(0, 5))", "flow=True"),
        ("halley", "mi.iterate(lambda z: z - (z**4 - 1) / (4 * z**3), on=mi.plane(-2, 2))", "Newton"),
    ],
    "05_generation": [
        ("pascal", "mi.generate(lambda l, c, r, m: (l + c + r) % m, m=3, depth=81)", "left and right"),
        ("hilbert", "mi.generate('L -> +RF-LFL-FR+; R -> -LF+RFR-FL-', start='L', depth=4, angle=90)",
         "letter by letter"),
        ("fractions", "mi.generate([lambda z: z / (1 + 1j), lambda z: (z + 1) / (1 + 1j)], on=mi.plane(-1.5, 1.5))",
         "The digit 0"),
    ],
    "06_chance": [
        ("dice", "mi.sample(lambda rng, n: n * rng.integers(1, 7, 20_000), n=2, size=200_000)", "too spread out"),
        ("ends", "mi.sample(lambda rng, n: n * np.exp(2j * np.pi * rng.random(20_000)), n=3, size=100_000)",
         "independent directions"),
        ("ends", "mi.sample(lambda rng, n: rng.choice([1, -1, 1j, -1j], (20_000, n)).sum(1), n=3, size=100_000)",
         "Every direction"),
        ("village", "mi.sample(majority, steps=mi.param(1, (0, 300), integer=True))", "with probability"),
    ],
    "07_relations": [
        ("divisors", "mi.relation(lambda a, b: np.gcd(a, b) == 1, on=mi.integers(1, 24))", "remainder"),
        ("knight", "mi.relation(lambda p, q: abs(p[0] - q[0]) + abs(p[1] - q[1]) == 1, "
         "on=[(i, j) for i in range(4) for j in range(4)])", "The moves are not right"),
        ("symmetries", "mi.relation(lambda g, n: [((g[0] + 1) % n, g[1]), (g[0], 1 - g[1])], n=6, start=(0, 0))",
         "backwards"),
    ],
    "08_operators": [
        ("turning", "mi.animate(mi.map(lambda z, a: (z - a) / (1 - np.conj(a) * z), a=0.6, on=mi.plane(-1.5, 1.5)), "
         "'a', (0, 0.6))", "stay on the circle"),
        ("staircase", "mi.atlas(mi.iterate(lambda x, w, k: x + w + k / (2 * np.pi) * np.sin(2 * np.pi * x), "
         "w=mi.param(0.3, (0, 1)), k=mi.param(0.9, (0, 1)), on=mi.interval(0, 1)), "
         "lambda o: 2 * o.values()['w'], over='w')", "should be w"),
    ],
    "09_formulas": [
        ("tangent", "mi.overlay(mi.map(lambda x: x**3 - 3 * x, on=mi.interval(-3, 3)), "
         "mi.map(lambda x: x, on=mi.interval(-3, 3)))", "SymPy formulas"),
        ("tangent", "mi.overlay(mi.map(x**3 - 3*x, on=mi.interval(-3, 3)), "
         "mi.map((q := mi.param(0.5, (-1, 1), label='p'))**3 - 3*q + (3*q**2 - 3)*(x - q), on=mi.interval(-3, 3)))",
         "Now make p a control"),
        ("tangent", "mi.overlay(mi.map(x**3 - 3*x, on=mi.interval(-3, 3)), "
         "mi.map((q := mi.param(0.5, (-2, 2), label='p'))**3 - 3*q, on=mi.interval(-3, 3)))", "tangent is not right"),
        ("powers", "mi.region(x**y < y**x, on=mi.plane(0.5, 6))", "This is a set"),
        ("powers", "mi.region(sp.Eq(x**y, y**x), on=mi.plane(0, 6))", "domain"),
        ("motion", "mi.map((y, -x**2), on=mi.plane(-2, 2))", "needs the control a"),
        ("motion", "mi.map(y**2 / 2 + x**3 / 3, on=mi.plane(-2, 2))", "pair"),
        ("evolute", "mi.overlay(mi.map((sp.cos(t), (q := mi.param(0.6, (0.2, 1), label='b')) * sp.sin(t)), "
         "on=mi.interval(0, 2 * np.pi)), mi.map((sp.cos(t), q * sp.sin(t)), on=mi.interval(0, 2 * np.pi)))",
         "evolute is not right"),
    ],
}


@pytest.mark.parametrize("lesson, name, answer, message",
                         [(k, *row) for k, rows in NEARLY.items() for row in rows])
def test_the_message_says_what_is_missing(lesson, name, answer, message, tmp_path):
    path = next(p for p in LESSONS if p.stem == lesson)
    outputs, _ = run(solve(path.read_text(), {name: f"{name} = {answer}"}), tmp_path / path.name)
    text = [t for t in boxes(outputs) if "Not yet." in t]
    text = [re.sub(r"\|\|\(|\|\|\)", "", t) for t in text]
    assert len(text) == 1 and message in text[0], text
