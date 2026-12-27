"""Build the documentation site into ``site/``.

    uv run python docs/build.py              # everything
    uv run python docs/build.py --static     # only the static pages (index, reference, gallery)
    uv run python docs/build.py --serve      # build, then serve on http://localhost:8000

Interactive pages are the marimo notebooks in ``docs/pages``, exported to WebAssembly twice: a
read-only page with the code shown (``name.html``) and an editable one (``name.edit.html``). All
exports share one ``assets/`` folder. The notebooks install MathIllustrator in the browser from
``public/<wheel>``, built here. The static pages are generated from the package itself: the API
reference from the docstrings, the gallery by running the battery notebooks.
"""

from __future__ import annotations

import argparse
import ast
import html
import importlib.util
import inspect
import io
import re
import shutil
import subprocess
import sys
from pathlib import Path

import markdown
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
DOCS = ROOT / "docs"
PAGES = DOCS / "pages"
LESSONS = ROOT / "course"
SITE = ROOT / "site"
sys.path.insert(0, str(ROOT / "src"))

import mathillustrator as mi  # noqa: E402

WHEEL = f"mathillustrator-{mi.__version__}-py3-none-any.whl"

# (file stem, title, one line) -- the order of the navigation
NAV = [
    ("getting-started", "Getting started", "Install, a first object, and what to keep in mind."),
    ("concepts", "Concepts", "Modes, variables and parameters, controls, domains, how the picture is chosen."),
    ("maps-and-regions", "Maps and regions", "Complex functions, graphs and curves, vector fields, surfaces; sets, implicit curves, partitions."),
    ("dynamics", "Dynamics", "Iterated maps and flows: the fate of the plane, orbits, Poincaré sections, maps of the integers."),
    ("generation", "Generation", "Iterated function systems, groups of Möbius maps, L-systems, cellular automata."),
    ("random-and-relations", "Random and relations", "Samplers and processes; relations drawn as graphs and chords."),
    ("operators", "Operators", "Atlases and invariants, contact sheets, compare and overlay, sections, projections, animations."),
    ("colours", "Colours", "One line for the colours of the notebook: themes, roles, palettes."),
    ("agents", "Agents", "obj.describe(): text descriptions an agent can read."),
]
# (file stem in course/, title, one line) -- exported as editable pages course-<stem>.html
COURSE = [
    ("01_maps", "Maps", "Graphs, curves, functions of a complex variable, surfaces; sliders and points to drag."),
    ("02_regions", "Regions", "Sets, curves given by an equation, subdivisions of the plane, sections of a solid."),
    ("03_iteration", "Iteration", "Cobwebs, maps of the integers, periods, the road to chaos."),
    ("04_planar_dynamics", "Dynamics in the plane", "Escape times, orbits, differential equations, basins."),
    ("05_generation", "Generation", "Rows of cells, words drawn by a turtle, sets made of their own images."),
    ("06_chance", "Chance", "Histograms, random points, processes, random lattices."),
    ("07_relations", "Relations", "Conditions on two elements, functions on a clock, everything that can be reached."),
    ("08_operators", "Operators", "Overlays, tables of pictures, films, measures of your own."),
    ("09_formulas", "Formulas", "Definitions written as SymPy formulas: tangents, equations, energies, curvature."),
]
STATIC = [("course", "Course"), ("reference", "Reference"), ("gallery", "Gallery")]


# =====================================================================================
# interactive pages
# =====================================================================================


def course_page(stem: str) -> str:
    return "course-" + stem.replace("_", "-")


def check_pages() -> None:
    """Every page installs the current wheel and carries the same navigation line; links lead to pages."""
    names = {n for n, _, _ in NAV} | {n for n, _ in STATIC} | {"index"}
    lessons = [course_page(stem) for stem, _, _ in COURSE]
    for i, (stem, _, _) in enumerate(COURSE):
        src = (LESSONS / f"{stem}.py").read_text()
        if WHEEL not in src:
            raise SystemExit(f"course/{stem}.py does not install {WHEEL}")
        if re.findall(r"mathillustrator/([\w-]+)\.html\)", src) != lessons[i + 1:i + 2]:
            raise SystemExit(f"course/{stem}.py should link to the next lesson, and only to that")
    for stem, title, _ in NAV:
        src = (PAGES / f"{stem}.py").read_text()
        if WHEEL not in src:
            raise SystemExit(f"{stem}.py does not install {WHEEL}")
        for link in re.findall(r"\]\(([\w.-]+)\.html\)", src):
            base = link.removesuffix(".edit")
            if base not in names:
                raise SystemExit(f"{stem}.py links to a missing page: {link}.html")
        if f"**{title}**" not in src:
            raise SystemExit(f"{stem}.py: the navigation line does not mark '{title}'")


def build_wheel() -> None:
    out = SITE / "public"
    out.mkdir(parents=True, exist_ok=True)
    for old in out.glob("mathillustrator-*.whl"):
        old.unlink()
    subprocess.run(["uv", "build", "--wheel", "-o", str(out), str(ROOT)], check=True, capture_output=True)
    if not (out / WHEEL).exists():
        raise SystemExit(f"the wheel was not built as {WHEEL}")


def export_pages() -> None:
    marimo = [sys.executable, "-m", "marimo"]
    for stem, _, _ in NAV:
        nb = PAGES / f"{stem}.py"
        for suffix, mode in (("", ["--mode", "run", "--show-code"]), (".edit", ["--mode", "edit"])):
            out = SITE / f"{stem}{suffix}.html"
            print("export", out.name, flush=True)
            subprocess.run([*marimo, "export", "html-wasm", str(nb), "-o", str(out), *mode, "-f"], check=True,
                           capture_output=True)
    for stem, _, _ in COURSE:
        out = SITE / f"{course_page(stem)}.html"
        print("export", out.name, flush=True)
        subprocess.run([*marimo, "export", "html-wasm", str(LESSONS / f"{stem}.py"), "-o", str(out), "--mode", "edit",
                        "-f"], check=True, capture_output=True)
    (SITE / "CLAUDE.md").unlink(missing_ok=True)  # written by the exporter; not part of the site


# =====================================================================================
# static pages
# =====================================================================================


def page(title: str, body: str, current: str) -> str:
    links = [("index", "MathIllustrator")] + [(n, t) for n, t, _ in NAV] + STATIC
    nav = " · ".join(f"<b>{html.escape(t)}</b>" if n == current else f'<a href="{n}.html">{html.escape(t)}</a>'
                     for n, t in links)
    return f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>{html.escape(title)}</title><link rel="icon" href="favicon.ico"><link rel="stylesheet" href="style.css">
<link rel="stylesheet" href="https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/katex.min.css">
<script defer src="https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/katex.min.js"></script>
<script defer src="https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/contrib/auto-render.min.js"
 onload="renderMathInElement(document.body, {{delimiters: [{{left: '$$', right: '$$', display: true}}, {{left: '$', right: '$', display: false}}]}})"></script>
</head><body><nav>{nav}</nav><main>
{body}
</main></body></html>
"""


def md(text: str) -> str:
    """Markdown to HTML, leaving $...$ and $$...$$ untouched for KaTeX."""
    maths: list[str] = []

    def keep(m):
        maths.append(html.escape(m.group(0), quote=False))
        return f"\x00{len(maths) - 1}\x00"

    text = re.sub(r"\$\$.+?\$\$|\$[^$\n]+?\$", keep, text, flags=re.S)
    out = markdown.markdown(text, extensions=["tables", "fenced_code"])
    return re.sub("\x00(\\d+)\x00", lambda m: maths[int(m.group(1))], out)


def png(layers_list, path: Path, height: int = 260) -> None:
    """Render one or several objects side by side into a PNG."""
    from PIL import Image

    imgs = []
    for obj in layers_list:
        home = obj.home() if hasattr(obj, "home") else None
        if home is not None:
            w = int(np.clip(height * (home[1] - home[0]) / (home[3] - home[2]), 120, 2.2 * height))
            size = (w, height)
        else:
            ds = obj.default_size()
            size = (int(ds[0] * height / ds[1]), height)
        size = (2 * size[0], 2 * size[1])  # sharp on high-density screens
        imgs.append(Image.open(io.BytesIO(obj.render(None, size).to_png(size))).convert("RGB"))
    gap = 24
    W = sum(i.width for i in imgs) + gap * (len(imgs) - 1)
    canvas = Image.new("RGB", (W, max(i.height for i in imgs)), "white")
    x = 0
    for i in imgs:
        canvas.paste(i, (x, 0))
        x += i.width + gap
    canvas.save(path, optimize=True)


def parts(obj) -> list:
    """The views a displayed object is made of (compare: its views; animation: its first frame)."""
    if isinstance(obj, mi.Compare):
        return [p for o in obj.objs for p in parts(o)]
    if isinstance(obj, mi.Animation):
        return [obj.frame(0)]
    return [obj]


def build_index() -> None:
    img = SITE / "img"
    img.mkdir(exist_ok=True)
    c = -0.75 + 0.1j
    hero = [mi.map(lambda z, c: (z**3 - 1) / (z**2 + c), c=c, on=mi.plane(-2, 2)),
            mi.iterate(lambda z, c: z**2 + c, c=c, on=mi.plane(-1.6, 1.6))]
    png(hero, img / "hero.png", height=300)
    cards = "\n".join(f'<a class="card" href="{n}.html"><b>{html.escape(t)}</b><span>{html.escape(d)}</span></a>'
                      for n, t, d in NAV)
    cards += ('\n<a class="card" href="course.html"><b>Course</b><span>Nine lessons with exercises, checked as '
              'you write.</span></a>\n<a class="card" href="reference.html"><b>Reference</b><span>Every function and object, '
              'from the docstrings.</span></a>\n<a class="card" href="gallery.html"><b>Gallery</b><span>The 30 '
              'problems of the test battery, each in at most five lines.</span></a>')
    body = f"""
<h1>MathIllustrator</h1>
<p class="lead">Explore mathematics in <a href="https://marimo.io">marimo</a> by writing only the definition of
an object. The library chooses the picture, turns parameters into controls and keeps the picture responsive.</p>
<pre><code>import mathillustrator as mi

c = mi.param(-0.75 + 0.1j)
mi.map(lambda z, c: (z**3 - 1) / (z**2 + c), c=c, on=mi.plane(-2, 2))
mi.iterate(lambda z, c: z**2 + c, c=c, on=mi.plane(-1.6, 1.6))</code></pre>
<img class="hero" src="img/hero.png" alt="Domain colouring of a rational function and a filled Julia set">
<p>The pages of this documentation are live notebooks: Python runs in your browser (WebAssembly), so every
picture can be zoomed, dragged and changed. A page takes a few seconds to start the first time, while Python
loads; each page also has an editable version. To learn by doing, follow the <a href="course.html">course</a>.</p>
<div class="cards">{cards}</div>
"""
    (SITE / "index.html").write_text(page("MathIllustrator", body, "index"))


def build_course() -> None:
    cards = "\n".join(f'<a class="card" href="{course_page(s)}.html"><b>{i} · {html.escape(t)}</b>'
                      f'<span>{html.escape(d)}</span></a>' for i, (s, t, d) in enumerate(COURSE, 1))
    body = f"""
<h1>Course</h1>
<p class="lead">Learn MathIllustrator by using it: eight short lessons, with four exercises each.</p>
<p>Every lesson explains a tool, shows a small example, and asks you to write a definition. A box under each exercise
says whether the object is right or what is missing; a hint and a solution are there if you need them. The first
exercises use the mathematics of school, the last one of each lesson (★) that of university. You need a little Python:
functions, and what a NumPy array is.</p>
<p>The lessons run in your browser. Open one, wait for Python to load, and press ▶ at the bottom right to run it.
What you write stays in your browser: to keep it, download the notebook from the menu of the page. The same lessons are
in the folder <a href="https://github.com/profConradi/mathillustrator/tree/main/course"><code>course/</code></a> of the
repository, where they run faster.</p>
<div class="cards">{cards}</div>
"""
    (SITE / "course.html").write_text(page("Course · MathIllustrator", body, "course"))


REFERENCE = [
    ("Modes", ["map", "region", "iterate", "generate", "sample", "relation"]),
    ("Domains", ["plane", "interval", "integers", "cycle"]),
    ("Parameters", ["param", "points"]),
    ("Operators", ["atlas", "contact_sheet", "compare", "overlay", "section", "project", "animate"]),
    ("Invariants", ["period", "lyapunov", "attractor", "escape_time", "components", "area", "largest", "spectrum"]),
    ("Display", ["theme", "controls", "static"]),
]
METHODS = [  # (object, methods) documented after the functions
    ("Every object", mi.MathObject, ["at", "describe"]),
    ("mi.iterate", mi.Iterate, ["orbits", "cycles"]),
    ("mi.region", mi.Region, ["elements"]),
    ("mi.sample", mi.Sample, ["points", "state", "realisation"]),
    ("mi.relation", mi.Relation, ["elements", "edges", "adjacency"]),
    ("mi.section of a flow", mi.PoincareSection, ["section_points"]),
    ("mi.project", mi.Projection, ["tracks"]),
    ("mi.animate", mi.Animation, ["save", "video"]),
    ("mi.Description", mi.Description, ["json"]),
]


def rst_to_md(doc: str) -> str:
    doc = re.sub(r":func:`(\w+)`", r"`mi.\1`", doc)
    doc = doc.replace("``", "`")
    # < and > outside code spans are text (e.g. "the group <a, b>"), not HTML
    return "`".join(part if i % 2 else part.replace("<", "&lt;").replace(">", "&gt;")
                   for i, part in enumerate(doc.split("`")))


def signature(name: str, fn) -> str:
    try:
        sig = str(inspect.signature(fn))
    except (TypeError, ValueError):
        sig = "(...)"
    sig = re.sub(r"'([\w\[\]|. ]+)'", r"\1", sig)  # string annotations
    sig = re.sub(r" -> .*$", "", sig)
    return f"mi.{name}{sig}"


def build_reference() -> None:
    toc, out = [], []
    for section, names in REFERENCE:
        toc.append(f'<li><a href="#{section.lower()}">{section}</a></li>')
        out.append(f'<h2 id="{section.lower()}">{section}</h2>')
        for n in names:
            obj = getattr(mi, n)
            fn = obj.fn if isinstance(obj, mi.Invariant) else obj
            doc = inspect.getdoc(obj) or inspect.getdoc(fn) or ""
            sig = f"mi.{n}(obj, **options)" if isinstance(obj, mi.Invariant) else signature(n, fn)
            out.append(f'<h3 id="{n}"><code>{html.escape(sig)}</code></h3>{md(rst_to_md(doc))}')
    toc.append('<li><a href="#methods">Methods</a></li>')
    out.append('<h2 id="methods">Methods</h2>')
    out.append(md("Every object also displays itself, and has `obj.data()` (the arrays behind the picture) and "
                  "`obj.render(extent, size)` (the intermediate form: rasters, lines, points; `.to_png()` gives "
                  "a PNG)."))
    for label, cls, methods in METHODS:
        out.append(f"<h3>{html.escape(label)}</h3>")
        for m in methods:
            f = getattr(cls, m)
            doc = inspect.getdoc(f) or ""
            try:
                sig = re.sub(r"\(self,? ?", "(", str(inspect.signature(f)))
            except (TypeError, ValueError):
                sig = "(...)"
            sig = re.sub(r" -> .*$", "", re.sub(r"'([\w\[\]|. ]+)'", r"\1", sig))
            out.append(f'<h4><code>.{m}{html.escape(sig)}</code></h4>{md(rst_to_md(doc))}')
    body = ("<h1>Reference</h1><p>Generated from the docstrings of MathIllustrator "
            f"{mi.__version__}.</p><ul class='toc'>{''.join(toc)}</ul>" + "\n".join(out))
    (SITE / "reference.html").write_text(page("Reference · MathIllustrator", body, "reference"))


def battery_lines(path: Path) -> list[str]:
    src = path.read_text().splitlines()
    out = []
    for node in ast.parse(path.read_text()).body:
        if isinstance(node, ast.FunctionDef) and any(isinstance(d, ast.Attribute) and d.attr == "cell"
                                                     for d in node.decorator_list):
            body = src[node.lineno: node.end_lineno]
            if any(line.strip() == "# battery" for line in body):
                out += [ln[4:] for ln in body if ln.strip() and not ln.strip().startswith(("#", "return"))]
    return out


def notebook_text(path: Path) -> tuple[str, str]:
    """Title and first paragraph of the first markdown cell."""
    m = re.search(r'mo\.md\(r"""(.*?)"""\)', path.read_text(), re.S)
    text = inspect.cleandoc(m.group(1)) if m else path.stem
    lines = text.splitlines()
    title = lines[0].lstrip("# ").strip()
    title = re.sub(r"^\d+\s*·\s*", f"{int(path.stem[:2])} · ", title)
    para = " ".join(ln.strip() for ln in "\n".join(lines[1:]).strip().split("\n\n")[0].splitlines())
    return title, para


def build_gallery() -> None:
    kinds = (mi.MathObject, mi.Atlas, mi.Animation, mi.ContactSheet, mi.Compare, mi.Overlay, mi.Projection,
             mi.PoincareSection)
    img = SITE / "img"
    img.mkdir(exist_ok=True)
    items = []
    for path in sorted((ROOT / "battery").glob("[0-9][0-9]_*.py")):
        print("gallery", path.stem, flush=True)
        spec = importlib.util.spec_from_file_location(f"battery_{path.stem}", path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        outputs, _ = mod.app.run()
        shown = [o for o in outputs if isinstance(o, kinds)]
        views = [p for o in shown for p in parts(o)][:3]
        png(views, img / f"{path.stem}.png")
        title, para = notebook_text(path)
        code = "\n".join(battery_lines(path))
        items.append(f"""<section class="problem" id="p{path.stem[:2]}"><h2>{md(title)[3:-4]}</h2>{md(para)}
<img src="img/{path.stem}.png" alt="{html.escape(title)}"><pre><code>{html.escape(code)}</code></pre></section>""")
    body = ("<h1>Gallery</h1>" + md(
        "The test battery: 30 problems fixed before the API, each solved in at most five lines of the library "
        "(the lines shown; mathematical helper functions excluded). The pictures are drawn by the library "
        "itself, from the notebooks in `battery/`.") + "\n".join(items))
    (SITE / "gallery.html").write_text(page("Gallery · MathIllustrator", body, "gallery"))


def build_static() -> None:
    SITE.mkdir(exist_ok=True)
    shutil.copy(DOCS / "style.css", SITE / "style.css")
    build_index()
    build_course()
    build_reference()
    build_gallery()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--static", action="store_true", help="only the static pages")
    ap.add_argument("--serve", action="store_true", help="serve site/ on port 8000 afterwards")
    args = ap.parse_args()
    check_pages()
    if not args.static:
        build_wheel()
        export_pages()
    build_static()
    print("built", SITE)
    if args.serve:
        subprocess.run([sys.executable, "-m", "http.server", "8000", "--directory", str(SITE)])


if __name__ == "__main__":
    main()
