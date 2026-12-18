"""Browser interaction checks for the phase-3 battery (headless Chrome, marimo run).

usage: uv run python tests/browser/interact3.py [problem numbers...]
Exit code 0 if every check passes.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from interact import STATE, check, results, run, wait_until  # noqa: E402
from interact2 import SHEET, sheet_box, viewer_point  # noqa: E402

MORE = """(window.__miViewers||[]).map(s => ({cam: s.cam, title: s.spec && s.spec.title, space: !!(s.spec && s.spec.space),
  updates: s.updates, handles: s.handles.length, exported: s.exported || 0, frames: s.frames.filter(Boolean).length,
  anim: !!s.anim, marker: s.marker, error: s.error}))"""


def drag(page, x, y, dx, dy, n=10):
    page.mouse.move(x, y)
    page.mouse.down()
    for k in range(1, n + 1):
        page.mouse.move(x + dx * k / n, y + dy * k / n)
        page.wait_for_timeout(30)
    page.mouse.up()


def p04(page):
    wait_until(page, "() => (window.__miViewers||[]).some(s => s.spec && s.spec.space)")
    s0 = page.evaluate(MORE)[0]
    check("04 the torus is a 3D scene", s0["space"] and s0["cam"] is not None, str(s0["cam"]))
    x, y = viewer_point(page, 0, 0.5, 0.5)
    drag(page, x, y, 120, 40)
    page.wait_for_timeout(500)
    s1 = page.evaluate(MORE)[0]
    check("04 dragging rotates the camera", s1["cam"] != s0["cam"], f"{s0['cam']} -> {s1['cam']}")
    check("04 rotating needs no round trip to Python", s1["updates"] == s0["updates"], f"{s0['updates']}->{s1['updates']}")
    page.locator(".mi-param input[type=range]").first.fill("2.5")
    page.wait_for_timeout(2500)
    s2 = page.evaluate(MORE)[0]
    check("04 moving theta re-projects the torus", s2["updates"] > s1["updates"])
    check("04 the camera survives the re-run", s2["cam"] == s1["cam"], f"{s1['cam']} / {s2['cam']}")


def p13(page):
    wait_until(page, "() => (window.__miViewers||[]).some(s => s.sheet && s.cells.filter(Boolean).length === s.sheet.n)", 60000)
    i, box = sheet_box(page)
    sh = page.evaluate(SHEET)[i]
    check("13 the 16 cells of the contact sheet are computed", sh["cells"] == 16, f"{sh}")
    page.mouse.click(box["x"] + box["width"] * 0.6, box["y"] + box["height"] * 0.05)  # first row, third column: a=5, b=-3
    page.wait_for_timeout(3000)
    vals = page.locator(".mi-param .mi-num").evaluate_all("els => els.map(e => e.value)")
    check("13 clicking a thumbnail sets a and b", vals[:2] == ["5", "-3"], str(vals))
    titles = [s["title"] for s in page.evaluate(MORE)]
    check("13 the opened object lists its cycles", any(t and "cycles:" in t for t in titles), str(titles))


def p15(page):
    wait_until(page, "() => (window.__miViewers||[]).some(s => s.anim && s.frames.filter(Boolean).length >= 4)", 90000)
    st = page.evaluate(MORE)
    a = next(i for i, s in enumerate(st) if s["anim"])
    check("15 the animation over E streams frames", st[a]["frames"] >= 4, f"{st[a]['frames']} frames")
    btn = page.locator(".mi-save").first
    btn.click()
    ok = wait_until(page, f"() => window.__miViewers[{a}].exported > 0", 240000)
    st = page.evaluate(MORE)
    check("15 the video button exports an mp4", ok and st[a]["exported"] > 10000, f"{st[a]['exported']} bytes")


def p21(page):
    st = page.evaluate(MORE)
    check("21 no parameter handles on the eigenvalue planes", all(s["handles"] == 0 for s in st), str([s["handles"] for s in st]))
    s0 = page.evaluate(STATE)
    pad = page.locator(".mi-pad").first.bounding_box()
    page.mouse.click(pad["x"] + pad["width"] * 0.75, pad["y"] + pad["height"] * 0.25)  # add an entry
    wait_until(page, f"() => window.__miViewers[0].updates > {s0[0]['updates']} && window.__miViewers[1].updates > {s0[1]['updates']}", 60000)
    s1 = page.evaluate(STATE)
    check("21 adding an entry re-samples both views", s1[0]["updates"] > s0[0]["updates"] and s1[1]["updates"] > s0[1]["updates"])
    check("21 no error drawn", not any(v["error"] for v in s1), str([v["error"] for v in s1]))


def p23(page):
    wait_until(page, "() => (window.__miViewers||[]).some(s => s.anim && s.frames.filter(Boolean).length === s.anim.n)", 120000)
    st = page.evaluate(MORE)[0]
    check("23 every frame of the process arrives", st["frames"] == 40, f"{st['frames']}")
    page.locator(".mi-anim input[type=range]").first.fill("10")
    page.wait_for_timeout(300)
    t = page.evaluate("window.__miViewers[0].layers.title")
    check("23 a frame shows its own title", t is not None and "step 0" not in t and "points" in t, str(t))


def p24(page):
    wait_until(page, "() => (window.__miViewers||[]).length >= 2 && window.__miViewers.some(v => v.marker)")
    s0 = page.evaluate(MORE)
    a = next(i for i, v in enumerate(s0) if v["marker"] is not None)  # the atlas (registration order varies)
    x, y = viewer_point(page, a, 0.3, 0.5)  # p = 0.3: small clusters
    page.mouse.click(x, y)
    page.wait_for_timeout(3000)
    s1 = page.evaluate(MORE)
    check("24 clicking the atlas moves the marker", s1[a]["marker"] != s0[a]["marker"], f"{s0[a]['marker']} -> {s1[a]['marker']}")
    check("24 the lattice panel re-rendered", s1[1 - a]["updates"] > s0[1 - a]["updates"])
    val = float(page.locator(".mi-param .mi-num").first.input_value())
    check("24 p took the clicked value", abs(val - 0.3) < 0.02, str(val))


def p25(page):
    wait_until(page, "() => (window.__miViewers||[]).some(s => s.anim && s.frames.filter(Boolean).length > 20)", 60000)
    s0 = page.evaluate(MORE)
    page.locator(".mi-param input[type=range]").first.fill("3")
    page.wait_for_timeout(2500)
    s1 = page.evaluate(MORE)
    check("25 moving m redraws the chords", s1[0]["updates"] > s0[0]["updates"])


def p26(page):
    s0 = page.evaluate(MORE)[0]
    box = page.locator(".mi-param .mi-text").first
    box.fill("(0 1), (1 2), (2 3)")
    box.press("Enter")
    wait_until(page, f"() => window.__miViewers[0].updates > {s0['updates']}")
    s1 = page.evaluate(MORE)[0]
    check("26 new generators give a new Cayley graph", s1["title"] != s0["title"] and "72 edges" in (s1["title"] or ""),
          f"{s0['title']} -> {s1['title']}")
    box.fill("(0 1 2)")
    box.press("Enter")
    wait_until(page, f"() => window.__miViewers[0].updates > {s1['updates']}")
    s2 = page.evaluate(MORE)[0]
    check("26 a single 3-cycle generates a subgroup of order 3", (s2["title"] or "").startswith("3 elements"), str(s2["title"]))


def p27(page):
    wait_until(page, "() => (window.__miViewers||[]).length >= 2 && window.__miViewers.some(s => s.marker)")
    st = page.evaluate(MORE)
    a = next(i for i, s in enumerate(st) if s["marker"])
    g = 1 - a
    x, y = viewer_point(page, a, 0.75, 0.5)
    page.mouse.click(x, y)
    wait_until(page, f"() => window.__miViewers[{g}].updates > {st[g]['updates']}")
    s1 = page.evaluate(MORE)
    check("27 clicking the spectrum sets r and redraws the graph", s1[g]["title"] != st[g]["title"],
          f"{st[g]['title']} -> {s1[g]['title']}")


def p28(page):
    st = page.evaluate(MORE)
    check("28 two spirals, no error", len(st) == 2 and not any(s["error"] for s in st), str(st))


def p30(page):
    wait_until(page, "() => (window.__miViewers||[]).filter(s => s.marker).length === 2")
    st = page.evaluate(MORE)
    maps = [i for i, s in enumerate(st) if s["marker"]]
    sec = next(i for i in range(len(st)) if i not in maps)
    x, y = viewer_point(page, maps[0], 0.75, 0.5)
    page.mouse.click(x, y)
    wait_until(page, f"() => window.__miViewers[{sec}].updates > {st[sec]['updates']}")
    s1 = page.evaluate(MORE)
    check("30 clicking the components atlas moves the slice", s1[sec]["updates"] > st[sec]["updates"])
    val = float(page.locator(".mi-param .mi-num").first.input_value())
    check("30 c took the clicked value", 0.3 < val < 0.9, str(val))


CHECKS = {"04": ("04_clifford_torus.py", p04), "13": ("13_collatz.py", p13), "15": ("15_henon_heiles.py", p15),
          "21": ("21_bohemian.py", p21), "23": ("23_dla.py", p23), "24": ("24_percolation.py", p24),
          "25": ("25_times_tables.py", p25), "26": ("26_cayley_s4.py", p26), "27": ("27_random_geometric_graph.py", p27),
          "28": ("28_prime_spirals.py", p28), "30": ("30_composition.py", p30)}

if __name__ == "__main__":
    for k in sys.argv[1:] or CHECKS:
        run(*CHECKS[k])
    print(f"{sum(results)}/{len(results)} checks passed")
    sys.exit(0 if all(results) else 1)
