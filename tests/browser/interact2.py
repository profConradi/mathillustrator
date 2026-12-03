"""Browser interaction checks for the phase-2 battery (headless Chrome, marimo run).

usage: uv run python tests/browser/interact2.py [problem numbers...]
Exit code 0 if every check passes.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from interact import STATE, check, plot_point, results, run, wait_until  # noqa: E402

SHEET = """(window.__miViewers||[]).map(s => ({sheet: s.sheet ? s.sheet.n : null,
  cells: (s.cells||[]).filter(Boolean).length, selected: s.selected, updates: s.updates}))"""


def sheet_box(page):
    """(index in __miViewers, bounding box of its canvas) of the contact sheet."""
    return page.evaluate("""(() => { const vs = window.__miViewers || []; const i = vs.findIndex(s => s.sheet);
      if (i < 0) return [null, null]; const b = vs[i].el.querySelector('canvas').getBoundingClientRect();
      return [i, {x: b.x, y: b.y, width: b.width, height: b.height}]; })()""")


def viewer_point(page, i, fx, fy):
    """Page coordinates of a fraction of the plot area of __miViewers[i] (independent of DOM order)."""
    b = page.evaluate(f"(() => {{ const r = window.__miViewers[{i}].el.querySelector('canvas').getBoundingClientRect();"
                      f" return [r.x, r.y, r.width, r.height]; }})()")
    l, r, t, bt = 52, 12, 10, 34
    return b[0] + l + fx * (b[2] - l - r), b[1] + t + fy * (b[3] - t - bt)


def world_to_page(page, idx, v, x, y):
    return plot_point(page, idx, (x - v[0]) / (v[1] - v[0]), (v[3] - y) / (v[3] - v[2]))


def p05(page):
    wait_until(page, "() => (window.__miViewers||[]).length >= 2 && window.__miViewers.some(s => s.marker)")
    s0 = page.evaluate(STATE)
    i = next(k for k, v in enumerate(s0) if v["marker"])  # the atlas map, whatever the DOM order
    j = 1 - i
    x, y = viewer_point(page, i, 0.8, 0.2)  # a > 0: one component
    page.mouse.click(x, y)
    page.wait_for_timeout(3000)
    s1 = page.evaluate(STATE)
    check("05 click on the atlas moves the marker", s1[i]["marker"] != s0[i]["marker"], f"{s0[i]['marker']} -> {s1[i]['marker']}")
    check("05 the curve panel re-rendered", s1[j]["updates"] > s0[j]["updates"])
    vals = [float(v) for v in page.locator(".mi-param .mi-num").evaluate_all("els => els.map(e => e.value)")]
    m = s1[i]["marker"]
    check("05 both parameters took the clicked values", abs(vals[0] - m[0]) < 0.03 and abs(vals[1] - m[1]) < 0.03, f"{vals} vs {m}")


def p06(page):
    s0 = page.evaluate(STATE)
    slider = page.locator(".mi-param input[type=range]").first
    slider.fill("0.6")
    page.wait_for_timeout(2500)
    s1 = page.evaluate(STATE)
    check("06 moving c re-renders the section", s1[0]["updates"] > s0[0]["updates"], f"{s0[0]['updates']}->{s1[0]['updates']}")


def p07(page):
    s0 = page.evaluate(STATE)[0]
    n0 = len(s0["handles"][0])
    x, y = plot_point(page, 0, 0.9, 0.9)
    page.mouse.click(x, y)
    page.wait_for_timeout(2000)
    s1 = page.evaluate(STATE)[0]
    check("07 a click adds a site and re-renders", len(s1["handles"][0]) == n0 + 1 and s1["updates"] > s0["updates"],
          f"{n0} -> {len(s1['handles'][0])} sites")
    p = s1["handles"][0][0]
    hx, hy = world_to_page(page, 0, s1["view"], *p)
    page.mouse.click(hx, hy, button="right")
    page.wait_for_timeout(2000)
    s2 = page.evaluate(STATE)[0]
    check("07 a right-click removes a site", len(s2["handles"][0]) == n0, f"{len(s2['handles'][0])} sites")
    p = s2["handles"][0][0]
    hx, hy = world_to_page(page, 0, s2["view"], *p)
    page.mouse.move(hx, hy); page.mouse.down()
    for k in range(8):
        page.mouse.move(hx + 6 * k, hy + 4 * k); page.wait_for_timeout(50)
    page.mouse.up()
    page.wait_for_timeout(1500)
    s3 = page.evaluate(STATE)[0]
    check("07 dragging a site moves it", s3["handles"][0][0] != p and s3["updates"] > s2["updates"])
    check("07 viewer persisted", len(page.evaluate(STATE)) == 1)


def p08(page):
    page.wait_for_timeout(6000)
    s = page.evaluate(STATE)
    anim = [v for v in s if v["anim"]]
    check("08 the animation of r streams frames", anim and anim[0]["frames"] >= 30, f"frames={anim[0]['frames'] if anim else None}")
    zeros = s[0]["handles"][0]
    check("08 the zeros are handles on the picture", len(zeros) == 3)


def p09(page):
    s0 = page.evaluate(STATE)[0]
    n0 = len(s0["handles"][0])
    for fx, fy in ((0.25, 0.25), (0.7, 0.6)):
        x, y = plot_point(page, 0, fx, fy)
        page.mouse.click(x, y)
        page.wait_for_timeout(1500)
    s1 = page.evaluate(STATE)[0]
    check("09 clicks add seeds (accumulating state)", len(s1["handles"][0]) == n0 + 2 and s1["updates"] >= s0["updates"] + 2,
          f"{n0} -> {len(s1['handles'][0])} seeds")
    readout = page.locator(".mi-readout").first.inner_text()
    check("09 the seed control follows", readout.count("i") >= n0 + 2 or "points" in readout, readout[:60])


def p12(page):
    wait_until(page, "() => (window.__miViewers||[]).some(s => s.sheet && s.cells.filter(Boolean).length === s.sheet.n)", 60000)
    sh = page.evaluate(SHEET)
    sheet, box = sheet_box(page)
    check("12 the contact sheet of atlases fills in", sheet is not None and sh[sheet]["cells"] == 6, f"{sh}")
    s0 = page.evaluate(STATE)
    page.mouse.click(box["x"] + box["width"] * 0.5, box["y"] + 30)  # second thumbnail: "AAB"
    page.wait_for_timeout(6000)
    seq = page.locator(".mi-param .mi-text").first.input_value()
    check("12 clicking a thumbnail sets the sequence", seq == "AAB", seq)
    s1 = page.evaluate(STATE)
    check("12 the main atlas recomputed for it", s1[0]["updates"] > s0[0]["updates"])


def p14(page):
    s0 = page.evaluate(STATE)
    n0 = len(s0[0]["handles"][0])
    x, y = plot_point(page, 0, 0.6, 0.45)
    page.mouse.click(x, y)
    page.wait_for_timeout(2500)
    s1 = page.evaluate(STATE)
    check("14 a click in Birkhoff coordinates adds an orbit", len(s1[0]["handles"][0]) == n0 + 1, f"{n0} -> {len(s1[0]['handles'][0])}")
    check("14 both linked views follow", s1[0]["updates"] > s0[0]["updates"] and s1[1]["updates"] > s0[1]["updates"],
          f"{[v['updates'] for v in s0]} -> {[v['updates'] for v in s1]}")


def p16(page):
    page.wait_for_timeout(4000)
    i, box = sheet_box(page)
    sh = page.evaluate(SHEET)[i]
    check("16 the contact sheet fills in", sh["sheet"] == 9 and sh["cells"] == 9, f"{sh}")
    s0 = page.evaluate(STATE)
    cell = page.locator(".mi-cell").nth(7)  # second matrix, entry [0, 1]
    v0 = cell.inner_text()
    b = cell.bounding_box()
    page.mouse.move(b["x"] + 5, b["y"] + 5); page.mouse.down()
    for k in range(10):
        page.mouse.move(b["x"] + 5 + 4 * k, b["y"] + 5); page.wait_for_timeout(40)
    page.mouse.up()
    page.wait_for_timeout(3000)
    v1 = page.locator(".mi-cell").nth(7).inner_text()
    s1 = page.evaluate(STATE)
    check("16 dragging a matrix cell changes it", v1 != v0, f"{v0} -> {v1}")
    check("16 the attractor and the sheet follow", s1[1]["updates"] > s0[1]["updates"])
    i, box = sheet_box(page)
    page.mouse.click(box["x"] + 20, box["y"] + 20)  # first thumbnail: entry = -0.12
    page.wait_for_timeout(3000)
    v2 = page.locator(".mi-cell").nth(7).inner_text()
    check("16 clicking a thumbnail writes the matrix", v2.strip().startswith("-0.12"), v2)


def p17(page):
    wait_until(page, "() => (window.__miViewers||[]).some(s => s.marker)", 60000)
    s0 = page.evaluate(STATE)
    i = next(k for k, v in enumerate(s0) if v["marker"])  # the atlas map
    j = 1 - i
    x, y = viewer_point(page, i, 0.5, 0.5)  # mu = 0: deep inside the non-discrete region
    page.mouse.click(x, y)
    page.wait_for_timeout(3000)
    s1 = page.evaluate(STATE)
    check("17 clicking the atlas moves mu", s1[i]["marker"] != s0[i]["marker"], f"{s0[i]['marker']} -> {s1[i]['marker']}")
    check("17 the limit set panel re-rendered", s1[j]["updates"] > s0[j]["updates"])
    check("17 no error drawn", not any(v["error"] for v in s1), str([v["error"] for v in s1]))


def p18(page):
    wait_until(page, "() => (window.__miViewers||[]).some(s => s.sheet && s.cells.filter(Boolean).length === s.sheet.n)", 60000)
    i, box = sheet_box(page)
    sh = page.evaluate(SHEET)[i]
    check("18 all 256 rules computed", sh["sheet"] == 256 and sh["cells"] == 256, f"{sh}")
    check("18 rule 30 is selected", sh["selected"] == 30, f"{sh['selected']}")
    page.mouse.click(box["x"] + 5 * 62 + 20, box["y"] + 10 * 48 + 10)  # row 10, column 5: rule 95
    page.wait_for_timeout(3000)
    val = page.locator(".mi-param .mi-num").first.input_value()
    i, _ = sheet_box(page)
    sh = page.evaluate(SHEET)[i]
    check("18 clicking a thumbnail sets the rule (control and highlight)", val == "95" and sh["selected"] == 95,
          f"rule={val} selected={sh['selected']}")


def p19(page):
    s0 = page.evaluate(STATE)
    box = page.locator(".mi-param .mi-text").first
    box.fill("F -> F+F-F-F+F")
    box.press("Enter")
    page.wait_for_timeout(2500)
    s1 = page.evaluate(STATE)
    check("19 editing the rules redraws", s1[0]["updates"] > s0[0]["updates"] and not s1[0]["error"])
    check("19 the view moved to the new curve", s1[0]["view"] != s0[0]["view"], f"{s0[0]['view']} -> {s1[0]['view']}")


def p20(page):
    s0 = page.evaluate(STATE)
    slider = page.locator(".mi-param input[type=range]").first  # p
    slider.fill("5")
    slider.dispatch_event("input")
    page.wait_for_timeout(3000)
    s1 = page.evaluate(STATE)
    check("20 changing p redraws the tiling", s1[0]["updates"] > s0[0]["updates"] and not s1[0]["error"])


def playground(page):
    page.wait_for_timeout(6000)
    st = page.evaluate(STATE)
    pair = [i for i, v in enumerate(st) if v["view"] == [-6, 6, -6, 6]]
    check("playground: the two linked views are found", len(pair) == 2, f"{pair}")
    i, j = pair
    page.evaluate(f"window.__miViewers[{i}].el.scrollIntoView()")
    page.wait_for_timeout(1500)
    b = page.evaluate(f"(() => {{ const r = window.__miViewers[{i}].el.querySelector('canvas').getBoundingClientRect(); return [r.x, r.y, r.width, r.height]; }})()")
    page.mouse.move(b[0] + 52 + 0.7 * (b[2] - 64), b[1] + 10 + 0.4 * (b[3] - 44))
    page.mouse.wheel(0, -400)
    page.wait_for_timeout(2500)
    st = page.evaluate(STATE)
    vi, vj = st[i]["view"], st[j]["view"]
    check("playground: zooming one compared view zooms the other", vi[1] - vi[0] < 10 and vi == vj, f"{vi} / {vj}")
    check("playground: the follower re-rendered", st[j]["updates"] > 1, f"updates={st[j]['updates']}")


CHECKS = {"pg": ("../examples/playground.py", playground),"05": ("05_elliptic_components.py", p05), "06": ("06_stable_cubics.py", p06), "07": ("07_voronoi.py", p07),
          "08": ("08_lemniscates.py", p08), "09": ("09_standard_map.py", p09), "12": ("12_markus_lyapunov.py", p12),
          "14": ("14_stadium_billiard.py", p14), "16": ("16_ifs.py", p16), "17": ("17_riley_slice.py", p17),
          "18": ("18_elementary_ca.py", p18), "19": ("19_lsystem.py", p19), "20": ("20_hyperbolic_tiling.py", p20)}

if __name__ == "__main__":
    for k in sys.argv[1:] or CHECKS:
        run(*CHECKS[k])
    print(f"{sum(results)}/{len(results)} checks passed")
    sys.exit(0 if all(results) else 1)
