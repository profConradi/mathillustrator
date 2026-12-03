"""Browser interaction checks for the phase-1 battery (headless Chrome, marimo run).

usage: uv run python tests/browser/interact.py
Exit code 0 if every check passes.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from playwright.sync_api import sync_playwright  # noqa: E402
from shoot import OUT, ROOT, open_page, serve  # noqa: E402

STATE = """(window.__miViewers||[]).map(s => ({updates: s.updates, w: (s.layers.find(l => l.bmp)||{}).bmp?.width ?? null,
  view: s.view, marker: s.marker, handles: s.handles.map(h => h.pts), anim: s.anim, frames: s.frames.filter(Boolean).length,
  error: s.error}))"""
results = []


def wait_until(page, js, timeout=30000):
    """Poll a JavaScript predicate (robust on a loaded machine, unlike fixed sleeps)."""
    try:
        page.wait_for_function(js, timeout=timeout, polling=250)
        return True
    except Exception:
        return False


def check(name, ok, detail=""):
    results.append(ok)
    print(("PASS " if ok else "FAIL ") + name + (f"  [{detail}]" if detail else ""))


def plot_point(page, idx, fx, fy):
    """Page coordinates of a fraction (fx, fy) of the idx-th viewer's plot area."""
    box = page.locator(".mi-viewer canvas").nth(idx).bounding_box()
    l, r, t, b = 52, 12, 10, 34
    return box["x"] + l + fx * (box["width"] - l - r), box["y"] + t + fy * (box["height"] - t - b)


def run(nb, fn):
    srv, url = serve(nb if isinstance(nb, Path) else ROOT / "battery" / nb)
    errors = []
    try:
        with sync_playwright() as pw:
            b, page = open_page(pw, url, errors)
            page.wait_for_timeout(5000)
            fn(page)
            try:
                page.screenshot(path=str(OUT / f"{Path(nb).stem}.after.png"), full_page=True, timeout=10000)
            except Exception as e:  # a screenshot is a convenience, not a check
                print(f"(no screenshot: {type(e).__name__})")
            b.close()
    finally:
        srv.terminate()
    errs = [e for e in errors if "preload" not in e]
    check(f"{Path(nb).name}: no console errors", not errs, "; ".join(errs[:2]))


def p01(page):
    s0 = page.evaluate(STATE)[0]
    x, y = plot_point(page, 0, 0.5, 0.5)
    page.mouse.move(x, y)
    page.mouse.wheel(0, -300)
    page.wait_for_timeout(1500)
    s1 = page.evaluate(STATE)[0]
    span0, span1 = s0["view"][1] - s0["view"][0], s1["view"][1] - s1["view"][0]
    check("01 zoom narrows the view and re-renders", span1 < 0.7 * span0 and s1["updates"] > s0["updates"], f"{span0:.2f}->{span1:.2f}")
    # drag the c handle on the picture
    page.mouse.dblclick(x, y)
    page.wait_for_timeout(1200)
    sa = page.evaluate(STATE)[0]
    c, v = sa["handles"][0][0], sa["view"]
    hx, hy = plot_point(page, 0, (c[0] - v[0]) / (v[1] - v[0]), (v[3] - c[1]) / (v[3] - v[2]))
    page.mouse.move(hx, hy); page.mouse.down()
    for k in range(10):
        page.mouse.move(hx + 8 * k, hy - 6 * k); page.wait_for_timeout(60)
    page.mouse.up()
    page.wait_for_timeout(1500)
    s2 = page.evaluate(STATE)[0]
    c2 = s2["handles"][0][0]
    check("01 dragging c on the picture moves c and re-renders", abs(c2[0] - c[0]) > 0.2 and s2["updates"] > sa["updates"], f"{c} -> {c2}")
    pad = page.locator(".mi-readout").first.inner_text()
    check("01 the pad follows the drag", f"{c2[0]:.3f}"[:5] in pad, pad)


def p10(page):
    s0 = page.evaluate(STATE)[0]
    r0 = s0["handles"][0][0]
    v = s0["view"]
    hx, hy = plot_point(page, 0, (r0[0] - v[0]) / (v[1] - v[0]), (v[3] - r0[1]) / (v[3] - v[2]))
    page.mouse.move(hx, hy); page.mouse.down()
    for k in range(12):
        page.mouse.move(hx - 6 * k, hy + 4 * k); page.wait_for_timeout(50)
    page.mouse.up()
    page.wait_for_timeout(2000)
    s1 = page.evaluate(STATE)[0]
    check("10 dragging a root moves it and re-renders the basins", s1["handles"][0][0] != r0 and s1["updates"] > s0["updates"] + 2,
          f"{r0} -> {s1['handles'][0][0]}, updates {s0['updates']}->{s1['updates']}")
    check("10 viewer persisted across re-runs (no remount)", len(page.evaluate(STATE)) == 1)


def atlas_click(tag, idx_frac):
    def f(page):
        for _ in range(20):  # wait until the atlas is drawn
            if any(v["marker"] is not None for v in page.evaluate(STATE)):
                break
            page.wait_for_timeout(500)
        s0 = page.evaluate(STATE)
        a = next(i for i, v in enumerate(s0) if v["marker"] is not None)  # the atlas map (registration order varies)
        x, y = plot_point(page, 0, *idx_frac)  # first in the page
        page.mouse.click(x, y)
        page.wait_for_timeout(3000)
        s1 = page.evaluate(STATE)
        m0, m1 = s0[a]["marker"], s1[a]["marker"]
        check(f"{tag} click moves the atlas marker", m1 is not None and m1[0] != m0[0], f"{m0} -> {m1}")
        check(f"{tag} the object panel re-rendered", s1[1 - a]["updates"] > s0[1 - a]["updates"])
        val = page.locator(".mi-param .mi-num").first.input_value()
        check(f"{tag} the mi.param control took the clicked value", abs(float(val) - m1[0]) < 0.02, f"param={val} marker={m1[0]:.3f}")
    return f


def p12(page):
    raster = lambda st: next(v for v in st if v["w"] is not None)  # noqa: E731  the atlas map
    s0 = page.evaluate(STATE)
    check("12 atlas refined to full resolution", raster(s0)["w"] == 440, f"w={raster(s0)['w']}")
    box = page.locator(".mi-param .mi-text").first
    box.fill("AABAB")
    box.press("Enter")
    page.wait_for_timeout(5000)
    s1 = page.evaluate(STATE)
    a0, a1 = raster(s0), raster(s1)
    check("12 editing the sequence recomputes the atlas", a1["updates"] > a0["updates"] and a1["w"] == 440,
          f"updates {a0['updates']}->{a1['updates']} w={a1['w']}")
    check("12 viewers persisted across the re-run", len(s1) == 4, f"{len(s1)} viewers")


def p29(page):
    page.wait_for_timeout(4000)
    s = page.evaluate(STATE)[0]
    check("29 animation frames stream in", s["anim"] is not None and s["frames"] >= 30, f"frames={s['frames']}")


if __name__ == "__main__":
    run("01_domain_colouring.py", p01)
    run("10_newton_basins.py", p10)
    run("03_van_der_pol.py", atlas_click("03", (0.6, 0.5)))
    run("11_bifurcation.py", atlas_click("11", (0.3, 0.5)))
    run("12_markus_lyapunov.py", p12)
    run("29_julia_path.py", p29)
    # a parameter defined in the cell that displays it (marimo does not re-run that cell)
    here = Path(__file__).parent / "notebooks"
    run(here / "same_cell_newton.py", p10)
    run(here / "same_cell_atlas.py", atlas_click("same-cell atlas", (0.3, 0.5)))
    print(f"{sum(results)}/{len(results)} checks passed")
    sys.exit(0 if all(results) else 1)
