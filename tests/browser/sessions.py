"""Two readers of the same `marimo run` server: each has its own picture and its own parameter.

usage: uv run python tests/browser/sessions.py
Exit code 0 if every check passes.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from interact import STATE, check, plot_point, results, wait_until  # noqa: E402
from playwright.sync_api import sync_playwright  # noqa: E402
from shoot import ROOT, open_page, serve  # noqa: E402

DRAWN = "() => (window.__miViewers||[]).some(s => s.view && s.layers.length && s.handles.length)"


def drag_handle(page, dx, dy):
    s = page.evaluate(STATE)[0]
    (hx, hy), v = s["handles"][0][0], s["view"]
    x, y = plot_point(page, 0, (hx - v[0]) / (v[1] - v[0]), (v[3] - hy) / (v[3] - v[2]))
    page.mouse.move(x, y)
    page.mouse.down()
    for k in range(1, 9):
        page.mouse.move(x + dx * k / 8, y + dy * k / 8)
        page.wait_for_timeout(40)
    page.mouse.up()
    page.wait_for_timeout(1500)
    return page.evaluate(STATE)[0]


srv, url = serve(ROOT / "battery" / "01_domain_colouring.py")
try:
    with sync_playwright() as pw:
        b1, first = open_page(pw, url, [])
        check("the first reader sees the picture", wait_until(first, DRAWN))
        b2, second = open_page(pw, url, [])
        seen = wait_until(second, DRAWN, 15000)
        check("the second reader sees the picture too", seen)
        if seen:
            a0, c0 = first.evaluate(STATE)[0], second.evaluate(STATE)[0]
            a1 = drag_handle(first, 60, 30)
            c1 = second.evaluate(STATE)[0]
            check("a drag redraws the picture of the first reader", a1["updates"] > a0["updates"])
            check("and leaves the second reader's alone", c1["updates"] == c0["updates"] and c1["handles"] == c0["handles"])
            c2 = drag_handle(second, -60, -30)
            check("the second reader can drag as well", c2["updates"] > c1["updates"])
        b1.close()
        b2.close()
finally:
    srv.terminate()
sys.exit(0 if results and all(results) else 1)
