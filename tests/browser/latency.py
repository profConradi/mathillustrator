"""Handle drag -> re-rendered picture latency, measured in the browser."""
import statistics, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from shoot import serve, open_page, ROOT
from interact import plot_point
from playwright.sync_api import sync_playwright

for nb in ["01_domain_colouring.py", "10_newton_basins.py", "07_voronoi.py", "08_lemniscates.py"]:
    srv, url = serve(ROOT / "battery" / nb)
    try:
        with sync_playwright() as pw:
            b, page = open_page(pw, url, [])
            page.wait_for_timeout(4000)
            s = page.evaluate("window.__miViewers[0]")
            r0, v = s["handles"][0]["pts"][0], s["view"]
            hx, hy = plot_point(page, 0, (r0[0] - v[0]) / (v[1] - v[0]), (v[3] - r0[1]) / (v[3] - v[2]))
            page.mouse.move(hx, hy); page.mouse.down()
            lat = []
            for k in range(25):
                page.mouse.move(hx + 3 * k, hy + 2 * k)
                page.wait_for_function("() => { const s = window.__miViewers[0]; return s.drawnAt > s.wroteAt; }", timeout=3000)
                lat.append(page.evaluate("window.__miViewers[0].drawnAt - window.__miViewers[0].wroteAt"))
            page.mouse.up()
            lat = lat[3:]
            print(f"{nb}: handle write -> redrawn  median {statistics.median(lat):.0f} ms  max {max(lat):.0f} ms  (n={len(lat)})")
            b.close()
    finally:
        srv.terminate()
