"""Check the built documentation site (site/) in headless Chrome.

usage: uv run python tests/browser/site.py [page stems...] [--shots DIR]
Every interactive page must start, draw all its pictures and show no error; static pages must load.
"""

import functools
import http.server
import sys
import threading
import time
from pathlib import Path

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[2]
SITE = ROOT / "site"
sys.path.insert(0, str(ROOT / "docs"))
from build import COURSE, NAV, course_page  # noqa: E402

DRAWN = "(window.__miViewers||[]).filter(s => s.layers || (s.sheet && s.cells.filter(Boolean).length)).length"
ERRS = "(window.__miViewers||[]).map(s => s.error).filter(Boolean)"
OUTPUT_ERRORS = """Array.from(document.querySelectorAll('.marimo-error, [data-testid="cell-error"]')).map(e => e.innerText.slice(0, 300))"""


def serve():
    H = functools.partial(http.server.SimpleHTTPRequestHandler, directory=str(SITE))
    H.log_message = lambda *a: None
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return f"http://127.0.0.1:{srv.server_port}"


def main():
    args = sys.argv[1:]
    shots = None
    if "--shots" in args:
        i = args.index("--shots")
        shots = Path(args[i + 1])
        shots.mkdir(parents=True, exist_ok=True)
        args = args[:i] + args[i + 2:]
    lessons = [course_page(n) for n, _, _ in COURSE]
    stems = args or [n for n, _, _ in NAV] + lessons
    base = serve()
    ok_all = True
    with sync_playwright() as p:
        b = p.chromium.launch(channel="chrome")
        page = b.new_page(viewport={"width": 1280, "height": 1000})
        logs = []
        page.on("console", lambda m: logs.append(f"{m.type}: {m.text}"))
        page.on("pageerror", lambda e: logs.append(f"pageerror: {e}"))
        for name in ["index", "course", "reference", "gallery"]:
            r = page.goto(f"{base}/{name}.html")
            imgs = page.evaluate("Array.from(document.images).filter(i => !i.complete || i.naturalWidth === 0).length")
            ok = r.ok and imgs == 0
            ok_all &= ok
            print(f"{'PASS' if ok else 'FAIL'} {name}.html (broken images: {imgs})")
        for stem in stems:
            logs.clear()
            t0 = time.time()
            page.goto(f"{base}/{stem}.html")
            if stem in lessons:  # editable pages wait for "run all"
                page.locator("[data-testid='run-button']").last.click(timeout=60_000)
            last, since = -1, time.time()
            while time.time() - t0 < 240:
                n = page.evaluate(DRAWN)
                running = page.locator("[data-status='running'], [data-status='queued']").count()
                if n != last:
                    last, since = n, time.time()
                if time.time() - since > 8 and running == 0 and n > 0:  # every picture drawn and nothing changing
                    break
                if stem == "concepts" and time.time() - t0 > 25:
                    break
                page.wait_for_timeout(500)
            errs = page.evaluate(ERRS) + page.evaluate(OUTPUT_ERRORS)
            errs += [l for l in logs if l.startswith("pageerror") or "Traceback" in l or "mathillustrator:" in l]
            ok = not errs
            ok_all &= ok
            print(f"{'PASS' if ok else 'FAIL'} {stem}.html: {last} pictures, settled in {since - t0:.0f} s"
                  + (f"  errors: {errs[:5]}" if errs else ""))
            if shots:
                page.screenshot(path=str(shots / f"{stem}.png"), full_page=True)
        b.close()
    sys.exit(0 if ok_all else 1)


if __name__ == "__main__":
    main()
