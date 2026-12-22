"""Open battery notebooks in headless Chrome, report console errors, take screenshots.

usage: uv run python tests/browser/shoot.py [notebook ...]
"""

import socket
import subprocess
import sys
import time
from pathlib import Path

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).parent / "out"
OUT.mkdir(exist_ok=True)


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def serve(nb: Path):
    port = free_port()
    log = open(OUT / f"{nb.stem}.server.log", "w")
    p = subprocess.Popen(["marimo", "run", str(nb), "--headless", "--no-token", "--port", str(port)],
                         cwd=ROOT, stdout=log, stderr=log, env={**__import__("os").environ, "PYTHONPATH": str(ROOT / "src"),
                              "MATHILLUSTRATOR_DISK_CACHE": "0"})
    t0 = time.time()
    while time.time() - t0 < 30:
        try:
            socket.create_connection(("127.0.0.1", port), 0.2).close()
            return p, f"http://127.0.0.1:{port}/"
        except OSError:
            time.sleep(0.2)
    raise TimeoutError(nb)


# Viewers register when they finish loading, in any order: the checks read them in the order of the page.
IN_PAGE_ORDER = """(() => {
  const all = [], at = (s) => (s.el ? s.el.getBoundingClientRect() : { top: Infinity, left: 0 });
  Object.defineProperty(window, "__miViewers", { get: () => all.sort((a, b) => {
    const p = at(a), q = at(b);
    return Math.abs(p.top - q.top) > 5 ? p.top - q.top : p.left - q.left;
  }) });
})()"""


def open_page(pw, url, errors):
    b = pw.chromium.launch(channel="chrome", headless=True)
    page = b.new_page(viewport={"width": 1500, "height": 1100}, device_scale_factor=1)
    page.on("console", lambda m: m.type in ("error", "warning") and errors.append(m.text[:300]))
    page.on("pageerror", lambda e: errors.append(f"pageerror: {e}"[:300]))
    page.add_init_script(IN_PAGE_ORDER)
    page.goto(url)
    return b, page


if __name__ == "__main__":
    nbs = [Path(a) for a in sys.argv[1:]] or sorted((ROOT / "battery").glob("[0-9][0-9]_*.py"))
    with sync_playwright() as pw:
        for nb in nbs:
            srv, url = serve(nb)
            errors = []
            try:
                b, page = open_page(pw, url, errors)
                page.wait_for_timeout(12000)
                page.screenshot(path=str(OUT / f"{nb.stem}.png"), full_page=True)
                n = page.locator("canvas").count()
                b.close()
            finally:
                srv.terminate()
            errs = [e for e in errors if "preload" not in e]
            print(f"{nb.stem}: canvases={n} errors={errs[:4]}")
