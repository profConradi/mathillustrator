# Documentation

The documentation is a static site in `site/`. Its interactive pages are marimo notebooks that run in the browser, in WebAssembly.

| Path | What it is |
|---|---|
| `docs/pages/*.py` | the interactive pages: marimo notebooks, prose and live examples |
| `docs/build.py` | builds `site/` |
| `docs/style.css` | style of the static pages |
| `site/` | the output: open `site/index.html` through any static web server |

## Build and preview

```
uv run python docs/build.py            # wheel, WebAssembly exports, static pages
uv run python docs/build.py --static   # only index, reference and gallery
uv run python docs/build.py --serve    # build, then http://localhost:8000
```

The build does four things:

1. **Builds the wheel** of the package into `site/public/`. Every page installs it in the browser with `micropip`.
2. **Exports each page twice with `marimo export html-wasm`:**
   - `name.html` is read-only, with the code shown;
   - `name.edit.html` is editable. Press ▶ to run it.

   All exports share `site/assets/`, which holds about 23 MB of marimo and Pyodide files.
3. **Generates `reference.html`** from the docstrings.
4. **Generates `gallery.html`** by running the 30 battery notebooks and drawing their pictures with the library.

The site needs HTTP: opening `index.html` as a `file://` URL does not work. Any static host will do, such as GitHub Pages or Netlify.

## Writing a page

**Start from an existing page and keep two things:**

- **The setup cell.** In WebAssembly it installs the wheel. Locally it imports the installed package.
- **The navigation line.** The current page is in bold. The `.edit.html` link points to the page's own name.

When you add a page, also add it to `NAV` in `docs/build.py`.

`docs/build.py` checks the pages before it exports them. A page fails the build if:

- it installs a wheel whose version is not the current one;
- one of its links points to a page that does not exist;
- its navigation line does not mark the page itself.

**Keep examples light.** In the browser there is one thread, and it is several times slower than a local kernel.

## Tests

```
uv run pytest tests/test_docs.py            # every page runs headless; objects render and describe themselves
uv run python tests/browser/site.py         # the built site in headless Chrome: every picture drawn, no errors
```
