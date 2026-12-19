# Documentation

The documentation is a static site in `site/`. Its interactive pages are marimo notebooks that run in the browser, in WebAssembly.

| Path | What it is |
|---|---|
| `docs/pages/*.py` | the interactive pages: marimo notebooks, prose and live examples |
| `course/*.py` | the lessons of the course: marimo notebooks with exercises |
| `docs/build.py` | builds `site/` |
| `docs/style.css` | style of the static pages |
| `site/` | the output: open `site/index.html` through any static web server |

## Build and preview

```
uv run python docs/build.py            # wheel, WebAssembly exports, static pages
uv run python docs/build.py --static   # only index, course, reference and gallery
uv run python docs/build.py --serve    # build, then http://localhost:8000
```

The build does four things:

1. **Builds the wheel** of the package into `site/public/`. Every page installs it in the browser with `micropip`.
2. **Exports each page twice with `marimo export html-wasm`:**
   - `name.html` is read-only, with the code shown;
   - `name.edit.html` is editable. Press ▶ to run it.

   The lessons in `course/` are exported once, editable, as `course-<lesson>.html`.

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

## Writing an exercise

A lesson is a sequence of explanation, small example, exercise. An exercise is three cells:

1. `name = ...`, then `name`: the cell that the reader completes;
2. `check(name, (message, test), ..., done=...)`: the first test that fails shows its message. Test the mathematics (values of the function, data of the object), not the text of the code, so that other solutions pass;
3. `help_(hint, solution)`: the solution is code that defines `name`, with at most five lines of the library.

`tests/test_course.py` runs every lesson as delivered, with the published solutions, and with wrong answers. For a new exercise add a few answers that are *nearly* right to `NEARLY`, with the message they should get. A new lesson also goes in `COURSE` in `docs/build.py`.

Do not repeat the definitions of the documentation, the gallery and the examples.

## Tests

```
uv run pytest tests/test_docs.py            # every page runs headless; objects render and describe themselves
uv run python tests/browser/site.py         # the built site in headless Chrome: every picture drawn, no errors
```
