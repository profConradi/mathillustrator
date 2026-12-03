# Phase 0 — technical spike: measurements and go/no-go

Date: 2026-12-02. Machine: Apple M4 Max, 48 GB, macOS 26.6. Browser: headless Chrome 158 driven by Playwright.
Versions: marimo 0.26.0, anywidget 0.11.0, wigglystuff 0.6.2, NumPy 2.5.5, numba 0.68.1, Pyodide 314 (python 3.14) for WASM.

Every number below comes from a script in `spike/`. Raw output is in `spike/results/`. How to reproduce is at the end.
Medians are given unless stated otherwise; p95 is in brackets.

## 1. Headline findings (things that change the design)

1. **The 100 ms target holds through the full marimo path.** Parameter change → cell re-run → new 512×512 raster → painted: **35 ms** with JPEG transport, **57–62 ms** with raw RGBA. This holds whether the viewer is recreated each time or kept and updated.
2. **Raster transport costs ~35 ms per MB.** marimo sends widget buffers base64-encoded inside JSON over the websocket (`marimo/_messaging/notification.py`). Raw RGBA (1 MB at 512²) therefore dominates the budget. The viewer should send compressed frames: JPEG or WebP while interacting, lossless when settled, or 1-byte palette indices plus a JS lookup table for categorical rasters such as basins and regions.
3. **Linking a click to a parameter works without `mo.state` in user code, but only from JS.** An atlas viewer that holds the parameter widget through `anywidget.WidgetTrait` can call `host.getModel(ref)` and then `model.set(...)` / `save_changes()`. That re-runs every cell depending on the parameter. Setting the parameter's trait from **Python does not** trigger a re-run. A `mo.state` hidden inside a library object does not trigger one either, because marimo only re-runs cells that reference a *global* bound to the `State`.
4. **anywidget composition works in marimo 0.26.** Child widgets passed as values render through `host.getWidget(ref)`. Nesting is fine (tested at depth 2, ~1.5 ms to mount), and clicks in children reach Python. This is the mechanism for `compare`, `contact_sheet`, `atlas` and operator composition.
5. **`mo.ui.dictionary` / `array` / `batch` deep-copy their elements, and anywidgets refuse to be copied.** Any `mo.ui.anywidget(...)` inside them raises `NotImplementedError`. Our own widgets can implement `__deepcopy__`, which was tested and works. Third-party ones (wigglystuff) cannot. Since `mi.param` returns a global UI element anyway, the recommendation is that `mi.controls` should be layout only (sidebar or stack) rather than a `dictionary`.
6. **marimo coalesces input: the latest change wins.** In a 60 Hz drag with 100 ms of compute per frame, 9 of 60 values were rendered and the lag stayed bounded (~150–225 ms) instead of queueing. Fluidity degrades gracefully.
7. **WASM works, with three caveats.**
   - Dependencies of a local package are not discovered. They must be imported in the notebook or declared with PEP 723.
   - numba and `mo.persistent_cache` are unavailable.
   - `--execute` ships an instant output snapshot, but the kernel then **recomputes** the cell. Expensive invariants such as problem 17 therefore need precomputed data files to be interactive in WASM.

## 2. Measurements

### 2.1 Python ↔ JS round trip (`s01_roundtrip.py`, `s01b_transport.py`)

| Test | Median [p95] |
|---|---|
| custom message ping-pong | 0.8 ms [1.2] |
| trait round trip (JS sets x, Python observer sets y) | 2.0 ms [2.3] |
| blob transfer, zero bytes (websocket compresses it) | 1 MB: 10.5 ms; 4 MB: 38 ms |
| raster request → compute → transfer → paint, RGBA 256² | 16.7 ms (compute 2.8) |
| same, RGBA 512² | 51.9 ms [66] (compute 10.6, paint 3.5) |
| same, RGBA 1024² | 194.6 ms (compute 42) |
| 512² via a `Bytes` trait instead of a custom message | 52.0 ms — same cost |

Encodings for a 512² domain-colouring frame (total includes compute ≈ 11 ms):

| Encoding | Bytes | Python encode | Total |
|---|---|---|---|
| raw RGBA | 1 048 576 | 0 | 52.5 ms |
| index8 + JS LUT | 262 144 | 0.1 ms | 18.6 ms |
| PNG (level 1) | 284 451 | 3.9 ms | 36.5 ms |
| WebP lossy q90 | 21 546 | 4.5 ms | 18.6 ms |
| WebP lossless | 144 898 | 8.1 ms | 37.5 ms |
| JPEG q90 | 32 960 | 1.2 ms | **16.6 ms** |

### 2.2 Reactive path through marimo cells (`s02_reactive.py`)

Two cells: the parameter widget, then a cell that reads `c.value`, computes, and updates the viewer. Each run was 40 changes.

| Viewer strategy | RGBA | JPEG |
|---|---|---|
| new viewer widget every re-run | 62.5 ms [76] | 35.0 ms [35.5] |
| same viewer instance, re-output | 58.6 ms [70] | 35.0 ms [36.5] |
| viewer displayed once elsewhere, updated as a side effect | 56.6 ms [58] | 35.1 ms [35.6] |

The Python cell itself takes 13–17 ms, so marimo's re-run machinery adds about 18 ms.

60 Hz drag burst (60 changes, side-effect viewer, JPEG):

| Extra compute per frame | Frames painted | Last change → its paint |
|---|---|---|
| 0 ms | 59 / 60 | 33 ms |
| 100 ms | 9 / 60 | 226 ms |

### 2.3 Compute budget at 512² (`s07_compute.py`)

| Load | Time |
|---|---|
| domain colouring, problem 1 (NumPy, complex64) | 11.5 ms |
| Newton basins, 4 roots, 30 iterations, problem 10, NumPy | 67 ms |
| same with numba `parallel=True` | 12 ms (first call: ~1 s JIT) |
| 2D histogram 10⁶ points, `np.histogram2d` / `np.bincount` | 86 ms / **3 ms** |
| 2D histogram 10⁷ points, `np.histogram2d` / `np.bincount` | 860 ms / **32 ms** |
| video: 120 frames 512² piped as raw RGBA to ffmpeg (x264) | 1.5 s total, 81 fps including compute |

Consequences:
- Densities must use `bincount` on flattened indices, never `histogram2d`.
- Newton basins in pure NumPy fit the budget, but only barely once transport is added (~67 + 25 ms). numba fits easily, but it is not available in WASM, so it can only be an optional accelerator.

### 2.4 Caching (`s07_cache.py`)

| Case | Miss | Hit |
|---|---|---|
| `mo.cache` defined in the notebook, args (lambda, complex, 512² array) | 210 ms | 3.1 ms (hashing a 4 MB array) |
| `mo.cache` defined in an imported module (how the library would use it) | 205 ms | 0.2 ms |
| a new lambda object with the same source | — | hit (hashed by source, so it survives cell re-runs) |
| a different `c` or a different function | miss (correct) | — |
| `mo.persistent_cache`, second process | 1032 ms | 2.5 ms |

Pitfalls:
- `mo.cache` hashes the *contents* of the variables the function references. A function that mutates a referenced counter therefore never hits.
- `mo.cache` on a function defined in a plain `__main__` script (outside marimo) raises a `TypeError`. Decorated in an imported module, it also works from plain Python, so library-core tests are fine.

### 2.5 Progressive output (`s04_progressive.py`)

A thread renders levels 16 → 512, 0.3 s each. The cell is re-triggered while the run is at level 64.

- `mo.Thread` + `mo.output.replace(mo.image(...))`: each level arrives ~0.3 s apart. On re-trigger the old output is cleared, `should_exit` stops the old thread, and the new run starts. No stale frame is shown.
- `mo.Thread` updating a persistent viewer's trait: works, with the same cadence. However, **one stale frame from the old thread was painted** after the re-trigger. The library must check a generation counter (or `should_exit`) before every push.
- `mo.status.progress_bar` inside the thread: works.

### 2.6 WASM (`s08_wasm.py`, `s11b_execute.py`, exported with `marimo export html-wasm`)

| Item | Result |
|---|---|
| anywidget, custom messages, binary buffers | ok. Ping 0.5 ms; 512² RGBA frame **20 ms** total (no base64 websocket) |
| NumPy | ok, 2.4.3. Domain colouring 512² in 16–17 ms (vs 11 native) |
| local module next to the notebook | bundled automatically as a wheel |
| that module's own dependencies | **not** discovered. Must be imported in the notebook or declared |
| scipy, sympy, mpmath, Pillow | ok, if imported statically |
| numba | unavailable |
| `mo.cache` | ok |
| `mo.Thread` | starts and joins without error; progressive behaviour not verified in WASM |
| `mo.persistent_cache` | fails (`BlockException`) |
| ffmpeg / subprocess | unavailable, so no video export in WASM |
| `mo.image(ndarray)` | needs Pillow imported, otherwise `ModuleNotFoundError` |
| `--execute` | outputs appear instantly as a snapshot (0.8 s), then the kernel recomputes (the 2 s cell ran again). The cache is not reused |

### 2.7 Parameter widgets (`s05_params.py`)

All rendered in `mo.sidebar`. Each change re-ran the dependent cell with the right value.

| SPEC type | Candidate | Result |
|---|---|---|
| real | `mo.ui.slider` | ok (float) |
| integer | `mo.ui.slider(step=1)` | ok (int) |
| complex | `wigglystuff.Slider2D` | ok, but it is a square pad separate from the plot |
| complex | custom anywidget point (spike `ComplexParam`) | ok; also usable *inside* the viewer canvas |
| vector of complex | `mo.ui.matrix` | **no**: rejects complex input (`TypeError`) |
| vector of complex | several draggable points | to be written in the viewer (same code as complex) |
| matrix (real) | `mo.ui.matrix` | ok (drag or double-click to type) |
| matrix | `wigglystuff.Matrix` | works, but is deprecated ("graduated to `mo.ui.matrix`") |
| variable point set | — | no ready widget fits (`ChartPuck` needs a Matplotlib figure; `ScatterWidget` is a brush). To be written in the viewer |
| string | `mo.ui.text` | ok |
| finite choice | `mo.ui.dropdown` | ok |

### 2.8 Display protocol and laziness (`s06_display.py`)

- `_display_` returning a layout that contains an anywidget: renders, and is interactive (clicks reach Python).
- An object that is constructed but never displayed **never computes**, so laziness through `_display_` works.
- `_mime_`: works.
- Two-cell constraint: every test above puts the parameter in one cell and reads `.value` in another, and that pattern works throughout. Reading in the defining cell does not update; this is marimo's documented rule and was not re-tested.

### 2.9 Development workflow

| Item | Result |
|---|---|
| setup cell + `@app.function` | used throughout. Top-level functions import cleanly (`from s10_battery_shape import battery_lines`) |
| pytest on notebooks | `pytest spike/s10_battery_shape.py` collects `test_*` functions; 2 passed. The line counter for `# battery` cells is prototyped there |
| `marimo check` | runs on all spike notebooks; only a formatting warning (missing `__generated_with`) |
| PEP 723 + `--sandbox` | `marimo export html --sandbox` resolved and ran in ~3 s |
| PDF export | `marimo export pdf` works through WebPDF after `nbformat` + `nbconvert`; the `mo.image` raster is in the PDF |
| anywidget hot reload | works in `marimo edit` with `ANYWIDGET_HMR=1` + `watchfiles`: JS reloads and widget state is kept (counter stayed at 3). Does nothing in `marimo run` |
| `line_timing` | present as an experimental runtime flag in 0.26.0; not exercised headless |
| marimo pair | available as a skill; not exercised in this spike |

Note: the user-level marimo config starts `marimo edit` with cells not run (lazy). Automation has to press "run all".

## 3. Go / no-go for SPEC §4.5

### Library core

| Feature | Decision | Evidence / condition |
|---|---|---|
| anywidget + composition API | **GO (core)** | §1.4. Children via `WidgetTrait`; lists need a custom `to_json` (done in the spike) |
| anywidget hot reload | **GO (dev)** | §2.9, `marimo edit` only |
| `_display_` / `_mime_` | **GO (core)** | §2.8 |
| `mo.ui.matrix` | **GO for real matrices; NO-GO for complex vectors** | rejects complex. Complex vectors become draggable points in the viewer |
| `mo.state` | **NO-GO as the internal link mechanism** | Hidden state does not trigger re-runs, and Python-side trait writes do not either. Replace it with JS-side writes into the parameter's model (§1.3). Accumulating state (problem 9) can live inside the viewer widget. `mo.state` stays available to users, but nothing requires it |
| `mo.cache` | **GO (core)** | §2.4. Keep referenced state immutable; use it in library modules |
| `mo.persistent_cache` | **GO locally; NO-GO in WASM** | §2.4, §2.6. Atlases need a fallback to `mo.cache` or a data file under WASM |
| `mo.Thread` + `mo.output.replace` | **GO** | §2.5. Pushes into a viewer must be generation-checked |
| `mo.status.progress_bar` / spinner | **GO** | works inside threads |
| `mo.image` | **GO (static fallback)** | needs Pillow; must be imported explicitly for WASM |
| `mo.ui.batch` / `dictionary` / `array` | **NO-GO for the control panel** (conditional GO) | Deep copy breaks anywidgets. GO only if every library widget implements `__deepcopy__`, and third-party widgets would still be excluded. Recommendation: `mi.controls` = `mo.sidebar` + `mo.vstack` of the global parameters |
| `mo.sidebar`, stacks | **GO** | §2.7. Slides layout not tested (optional recipe) |
| wigglystuff | **partial** | `Slider2D` usable as a fallback for complex parameters. `Matrix` is deprecated. `WidgetDAG` is deprecated in favour of `WidgetFlow` (phase 4, not tested). No widget for point sets or vectors of points: these go in our viewer |
| `mo.ui.matplotlib` | **defer** | optional path, not tested |
| `mo.ui.altair_chart`, `mo.ui.plotly` | **reject** (as in SPEC) | — |

### Sharing and export

| Feature | Decision | Condition |
|---|---|---|
| `marimo export html-wasm` | **GO** | §2.6. Declare all dependencies in the notebook (PEP 723 or imports); no numba, no video, no persistent cache |
| `html-wasm --execute` | **GO, scope reduced** | Gives an instant snapshot only; interactivity recomputes. Problem 17 in WASM needs a shipped data file |
| PDF export | **GO** | needs `nbformat` and `nbconvert` |
| quarto / mdx | phase 3+ (not tested) | — |

### Development workflow

| Feature | Decision |
|---|---|
| setup cell, `@app.function` | **GO** |
| PEP 723, `--sandbox` | **GO** |
| pytest on notebooks (line-count test) | **GO**. Prototype in `spike/s10_battery_shape.py` |
| `marimo check` | **GO** (CI and hook) |
| `line_timing`, debugger | **GO as dev tools** (presence only) |
| marimo pair | **GO for development** (not exercised) |

## 4. Consequences for the phase-1 design (to discuss)

1. **`mi.param` returns a marimo UI element bound by the user to a global** (`c = mi.param(...)`). For a complex parameter, the element is our own anywidget point. The same JS is reused when the point lives inside the object's viewer, so that "c draggable" in problem 1 can mean dragging on the picture itself.
2. **Operator links go through JS.** An atlas holds a `WidgetTrait` reference to the parameter widget and writes into its model on click. No `mo.state` is needed anywhere.
3. **One viewer protocol for all intermediate forms**: raster frames sent compressed (JPEG/WebP while interacting, PNG when idle) or as palette indices. The decision per raster type is made by the library, not the user.
4. **Densities use `bincount`.** Expensive per-pixel maps may optionally use numba when present and NumPy otherwise (and always under WASM).
5. **Battery notebooks declare their dependencies with PEP 723**, so that `--sandbox` and `html-wasm` both work. `mathillustrator` itself will need to be installable by micropip (a pure-Python wheel) for WASM.

## 5. Reproducing

```
uv sync
uv run python spike/run_browser.py --done ping spike/s01_roundtrip.py
uv run python spike/run_browser.py --done transport spike/s01b_transport.py
uv run python spike/run_browser.py --done reactive --tag new-jpeg spike/s02_reactive.py -- --variant new --fmt jpeg
uv run python spike/run_browser.py --done burst --tag burst100 spike/s02_reactive.py -- --variant side --fmt jpeg --burst 60 --work 100
uv run python spike/drive_s03.py          # composition + link variants A/B/C
uv run python spike/drive_s04.py image    # or: viewer
uv run python spike/drive_s05.py
uv run python spike/drive_s06.py
uv run python spike/s07_cache.py; uv run python spike/s07_compute.py
uv run marimo export html-wasm spike/s08_wasm.py -o spike/results/wasm --mode run
python -m http.server 8765 --directory spike/results/wasm &
uv run python spike/run_browser.py --url http://127.0.0.1:8765/ --done wasmping spike/s08_wasm.py
uv run python spike/drive_s09.py          # HMR (marimo edit)
uv run pytest spike/s10_battery_shape.py
```

The spike code (`spike/_probe.py`) is throw-away and is not library API.
