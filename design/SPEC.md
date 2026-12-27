# MathIllustrator — design specification

Design document for development with Claude Code.

- **Package:** `mathillustrator` (imported as `mi`)
- **License:** Apache 2.0
- **Development environment:** local, macOS
- **Language:** code, docstrings, documentation and notebooks in English

## 0. Relation to the previous MathIllustrator

The name is reused, but this is a **rewrite from scratch** on a clean codebase. The previous implementation was example-driven (a set of named demos) and was abandoned for that reason. Do not port its code or its API. If any utility from it is worth keeping, list it in `REUSE.md` and get approval before copying it.

## 1. Goal

A tool for **exploring new mathematics** in a marimo notebook by writing only the mathematical definition of an object, with no plotting code and no UI code.

Generality must not come from a collection of examples. It comes from two small, closed sets:

- the **modes** in which a mathematical object is given (six);
- the **operators** used to explore it (six).

Every operator must work on every mode without special-case code.

## 2. Non-goals

- **Not a CAS.** Symbolic and numerical computation stays with NumPy, SymPy, mpmath, SciPy. The library handles definition → rendering → exploration. A definition may be written as a SymPy formula (December 2026): the library only translates it into a function, and any symbolic work, such as a derivative, is done by the user with SymPy.
- **Not a gallery.** No object with a proper name inside the library (no `mandelbrot()`, `barnsley_fern()`, `lorenz()`). If one appears, it is a design defect.
- **No 3D** in this phase. Objects in ℝⁿ with n ≥ 3 enter only through `project` / `section` onto the plane.

## 3. Conceptual model

### 3.1 Modes of giving an object

| Mode | Constructor | The user provides | Default renderings |
|---|---|---|---|
| Explicit | `mi.map` | f: D → ℝⁿ or ℂ, or a vector field | curves, domain colouring, fields and streamlines |
| Implicit | `mi.region` | predicate `p(x, y, **params) -> bool` or equation `g = 0` | regions, level sets |
| Iterative | `mi.iterate` | map T (discrete) or field (continuous flow) + seeds or a domain | orbits, attractors, basins, escape times |
| Generative | `mi.generate` | generators + composition or rewriting rule | group orbits, IFS, L-systems, cellular automata |
| Random | `mi.sample` | sampler `s(rng, **params)` | densities, point clouds, histograms |
| Relational | `mi.relation` | a set + a relation or adjacency matrix | graphs, chord diagrams, matrices |

An object is a lazy description: (mode, definition, domain, parameters, rendering). It is computed only when displayed or queried.

### 3.2 Exploration operators

| Operator | Meaning |
|---|---|
| parametrize (implicit, via `mi.param`) | every declared parameter becomes a control |
| `mi.atlas(obj, invariant, over=...)` | draws an invariant of the object over its parameter space; clicking the map sets the parameter and shows the object |
| `mi.contact_sheet(obj, over={...})` | grid of thumbnails over a parameter grid; clicking a thumbnail opens it |
| `mi.compare(a, b, ...)` | side-by-side instances or renderings, with linked state |
| `mi.project(obj, ...)` / `mi.section(obj, ...)` | from ℝⁿ to the plane; sections of flows (Poincaré) and of regions |
| `mi.animate(obj, param, path)` | varies a parameter along an interval or a path; video export |

Operators return objects, so they compose: `mi.atlas(mi.section(...))` must work.

### 3.3 Parameters

**Binding decision:** the mathematical definition receives parameters **as named arguments**, not through a closure.

```python
c = mi.param(-0.75 + 0.1j)                                    # cell 1
J = mi.iterate(lambda z, c: z**2 + c, c=c, on=mi.plane(-2, 2))  # cell 2
```

Reason: `atlas`, `contact_sheet` and `animate` must be able to substitute the value of `c` without touching the control. With a closure (`lambda z: z**2 + c`) this is impossible.

Parameter types to support, each with its own control:

| Type | Example | Control |
|---|---|---|
| real | `mi.param(0.5, (0, 1))` | slider |
| integer | `mi.param(3, (2, 12), integer=True)` | stepped slider |
| complex | `mi.param(0.3+0.2j)` | draggable point in the plane |
| vector | `mi.param(np.zeros(7, complex))` | several draggable points |
| matrix | `mi.param(np.eye(2))` | matrix widget |
| variable point set | `mi.points([...])` | points that can be added and removed |
| string | `mi.param("AABAB")` | text field |
| finite choice | `mi.param("p4m", choices=[...])` | dropdown |

Which marimo and wigglystuff widgets cover these types must be checked in phase 0. Where none fits, write an `anywidget` widget.

## 4. Architecture

### 4.1 marimo constraints to respect

- A UI element's value can only be read in a cell other than the one that defines it. The API must feel natural with two cells (parameters, then object).
- Reactivity works at cell level: moving a control re-runs the cells that use it. Objects must therefore be cheap to rebuild, and computation must be cached (`mo.cache`; `mo.persistent_cache` for contact sheets and atlases).
- Objects display themselves through the `_display_` / `_mime_` protocol when they are the last expression of a cell.

### 4.2 Layers

1. **Core** (pure Python + NumPy): lazy objects, vectorised evaluation on grids, samples and orbits. No graphics dependencies.
2. **Rendering**: produces one of three intermediate forms, always accessible to the user:
   - RGBA raster (domain colouring, basins, regions, densities);
   - vector geometry (polylines, points, segments);
   - graph (nodes, edges, layout).
3. **Interactive viewer**: an `anywidget` widget with a 2D canvas (WebGL where needed) that receives the intermediate forms, handles zoom, pan, draggable points and clicks, and sends events back to Python.
4. **Static export**: high-resolution PNG and video (ffmpeg) from the same intermediate forms, with no Matplotlib in the main path.

Matplotlib remains only as an optional output, because regenerating a figure is too slow for fluid interaction.

### 4.3 Performance targets (measurable)

- Cheap map on a 512×512 grid, from parameter change to updated image: < 100 ms on a recent laptop.
- Densities of 10⁶–10⁷ points: accumulated into a 2D histogram in Python; only the raster is transferred.
- Expensive user-supplied computation (for example the discreteness test of problem 17) must be cacheable and progressive: the atlas fills in at increasing resolution.

### 4.4 Escape hatch

Every object exposes its raw data (`obj.data()` → arrays) and its intermediate form (`obj.render()`). The abstraction must never prevent doing by hand what it does not provide.

### 4.5 Use of advanced marimo features

MathIllustrator should exploit marimo as fully as possible. **Admission rule:** a feature is adopted only if it serves at least one battery problem or the development workflow. A feature used for its own sake is a defect, like a named example. Track the current marimo version and re-check this table at each phase review.

#### Library core

| Feature | Use in MathIllustrator | Battery | Decision |
|---|---|---|---|
| `anywidget` (incl. composition API) | the interactive viewer; composition lets `compare`, `contact_sheet` and `atlas` render child viewers passed as values, which is exactly operator composition | all; esp. 14, 18, 27, 28, 30 | adopt (core) |
| `anywidget` hot reload | develop the viewer's JS with state preserved | dev | adopt |
| `_display_` / `_mime_` protocol | objects display themselves | all | adopt (core) |
| `mo.ui.matrix` (matrix and vector input) | matrix and vector parameters | 2, 16, 21, 26 | adopt; check that entry-as-slider editing suits complex vectors, else custom widget |
| `mo.state` | accumulating state (click adds an orbit); bidirectional links (atlas click → parameter, linked views) | 9, 14, all atlases | adopt, confined to the library internals; never required in user code |
| `mo.cache`, `mo.persistent_cache` | cache evaluations; persistent cache for atlases and contact sheets across sessions | 5, 11, 12, 17, 18, 24 | adopt (core) |
| `mo.Thread` + `mo.output.replace` | progressive filling of atlases at increasing resolution; background rendering of animations | 17, 22, 23, 24, 29 | adopt |
| `mo.status.progress_bar` / spinner | long exports and expensive invariants | 15, 17, 22, video | adopt |
| `mo.image` | static fallback rendering of rasters (headless runs, exports, WASM without the viewer) | all raster problems | adopt |
| `mo.ui.batch` / `mo.ui.dictionary` / `mo.ui.array` | build the control panel automatically from declared parameters | all | adopt (core) |
| layouts: `mo.sidebar`, `mo.hstack` / `mo.vstack`, grid and slides layouts | `mi.controls(obj)` places controls in a sidebar; slides layout for presenting an exploration | all; presentation | adopt `mo.sidebar` and stacks; slides as an optional recipe |
| wigglystuff widgets (draggable points, 2D slider, matrix, `WidgetDAG`) | candidates for complex, point-set and 2D parameters; `WidgetDAG` to display the object/operator graph | 1, 7, 8, 10, 30 | verify in phase 0; reuse where they fit, otherwise implement in the viewer |
| `mo.ui.matplotlib` (box and lasso selection) | only on the optional Matplotlib output path, e.g. lasso-select a region of an atlas | optional | consider |
| `mo.ui.altair_chart`, `mo.ui.plotly` | — | — | reject for the main path (do not scale to rasters and 10⁶ points) |

#### Sharing and export

| Feature | Use | Decision |
|---|---|---|
| `marimo export html-wasm` | share explorations as self-contained web pages | adopt; document which modes work in Pyodide |
| `html-wasm --execute` (bundles the runtime cache) | share notebooks whose expensive invariant was computed locally (e.g. problem 17) as interactive snapshots | adopt |
| PDF export | static handouts of an exploration | adopt via `mo.image` fallback |
| quarto-marimo / mdx-marimo | documentation site with live examples | phase 3 or later |

#### Development workflow

| Feature | Use | Decision |
|---|---|---|
| setup cell (`with app.setup:`) and reusable top-level functions | battery notebooks import cleanly; user-defined math functions are importable and testable | adopt |
| PEP 723 inline dependencies, `marimo edit --sandbox` | every battery notebook is self-contained and reproducible | adopt |
| pytest on notebooks | the line-count and correctness tests for the battery run inside the notebooks | adopt |
| `marimo check` | lint battery notebooks in CI and as a Claude Code hook | adopt |
| `line_timing` (experimental), visual debugger | measure the performance targets in 4.3 during development | adopt as dev tools |
| marimo pair | Claude Code works inside the running battery notebooks during development | adopt for development |

#### Agent-friendly objects (phase 4, after the battery passes)

Every object gets a compact text description (`obj.describe()`: mode, parameters, domain, summary statistics of the last evaluation), so that an agent connected through marimo pair or the chat's code mode can read what is on screen and propose the next exploration. Not part of phases 1–3.

## 5. Acceptance criterion

The test battery (appendix A) is fixed **before** the API and must not be altered to suit the implementation.

- Each problem becomes a notebook `battery/NN_name.py`.
- Each problem is expressed in **at most 5 lines** that use the library, excluding imports and pure mathematical functions the user would write anyway (for example the invariant of problem 17).
- No plotting or UI lines: no `plt`, no `mo.ui`, no manual layout.
- An automated test runs each notebook headless and checks the line count of the cell marked `# battery`.

**Abstraction-break rule:** if a problem requires a special case in the library, do not add it. Record it in `ABSTRACTION_BREAKS.md` (which problem, which abstraction fails, proposed changes) and discuss with Simone before changing the API.

## 6. Phases

| Phase | Content | Problems that must pass |
|---|---|---|
| 0 — technical spike | Python ↔ anywidget round-trip latency; anywidget composition API (child widgets as values); `mo.state` for linking a viewer click to a parameter; `mo.Thread` + `mo.output.replace` for progressive output; `mo.ui.matrix` and wigglystuff widgets against each parameter type; `_display_` protocol; two-cell constraint; what runs under `html-wasm` | none; deliver a note with measurements and a go/no-go for each feature in 4.5 |
| 1 — core | explicit and iterative modes, `param` (real, integer, complex), `atlas` | 1, 3, 10, 11, 12, 29 (without video export) |
| 2 | implicit and generative modes, vector/matrix/set/string parameters, `contact_sheet`, `compare` | 2, 5, 6, 7, 8, 9, 14, 16, 17, 18, 19, 20 |
| 3 | random and relational modes, `project`, `section`, `animate` with video | 4, 13, 15, 21–28, 30 |

At the end of each phase: API review with Simone. If phase 1 shows that the abstraction does not hold, stop there.

---

## Appendix A — test battery

### Explicit

| # | Problem | Operator | What it stresses |
|---|---|---|---|
| 1 | Domain colouring of (z³ − 1)/(z² + c), with c draggable | parametrize | rendering of ℂ → ℂ, complex parameter as a point |
| 2 | Closed curve Σ aₖ e^{ikt} with 7 editable complex coefficients | parametrize | vector parameters |
| 3 | Van der Pol field with streamlines; limit-cycle period as a function of μ | atlas (1D) | boundary between explicit (field) and iterative (flow) |
| 4 | Clifford torus in ℝ⁴ with stereographic projection | project | composition of 4D rotation and stereographic projection |

### Implicit

| # | Problem | Operator | What it stresses |
|---|---|---|---|
| 5 | Curves y² = x³ + ax + b; number of real components over the (a, b) plane | atlas | integer invariant, link between map and object |
| 6 | Region of (a, b, c) such that x³ + ax² + bx + c has all roots in the unit disc | section | expensive predicate to vectorise, 3D → 2D section |
| 7 | Voronoi diagram with draggable sites that can be added and removed | parametrize | parameter that is a set of variable size |
| 8 | Lemniscates \|p(z)\| = r with draggable zeros of p | parametrize, animate (r) | level sets that change topology |

### Iterative

| # | Problem | Operator | What it stresses |
|---|---|---|---|
| 9 | Chirikov standard map: a click adds a seed and its orbit | parametrize | accumulating state |
| 10 | Newton basins of a polynomial with draggable roots | parametrize | per-pixel cost, fluidity |
| 11 | Bifurcation diagram of the logistic map | atlas (1D) | set-valued invariant |
| 12 | Markus–Lyapunov fractal for an editable sequence | atlas, contact_sheet | string parameter alongside real parameters |
| 13 | Generalised Collatz n ↦ (an + b)/2 or n/2; stopping time as a function of n | contact_sheet over (a, b) | discrete domain ℤ |
| 14 | Stadium billiard: physical space and Birkhoff coordinates | compare | two linked views of the same state |
| 15 | Poincaré section of Hénon–Heiles as the energy varies | section, animate | section as an operator on a flow |

### Generative

| # | Problem | Operator | What it stresses |
|---|---|---|---|
| 16 | IFS with four affine maps given as editable matrices | parametrize, contact_sheet | matrix parameters, point vs density rendering |
| 17 | Riley slice: discreteness as a function of μ ∈ ℂ; limit set on click | atlas | very expensive user-supplied invariant |
| 18 | The 256 elementary cellular automaton rules | contact_sheet | finite discrete parameter, exhaustive exploration |
| 19 | L-system with editable rules, turtle rendering | parametrize | symbolic object → geometry |
| 20 | Hyperbolic tiling {p, q} in the Poincaré disc | parametrize | non-Euclidean geometry, generation depth |

### Random

| # | Problem | Operator | What it stresses |
|---|---|---|---|
| 21 | Eigenvalues of 5×5 Bohemian matrices with entries from a chosen set | parametrize | exhaustive vs random sampling, density on ℂ |
| 22 | Roots of Littlewood polynomials of degree n | animate (n) | millions of points |
| 23 | Diffusion-limited aggregation (DLA) | animate | slow sequential process |
| 24 | Percolation: size of the largest cluster as a function of p | atlas (1D) | stochastic invariant with error bars |

### Relational

| # | Problem | Operator | What it stresses |
|---|---|---|---|
| 25 | Times tables on a circle: k → m·k mod n, m real | animate (m) | continuous parameter on a discrete structure |
| 26 | Cayley graph of S₄ with chosen generators | parametrize | finite algebraic structure, layout |
| 27 | Random geometric graph: adjacency spectrum as the radius varies | compare | two renderings of the same object |

### Cross-cutting

| # | Problem | Operator | What it stresses |
|---|---|---|---|
| 28 | Primes on the Ulam spiral and on the Sacks spiral | compare | rendering as a separate choice |
| 29 | Julia set along a closed path of c around the main cardioid | animate | animation along a path |
| 30 | The object of problem 6 passed to the atlas of problem 5 without rewriting anything | composition | freely composable operators |
