# Changelog

## Unreleased

**`mi.iterate(..., start=...)`.** The initial state can be given as a function of the point of the plane, so the plane can be a slice of a larger state space:

- the state can be a matrix: `start=lambda s, t: [[s, t], [t, 1]]`, and the definition receives `X` as a matrix;
- points where the map is undefined (a singular matrix) stop;
- points that neither escape nor converge are shaded by the size of their state.

**`mi.theme(...)`.** The colours of the whole notebook, chosen once in the setup cell:

- four themes: `default`, `dark`, `print`, `colorblind`;
- colours are given to roles (`escape`, `basins`, `values`, `signed`, `phase`, `density`, `undecided`, `line`), as the name of a palette or as a list of colours;
- 16 sequential and 13 cyclic palettes, plus diverging and categorical ones.

**`steps=` can be a `mi.param`**, so the number of steps can be a slider.

**Example:** `examples/matrix_square_roots.py`, Newton's method for square roots of 2 × 2 matrices (Northshield, 2010).

**Example:** `examples/feigenbaum.py`, Feigenbaum's universal function in the complex plane.

**Fixes**, for functions that grow very fast:

- points that escape in one step are no longer drawn as undecided;
- an overflow gives no numerical warnings in domain colouring;
- `describe()` checks each zero and pole on a fine contour, and counts the grid cells it cannot resolve. It used to report false poles where the argument turns quickly.

**`describe()`** extracts a lambda correctly when it is written inside a call that spans several lines.

## 0.1.0 — first release

**Modes**

Each mode reads a definition and chooses the picture from what the definition returns:

- `mi.map`
- `mi.region`
- `mi.iterate`
- `mi.generate`
- `mi.sample` (with `exhaustive=True` for enumerations)
- `mi.relation`

**Domains**

`mi.plane`, `mi.interval`, `mi.integers`, `mi.cycle`, and lists or arrays of elements.

**Parameters**

- `mi.param` makes a control from its default value: slider, stepped slider, complex point, several points, editable array, text field or dropdown.
- `mi.points` makes a set of points that can be edited.
- A parameter can be dragged directly on the picture.
- A display in the cell that creates its parameter redraws on its own.

**Operators**

`mi.atlas`, `mi.contact_sheet`, `mi.compare` (with linked pan and zoom), `mi.overlay`, `mi.section`, `mi.project`, and `mi.animate`, which exports video, or a GIF when ffmpeg is not installed.

**Invariants**

`mi.period`, `mi.lyapunov`, `mi.attractor`, `mi.escape_time`, `mi.components`, `mi.area`, `mi.largest`, `mi.spectrum`, and invariants written by the user.

**Description for agents**

`obj.describe()` gives a text description, with `.facts` as plain data and `.json()` as JSON.

**Display**

- Pictures are refined progressively.
- Zoom and pan recompute only the visible window.
- Results are cached in memory and on disk.
- `mi.static` gives a static picture, for PDF exports.
- `mi.controls` puts the controls in a sidebar.

**Platforms**

- Runs in marimo 0.26 and in WebAssembly, with `marimo export html-wasm`.
