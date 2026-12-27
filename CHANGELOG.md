# Changelog

## 0.1.3 — 2026-12-27

**Definitions as formulas.** `mi.map`, `mi.region`, `mi.iterate` (also `start=`) and `mi.relation` accept a SymPy expression in place of a function: `mi.iterate(z**2 + c, on=mi.plane(-2, 2))`.

- A control made with `mi.param` goes straight into the formula, without `c=c`. Its name is its label, or else the name of its variable in the notebook.
- The other symbols are the variables, in alphabetical order; `sp.Lambda((y, x), ...)` gives another order.
- A relation (`x**2 + y**2 < 1`, `sp.And(...)`) is a set, `sp.Eq(l, r)` the curve where the two sides are equal, a tuple a state of several variables or a vector field.
- The picture shows the formula above it, and `describe()` reports it.
- Special functions such as `sp.zeta` are computed with SciPy when it is installed, and otherwise with mpmath, more slowly and with a warning.
- SymPy is optional: `pip install mathillustrator[sympy]`. It is imported only when a formula arrives, and lambdas work as before.

**Vector fields:** the streamlines are evenly spaced. A line stops where it would come too close to another one, so fields are no longer drawn as a dense tangle, and the orbits of a flow stand out on them.

**`mi.period` near the border of a window.** There the orbit converges slowly and turns round the cycle, so the period came out as NaN or as a multiple of the true one: in the Mandelbrot set the bulbs looked detached from the cardioid, with a fringe of false periods along its border. Now each candidate period, and its divisors, is checked with Newton's method on Tᵖ(x) = x, and accepted only if the cycle found is attracting. On z² + c from 0 it agrees with that test everywhere it was compared, apart from a few points right on the border.

**Sequences:** `mi.map(lambda n: a[n], on=mi.integers(1, N))` draws the points (n, a(n)). Before, a map on the integers was taken for a map of the complex plane. `describe()` reports the range and where the smallest and the largest values are.

**Maps of the integers:** the graph under a cobweb is taken at the integers, as points. It was sampled at real numbers, where `n % 2` is never 0, so for the Collatz map only the branch 3n + 1 appeared.

**Orbits:** `seeds=[0]` with a complex map (z² + c with c complex) draws the orbit in the plane, not as a real cobweb that failed. An orbit that ends on a cycle of a few points is drawn with its path and larger points, so a cycle of 3 shows as a triangle.

**Course:** lesson 9, *Formulas*: tangents, equations, energies and the evolute of an ellipse, written with SymPy.

## 0.1.2 — 2026-12-22

**Pictures that could be wrong**

- A picture is now drawn again when a list, a tuple, a dictionary or another object of the notebook used by its definition changes. Before, only numbers, arrays and plain functions were followed, so editing a global `roots = [...]` could leave the old picture, also in atlases saved on disk. The same holds for functions compiled with numba, methods, `functools.partial` and long chains of helpers.
- Contact sheets over matrices or over very close numbers, and atlases of function systems given as a list of functions, no longer take each other's pictures.
- `mi.iterate` on `mi.integers`: a value beyond the 64-bit integers is an escape. Before it wrapped around, and `n**2` seemed to take 2 to the cycle 0.
- `mi.generate` with `depth=`: two images with the same centre are both kept (a square and the same square rotated by 45°).

**`marimo run`:** each reader has their own pictures. Before, a second reader of the same notebook saw none.

**Other fixes**

- `mi.generate` with a single Möbius generator no longer runs forever.
- A parameter may be written before the variables: `lambda c, z: z**2 + c`, and `mi.section` may fix the first coordinate.
- An atlas over two integer parameters gives them integer values, and `atlas.data()` lists the values used. `mi.largest` accepts lattices whose size is a parameter.
- The "video" button exports with the colours of `mi.theme`.
- Changing only `fps` updates an animation; `mi.period(transient=0)` has no transient.

## 0.1.1 — 2026-12-20

**`mi.overlay`:** a region is now transparent outside the set and translucent inside, so `mi.overlay(f, region)` shows the region on the map of `f`, and two regions show their intersection. The order of the arguments no longer hides a region behind a map. A region on its own looks as before.

**`mi.relation`:** small graphs show their elements written on the nodes (at most 63 short ones, when the set has no positions of its own). `labels=False` removes them, `labels=True` always writes them.

**`mi.sample`:** an error inside a process (a sampler with `yield`) is reported every time. Before, only the first drawing failed and the next ones showed the last good state.

**Course:** eight lessons with exercises in `course/`, also on the documentation site. Each exercise has an automatic check, a hint and a solution.

**Example:** `examples/calkin_wilf.py`, the Calkin–Wilf tree of the rational numbers and Newman's sequence.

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
