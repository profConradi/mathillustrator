# Abstraction breaks

SPEC §5: when a battery problem would need a special case in the library, record it here instead of adding it.

## Phase 1

None. Problems 1, 3, 10, 11, 12 and 29 are expressed with the generic modes, operators and invariants only.

Things that came close and should be watched:

- **Problem 12 needs the step index** (`r_n` follows the sequence). This was solved generically with the reserved argument `n`, which also covers any non-autonomous map, and `t` for flows. It is an API decision, not a special case: see PHASE1.md §4.1.
- **Default seeds.** Invariants need a seed when the object has none. The default is a deterministic "generic" point of the domain (golden-ratio fractions), chosen to avoid symmetric fixed points.
  - For the Mandelbrot atlas, the mathematically meaningful seed is the critical point. The library cannot know it, so the user writes `mi.escape_time(seed=0)`.
  - If more problems need "the critical point", that is a sign the definition should be able to declare it.
  - Phase 2: no new case.

## Phase 2

None. Problems 2, 5, 6, 7, 8, 9, 14, 16, 17, 18, 19 and 20 use generic constructors, operators and invariants only.

Things that came close and should be watched in phase 3:

- **Problem 14 needed two views of one object, one of them drawn over a fixed curve.** This was solved with two generic operators, `mi.project` (pulled forward from phase 3) and `mi.overlay` (not in the SPEC's operator list). No special case, but the operator set grew: see PHASE2.md §4.4.
- **Problem 17's invariant reads the generator matrices** through `G.generators()`, an accessor specific to the generative mode. It is the escape hatch working as intended (SPEC §4.4), but it means a user invariant depends on the mode of the object it receives.
- **Problem 20's chessboard colouring** depends on detecting reflection groups, by checking numerically that every generator is an involution. It is a generic rule, but it is a heuristic in the rendering layer. If another problem needs a different colouring of generated images, colouring should become an option rather than a second heuristic.
- **Reserved parameter names in generative objects:** `generators`, `rules`, `start`, `depth`, `angle`. A user parameter with one of these names would collide. None does in the battery.

## Phase 3

None. Problems 4, 13, 15, 21–28 and 30 use generic constructors, operators and invariants only. Problem 29 now has video export.

Things that came close and should be watched:

- **The name `n`.** The reserved step index `n` collided with the natural name of an integer state (problem 13: `lambda n, a, b: ...`). Rule adopted: `n` is the step index only when the definition has another state variable. It is a generic rule, but it is a second meaning for a reserved name.
- **Problem 15 needs the seeds to depend on a parameter.** The initial conditions must lie on the energy surface H = E. Solved generically: `seeds=` may be a function of the parameters. To allow it, parameters are now passed to a function only if it declares them. Watch for confusion when a parameter is silently not passed.
- **Problem 15 plots (y, p_y), not the first two remaining coordinates (y, p_x).** No special case: the section has three remaining coordinates and is shown in 3D, and `mi.project` picks the plane.
- **Problem 27 ("two renderings of the same object") and problem 30 ("the atlas of problem 5").** Both were read as compositions of existing operators: `mi.compare(G, mi.atlas(G, mi.spectrum, over="r"))` and `mi.atlas(mi.section(R, c=c), mi.components, over="c")`. If Simone meant something else (for example, a rendering switch on one object, or the two-parameter atlas over (a, b)), see PHASE3.md §4.
- **Problem 21 "exhaustive vs random".** Solved by a generic option, `exhaustive=True` (an enumeration, called once), adopted in the phase-3 review in place of a detection heuristic.
- **Reserved names in random objects:** `steps` (processes), and the options `size`, `seed`, `repeats`. In relations: the parameter `matrix` (adjacency given as an array).

## After phase 4

- **A parameter defined in the cell that displays it.** marimo re-runs the cells that *use* a control, never the cell that defines it. So `roots = mi.points(...)` followed by `mi.iterate(newton, roots=roots, ...)` in one cell did not redraw: only a double-click (which asks Python for a new render) showed the change. This was found by Simone, and the documentation pages had the same pattern.
  - **Fix.** A parameter records the cell that created it. A display in that same cell listens to the parameter's value and redraws into the same viewers. Parameters from other cells are left to marimo's reactivity, so nothing is drawn twice. This covers objects, atlases, compare, contact sheets and animations.
  - **What it does not cover.** Other outputs of that cell, such as `obj.describe()` or a `print`, do not update, because marimo does not re-run the cell. To have them update, put the parameter in a cell of its own, as in the battery.

- **A figure of Northshield's paper**, square roots of 2 × 2 matrices by Newton's method (Simone's request), needed three things:
  - the starting state as a function of the point, since the plane is a slice of the space of 2 × 2 matrices;
  - a matrix state;
  - a way to see points that neither escape nor converge.

  All three were solved generically with `mi.iterate(..., start=...)`. The definition receives a matrix when `start` returns one. Singular points stop. Undecided points are shaded by the size of their state, but only with `start=`: elsewhere, for example inside Julia sets or in the standard map, this shading would change pictures that are right as they are.

- **Feigenbaum's universal function in the complex plane** (Simone's request) needed no new feature: the definition is the limit of rescaled iterates, and the same function gives the real graph, the domain colouring, the functional equation side by side and the dynamics, one call each. Its very fast growth showed three defects, all fixed generically: a smooth escape time that became negative, warnings on overflow, and false poles in `describe()`.

- **Colours** (Simone's request): a `cmap=` option on each object would put a graphic choice next to the definition, and would be taken for a parameter of the definition. `mi.theme` sets the colours once for the notebook, by role. The limit is accepted: two pictures of the same kind cannot have different palettes.

- **Regions in `mi.overlay`** were opaque, also outside the set, and hid what was beneath. Fixed generically, without a new option: pictures drawn on white paper (regions, generated points coloured by generator) lose the white in an overlay and look the same on a white background. Opaque pictures (maps, fates) always go to the bottom; of two of them only the last one is visible.

- **The Calkin–Wilf tree** (Simone's request) was one call to `mi.relation`, but the nodes did not say which fraction they were. `mi.relation` now writes the elements of small graphs on the nodes; `labels=` (approved by Simone) turns this off or on. Still missing: a top-down layout for trees.

- **Definitions as SymPy formulas** (Simone's request) needed no mode to change: one adapter turns a formula into a function whose argument names are the variables and the controls, so every constructor reads it as it reads a lambda. Things that came close and should be watched:
  - **The name of a control** is its label, or else the name of its variable, found by looking at the caller's frames. It is a heuristic; when it fails the symbol gets a neutral name (`p123`) and the picture still works.
  - **The reserved names `n` and `t`** stay the step index and the time; in a formula they are put after the other variables, so `(x + n, y)` has state (x, y).
  - **A constant has no free symbol.** In `mi.map` it gets the variable of the domain (`x` on an interval, `z` on a plane), so that a formula like the horizontal line `f.subs(x, p)` draws instead of failing.
  - **Special functions without SciPy** are computed with mpmath, point by point: right but slow, with a warning.
  - Out of scope: `mi.generate` and `mi.sample`, whose definitions are rules, matrices and random processes; `seeds=` (a list of points, not a formula); a matrix state in the definition itself (`start=` accepts a matrix formula, the map stays a lambda).
