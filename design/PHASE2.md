# Phase 2: status and review notes

Date: 2026-12-03. marimo 0.26.0, anywidget 0.11.0, NumPy only (numba and scipy are not used).

## 1. Result

All twelve phase-2 problems pass. Phase 1 still passes, and problem 12 now uses `contact_sheet` as well, as the battery asks.

The checks are:
- `tests/test_battery.py`: line count, no plotting or UI code, headless run, rendering.
- `tests/browser/interact2.py`: real interaction in headless Chrome against `marimo run`.

| # | Notebook | Library lines | Verified in the browser |
|---|---|---|---|
| 2 | `02_fourier_curve.py` | 2 | seven complex coefficients as points in the pad |
| 5 | `05_elliptic_components.py` | 4 | clicking the atlas sets both `a` and `b`; the curve panel follows |
| 6 | `06_stable_cubics.py` | 3 | moving `c` re-renders the section |
| 7 | `07_voronoi.py` | 2 | clicking adds a site, right-clicking removes one, dragging moves one |
| 8 | `08_lemniscates.py` | 5 | the zeros are handles on the picture; the animation of `r` streams 60 frames |
| 9 | `09_standard_map.py` | 4 | each click adds a seed and its orbit (accumulating state) |
| 12 | `12_markus_lyapunov.py` | 5 | contact sheet of six atlases; clicking a thumbnail sets the sequence |
| 14 | `14_stadium_billiard.py` | 4 | a click in Birkhoff coordinates adds an orbit; both views follow |
| 16 | `16_ifs.py` | 4 | dragging a matrix cell redraws; clicking a thumbnail writes the matrix |
| 17 | `17_riley_slice.py` | 3 | clicking the atlas moves μ; the limit-set panel follows |
| 18 | `18_elementary_ca.py` | 3 | all 256 rules; a click sets `rule`; the slider and the highlight follow |
| 19 | `19_lsystem.py` | 4 | editing the rules redraws and re-frames |
| 20 | `20_hyperbolic_tiling.py` | 4 | changing `p` redraws the tiling |

Unit tests in `tests/test_phase2.py` (17 tests) check:
- **Area:** the area of the unit disc is π.
- **Component count:** it agrees with the sign of the discriminant −4a³ − 27b² on random points away from the singular curve.
- **Section:** the section of problem 6 at c = 0 is the triangle |a| − 1 < b < 1, of area 4.
- **Rule 90:** it gives Pascal's triangle mod 2.
- **Koch curve:** the quadratic Koch word has 25 `F` and ends at (0, 9).
- **Sierpinski attractor:** it avoids the removed central triangle.
- **Reflection-group images:** they are distinct.
- **Contact sheets:** cells and targets, an entry of an array parameter, and a contact sheet of an atlas.
- **Composition operators:** project, overlay and compare.

Totals: 71 pytest tests pass (about 95 s). In the browser, the 21 phase-1 checks pass, and so do the phase-2 checks, including the playground. On a heavily loaded machine some fixed-delay checks used to time out, so they now poll.

## 2. Measurements (browser, 440² plot)

| Path | Time |
|---|---|
| drag a Voronoi site → re-rendered (problem 7) | **21 ms** median |
| drag a zero → re-rendered lemniscate (problem 8) | **18 ms** median |
| drag `c` (problem 1) / a root (problem 10), unchanged from phase 1 | 36 ms / 51 ms |
| component count, 48 000 parameter values (problem 5) | 0.2 s for the labelling, 0.8 s for the grid evaluation |
| Riley test, full atlas 440 × 264 (problem 17) | 4.4 s, progressive; **0 s** when read back from the disk cache |
| 256 cellular automata (problem 18) | under 1 s, streamed into the sheet |
| fern attractor, 1.2 M points → density | 0.1 s |

## 3. API added in phase 2

```python
mi.region(p, on=mi.plane(...), **params)
# p returns bool -> a set; int -> a partition; real -> the curve p = 0

mi.section(obj, c=value_or_param)
# fixes coordinates of a map or region; they become parameters

mi.generate(generators, start=..., depth=..., on=..., **params)
#   a list of functions of the state, an array (k, 2, 3) of affine maps,
#   an array (k, 2, 2) of Möbius maps, or a function of the parameters returning one of these:
#       no depth -> attractor / limit set (density)
#       depth    -> images of start under every word of length <= depth
#   "F -> F+F-F; X -> ..." or a dict   -> rewriting rules, drawn by a turtle (angle=...)
#   a function of (l, c, r) (any odd width) -> a cellular automaton (start=row, depth=generations)

mi.param(np.array([...]))          # a real vector, matrix or stack of matrices -> editable cells
mi.points([...])                   # a point set: click to add, right-click to remove

mi.contact_sheet(obj, over={"rule": range(256)})
#   values can be a list, a range, (lo, hi[, n]), or one array entry: {"A[1, 0, 1]": [...]}

mi.compare(a, b, ...)              # side by side; shared parameters link them; same domain -> linked pan/zoom
mi.overlay(a, b, ...)              # one view, rasters first
mi.project(obj, f, join=False)     # orbits / generated points mapped to the plane by f

mi.components · mi.area            # invariants of regions
obj.at(**{"A[1, 0]": 0.3})         # change one entry of an array parameter
G.generators()                     # the generator matrices, (M, k, 2, 2|3), for user invariants
```

How a generative object is read:
- **The kind comes from what the generators are.**
  - A function that takes cells is a local rule.
  - A function that takes only parameters returns the matrices.
  - Möbius matrices generate a **group**, so inverses are added and only reduced words are used.
  - Affine matrices and lists of functions generate a **semigroup**.
- **Limit sets of groups** are images of a point under *every* reduced word of maximal length within a budget. Random words would follow the harmonic measure, which piles up at the parabolic cusps; this was tried and it was visibly worse.
- **Images up to a depth** are deduplicated by their centroid, level by level. This keeps the {7, 3} tiling at depth 30 down to 6 000 triangles instead of 3·2²⁹ words.

## 4. Decisions to review with Simone

1. **The type of the output decides what a region is.** A function returning bool is a set, one returning int is a partition (Voronoi), one returning a real number is the curve where it vanishes. This avoids three constructors.
2. **The generative mode is chosen by what the generators are** (§3), not by a keyword. Its structural arguments are ordinary parameters with fixed names: `generators`, `rules`, `start`, `depth` and `angle` (the turtle). They can be controls, and a contact sheet can sweep them, e.g. `"generators[1, 0, 1]"`. `angle` is the second reserved name after `n`/`t`.
3. **`mi.section` turns coordinates into parameters.** This is what makes `mi.atlas(mi.section(R, c=c), mi.area, over="c")` work with no extra code; problem 30 already runs headless. `on=` then refers to the remaining coordinates. Poincaré sections of flows (phase 3) will be the same operator applied to a different mode.
4. **Two operators that the SPEC does not list.**
   - `mi.overlay`: problem 14 needs the table under the projected orbits.
   - `mi.project`, from phase 3, used early: it is the honest way to draw the physical view of a billiard.

   Both are generic, but they extend the closed set of operators. Is that acceptable? The alternative is to fold `overlay` into `compare`.
5. **What a click means depends on the view.** On an atlas or a contact sheet it selects. On a view that shows a point set (seeds, sites) it adds a point, and a right-click removes one. Seeds can now be a `mi.points` parameter, which is how problem 9 gets "a click adds an orbit" without user code.
6. **A contact sheet shows all the controls, the swept one included,** like an atlas: a click moves the slider. Earlier, problem 18 hid `rule`; the browser check caught this inconsistency.
7. **Disk cache for atlases.** Results that took at least 1 s are saved in `__marimo__/mathillustrator/` next to the notebook. The key is a content fingerprint plus a hash of the library source, so results from older code are never read. `MATHILLUSTRATOR_DISK_CACHE=0` turns it off; the tests do so. This is my own cache, not `mo.persistent_cache`, because the keys are content hashes of lazy objects rather than of cell code.
8. **Objects whose last full render took more than 0.25 s** first show a half-resolution picture, then refine it in the background. Examples are the eigenvalue predicate of problem 6 and dense IFS.
9. **Chessboard colouring by word parity** is applied only when every generator is an involution, which is checked numerically. Otherwise an image is coloured by its outermost generator. It is a rendering heuristic, generic but debatable.

No abstraction break was needed (see `ABSTRACTION_BREAKS.md`).

## 5. Known limits

- **Matrix cells:** double-click uses the browser's `prompt()` to type a value. An inline editor would be better.
- **Complex parameters as handles:** they are still drawn on every planar view (decision 3 of phase 1). In problem 17, μ appears as a handle in the limit-set plane, where it means nothing. `overlay=False` on `mi.param` would fix it.
- **Component counts** use a 48² grid, so ovals smaller than about two pixels are missed or merged. This shows near the discriminant curve, and as spikes at the edge of the Cassini atlas in the playground. Pass `mi.components(resolution=...)` to change it.
- **The Riley test** is the user's own (Shimizu's lemma for both parabolics plus elliptic traces, words of length ≤ 6). The slice boundary it finds is close to, but inside, the true one.
- **Large contact sheets:** 256 thumbnails make a canvas about 1 400 px tall. That is fine in a notebook, but it does not scroll internally.
- **Random and relational modes, Poincaré sections, video export:** all phase 3.

## 6. Running

```
uv run marimo edit examples/playground.py         # sections 10–17 are new (run all: cells start lazy)
uv run pytest                                      # ~95 s
uv run python tests/browser/interact.py            # phase 1 (21 checks)
uv run python tests/browser/interact2.py           # phase 2 + playground; or e.g. `interact2.py 07 18`
uv run python tests/browser/latency.py
```
