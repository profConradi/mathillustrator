# Phase 3: status and review notes

Date: 2026-12-03. marimo 0.26.0, anywidget 0.11.0, NumPy (numba and scipy are not used). Video uses ffmpeg 8.1 if it is on the PATH. Without it, `pip install imageio-ffmpeg` provides it; otherwise the export falls back to GIF.

## 1. Result

All twelve phase-3 problems pass. Phases 1 and 2 still pass, and problem 29 now has video export. **The whole battery (30 notebooks) is done.**

The checks are:
- `tests/test_battery.py`: line count, no plotting or UI code, headless run, rendering.
- `tests/browser/interact3.py`: real interaction in headless Chrome against `marimo run`.

| # | Notebook | Library lines | Verified in the browser |
|---|---|---|---|
| 4 | `04_clifford_torus.py` | 3 | dragging rotates the 3D scene in JavaScript (no round trip); `theta` re-projects; the camera survives the re-run |
| 13 | `13_collatz.py` | 4 | 16 thumbnails over (a, b); a click sets both controls; the opened view lists its cycles |
| 15 | `15_henon_heiles.py` | 5 | the animation over E streams frames; the **video** button downloads an mp4 (680 kB) |
| 21 | `21_bohemian.py` | 4 | adding an entry in the pad re-samples both views; no handles on the eigenvalue planes |
| 22 | `22_littlewood.py` | 4 | 2·10⁶ roots per degree; animation over n (rendered, no error) |
| 23 | `23_dla.py` | 2 | all 40 frames of the process arrive; each frame shows its own step |
| 24 | `24_percolation.py` | 3 | a click on the atlas sets p and redraws the lattice |
| 25 | `25_times_tables.py` | 4 | moving m redraws; the animation streams |
| 26 | `26_cayley_s4.py` | 2 | typing new generators gives a new graph (72 edges for three transpositions; 3 elements for one 3-cycle) |
| 27 | `27_random_geometric_graph.py` | 3 | a click on the spectrum sets r and redraws the graph |
| 28 | `28_prime_spirals.py` | 2 | two spirals of the same set, no error |
| 30 | `30_composition.py` | 3 | a click on the components atlas moves the slice c; problem 6's `stable` is imported, not copied |

Unit tests in `tests/test_phase3.py` (28 tests: 21, plus 7 from the final review) check:
- **Collatz:** the transient of 27 is 69 (it reaches 1 after 70 shortcut steps); a = 5 has the cycles through 1, 13 and 17, with periods 5, 7 and 7.
- **Primes:** there are 4203 primes up to 40 000.
- **Poincaré section of x' = y, y' = −x:** it sits at y = +r, and follows r when r changes.
- **Gaussian sampler:** the standard deviation is 1.
- **Exhaustive sampler:** it is called once (its second call repeats the first).
- **Processes:** they are incremental, and going back is identical to a fresh run.
- **Largest cluster:** it is 0 at p = 0 and 1 at p = 1, and its component count agrees with phase 2's.
- **Spectrum of the cycle graph:** it is 2 cos(2πk/n).
- **Cayley graphs:** S₄ has 24 elements and 48 edges; ⟨(0 1)⟩ has 2 elements.
- **Stress layout:** the square comes out with equal sides.
- **Torus:** its radius is 3.
- **Stereographic Clifford torus:** its inner radius is √2 − 1.
- **mp4:** ffprobe counts the frames.
- **GIF:** the fallback works.

In the browser: phase 1 21/21, phase 2 42/42 plus the playground, phase 3 36/36; no console errors. Handle latency is unchanged (36 / 52 / 21 / 19 ms).

Totals: **123 pytest tests pass in 45 s** (phase 2 took 95 s for 71; headless runs no longer wait for a browser that is not there).

## 2. Measurements

| Path | Time |
|---|---|
| Littlewood, n = 16: 2·10⁶ roots (batched companion matrices) | 2.1 s, then cached |
| re-histogram of 2·10⁶ points after a zoom, 440² | 0.15 s |
| Bohemian 5 × 5: 10⁶ eigenvalues | 1.4 s |
| percolation atlas: 100 values of p × 8 lattices 128² (largest cluster) | 0.36 s |
| Hénon–Heiles section: 42 seeds × 16 000 RK4 steps | 0.7 s |
| spectrum atlas: 520 values of r × `eigvalsh` 300 × 300 | 1.2 s (progressive) |
| Collatz: 3000 seeds × 1000 steps, exact cycle detection | 0.04 s |
| DLA: 3000 particles (user generator) | 0.7 s; going back to an earlier frame is instant (snapshots) |
| video: 120 frames, 880², times tables → H.264 | 3.2 s |
| 3D rotation | in the browser only: no Python call while dragging |

## 3. API added in phase 3

```python
mi.sample(s, on=..., size=10**6, seed=0, repeats=8, **params)
#   s(rng, **params) returns:
#       complex numbers or (x, y)      -> points, drawn as a density; called until `size` points
#       real numbers                   -> a histogram
#       a 2D bool / int array          -> one realisation of a lattice
#   exhaustive=True                    -> an enumeration: called once
#   a generator function (yield)       -> a process; parameter `steps` = how many states to advance

mi.relation(r, on=..., start=None, **params)
#   r(k)      -> image(s) of k: a function graph (a list -> several relations, one colour each)
#   r(p, q)   -> predicate on pairs, vectorised over all pairs
#   an array  -> adjacency matrix
#   on = mi.cycle(n) (circle; images need not be integers), mi.integers(lo, hi), a list, complex points
#   start=    -> the set is the closure of start (Cayley graphs)

mi.integers(lo, hi)                  # a domain: seeds of a map on Z, members of a set of integers
mi.cycle(n)                          # Z/n on a circle

mi.map(lambda u, v: (x, y, z), ...)  # 3 components: a surface (or curve) in space, a 3D scene
mi.project(obj, f, **params)         # f -> complex, (x, y) or (x, y, z); f has its own parameters
mi.section(flow, x=0)                # Poincaré section; level may be a mi.param
mi.iterate(..., seeds=lambda E: ...) # seeds as a function of the parameters

mi.largest                           # largest connected component (lattices, regions)
mi.spectrum                          # eigenvalues of the adjacency matrix (relations)
anim.save("a.mp4") · anim.video()    # video (also a button under every animation)
```

## 4. Decisions to review with Simone

1. **What the sampler returns decides the random object**, as the output type does for regions (phase 2, decision 1). There are points, values or lattices, plus two readings by the shape of the definition:
   - `exhaustive=True` declares an enumeration, called once (accepted in the review: it replaces the detection of a sampler that ignores `rng`, which mistook a seeded random sampler for an enumeration);
   - a generator function is a process.

   Problem 21's "exhaustive vs random" is then two samplers side by side.
2. **Processes are generators with a reserved parameter `steps`.** Advancing is incremental and earlier states are kept as snapshots, so an animation that goes forward and back costs one run (problem 23). A later frame never recomputes from scratch.
3. **Invariants of random objects see every realisation.** They return (values × repeats), and the atlas draws the mean ± one standard deviation with error bars. The atlas uses at most 100 columns, since each one is an average. Repeat *r* uses the same seed for every parameter value (common random numbers), so the curve is smooth rather than jagged.
4. **The arity of the relation decides how it is read:** 0 is a matrix, 1 is the image of an element, 2 is a predicate on pairs. Positions come from the set (complex points, a cycle) or from a stress layout of graph distances (SMACOF, NumPy). This draws the S₄ Cayley graph as the truncated octahedron.
5. **3D is a rendering of the plane viewer, not a new viewer.** A map with three components, or a projection to three coordinates, is a 3D scene. JavaScript rotates it (drag) and zooms it (scroll) with no Python call. The camera survives re-runs (problem 4: moving θ keeps the view).
6. **`mi.project` takes parameters of its own** (`theta` in problem 4). Map components have no names, so they are passed to `f` in order. For other objects the coordinates are matched by name.
7. **A Poincaré section is `mi.section` of a flow.** It records upward crossings and shows the remaining coordinates: a plane for two, 3D for three. Problem 15 projects to (y, p_y).
8. **`n` is the state, not the step index, when it is the only variable** (problem 13). See `ABSTRACTION_BREAKS.md`.
9. **A function receives only the parameters it declares.** This is what lets the seeds of problem 15 depend on E without the field taking E. The definitions are positional-only in every constructor, so a parameter may be called `r`, `f` or `T`.
10. **`compare` containing an atlas draws only its map.** The object is already among the compared views. This is how problem 27 reads "two renderings of the same object": the graph, and its spectrum over r.
11. **Problem 30** reads "the atlas of problem 5" as the same atlas (`mi.components`), plus `mi.area`, over the parameter that `mi.section` creates. The alternative reading is the two-parameter atlas over (a, b) of the shadow of the region; it would need sections that leave a 1D region, which are not implemented.
12. **Density colouring changed for everyone:** half logarithmic, half equalised. Before, one hot pixel (for example the real axis of the Bohemian eigenvalues) washed out the rest. Phase 1 and 2 densities (the bifurcation diagram, IFS) were checked again in the browser.
13. **Video is drawn by Pillow from the intermediate forms**, not by screenshots, at twice the screen size. It is piped to ffmpeg, with a GIF fallback. In a cell, `anim.save` shows a `mo.status.progress_bar`.

## 5. Fixed in the final review

- `mi.relation(f, on=list)` with f returning arbitrary elements (tuples) drew **no edges**: the images were turned into an array of numbers. They now stay Python objects.
- `mi.project(..., join=False)` to three coordinates ignored `join`: points were drawn as lines.
- Graph distances counted paths in `uint8`: with 256 parallel paths the count wrapped to 0 and two nodes looked disconnected. Now `int32`.
- Cycle detection on `mi.integers(1, 10**6)` would allocate 8 GB; it now works in chunks of seeds (identical results).
- Two 3D scenes in `mi.compare` were linked for pan/zoom like planes, mixing windows in different units. They are no longer linked.
- `mi.project` accepted a parameter that `f` does not take, silently; it now raises, like every constructor.
- Lattices of 0/1 integers (Langton's ant) were coloured as levels; they are now drawn as a set.

## 6. Known limits

- **Static exports of 3D scenes** (PNG, video) use the default camera, not the one rotated in the browser.
- **Graphs:** no node labels, and no arrows on directed relations.
- **Speed of non-vectorised paths:**
  - a predicate on arbitrary elements (tuples, sets) costs n² Python calls;
  - the stress layout is O(n³), fine up to about 1500 nodes;
  - samplers are not vectorised over swept parameters (a loop; fine for atlases of 100 columns).
- **Process snapshots** are capped at 400. A process that yields huge states (a 1000² lattice per step) needs memory accordingly.
- **Sections of regions** must leave a planar region. A 1D section, and the (a, b) reading of problem 30, are not done.
- **Not done from §4.5: `html-wasm`, quarto/mdx.**
  - `html-wasm` was not re-checked for the new modes. ffmpeg cannot run in Pyodide, so there the video button would fall back to GIF.
  - quarto/mdx: "phase 3 or later", not done.
- **Phase 4 (`obj.describe()` for agents)** has not been started, as planned.

## 7. Running

```
uv run marimo edit examples/playground.py         # sections 18–24 are new
uv run pytest                                      # ~45 s, 123 tests
uv run python tests/browser/interact.py            # phase 1
uv run python tests/browser/interact2.py           # phase 2 + playground
uv run python tests/browser/interact3.py           # phase 3 (e.g. `interact3.py 04 26`)
uv run python tests/browser/latency.py
```
