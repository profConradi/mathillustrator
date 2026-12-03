# Phase 1 — core: status and review notes

Date: 2026-12-02. marimo 0.26.0, anywidget 0.11.0, NumPy 2.5.5. Numba is optional and is not used yet.

## 1. Result

All six phase-1 problems pass. The checks are:
- `tests/test_battery.py`: line count, no plotting or UI code, headless run, rendering.
- `tests/browser/interact.py`: real interaction in headless Chrome against `marimo run`, 21 out of 21 checks.

| # | Notebook | Library lines | Verified in the browser |
|---|---|---|---|
| 1 | `battery/01_domain_colouring.py` | 2 | zoom re-renders; dragging `c` *on the picture* re-runs the cell and the pad follows |
| 3 | `battery/03_van_der_pol.py` | 4 | clicking the period-vs-μ curve sets the `mu` control and redraws the flow |
| 10 | `battery/10_newton_basins.py` | 2 | dragging a root re-renders the basins live; the viewer survives the re-runs |
| 11 | `battery/11_bifurcation.py` | 3 | clicking the diagram sets `r` and shows the cobweb |
| 12 | `battery/12_markus_lyapunov.py` | 3 | the atlas refines to full resolution; editing the sequence recomputes it |
| 29 | `battery/29_julia_path.py` | 3 | 60 frames stream into the player (no video export yet) |

Unit tests in `tests/test_core.py` check known values:
- Van der Pol period at μ = 1 is 6.663.
- Logistic map: period 1, 2, 4 at r = 2.8, 3.2, 3.5; 2-cycle {0.513, 0.799}; Lyapunov exponent at r = 4 is ln 2.
- Newton basins converge to the right roots.
- Moving the swept parameter of an atlas does not recompute it.

## 2. Measurements (browser, 440² plot)

| Path | Time |
|---|---|
| drag `c` on the picture → re-rendered (problem 1) | **36 ms** median |
| drag a root → re-rendered basins (problem 10) | **52 ms** median |
| Newton basins, 4 roots, compute + PNG (Python) | 41 ms |
| Lyapunov atlas 440² (240 000 orbits × 800 steps) | 1.1 s, shown progressively (0.25 → 0.5 → 1) |
| Mandelbrot atlas of the Julia family, 440² | 0.05 s |

The 100 ms target of SPEC §4.3 is met.

## 3. API as built

```python
c = mi.param(-0.75 + 0.1j)          # real (lo, hi) · integer=True · complex · array of complex · str · choices=
mi.map(f, on=mi.plane(...) | mi.interval(...), **params)
mi.iterate(T, on=..., seeds=..., steps=..., flow=..., dt=..., **params)   # T can be a mi.map field → flow
mi.atlas(obj, invariant, over="mu" | {"a": (lo, hi), "b": (lo, hi)} | {"c": mi.plane(...)})
mi.animate(obj, "c", path)          # path: t -> value, (lo, hi), or a list of values
mi.period · mi.lyapunov · mi.attractor · mi.escape_time      # generic invariants; configure with mi.period(transient=...)
obj.data() · obj.render() · obj.at(c=...) · mi.controls(obj) · mi.static(obj)
```

How a definition is read:
- Positional arguments that are not passed as parameters are the state or the coordinates.
- On a plane, one variable is complex `z`; two variables are `x, y`.
- On an interval, one variable is `t`, and the output decides the picture: a real value gives a graph, a complex value or a pair gives a curve.
- `mi.iterate` picks its default rendering from the same signature:
  - on a plane with no seeds: the *fate* of every point (smooth escape time, plus the basin of the attractor reached);
  - with seeds: orbits;
  - in 1D: a cobweb;
  - for a flow: streamlines plus trajectories.

## 4. Decisions to review with Simone

1. **Reserved argument names `n` (maps) and `t` (flows).** If the definition declares one and it is not passed as a parameter, it receives the step index or the time. This makes non-autonomous systems (problem 12, Duffing) need no extra syntax. It is the only "magic" in the API.
2. **Two parameter kinds were pulled forward from phase 2**, because phase-1 problems need them:
   - an array of complex numbers becomes draggable points (problem 10);
   - a string becomes a text field (problem 12).

   Real vectors and matrices still raise `NotImplementedError`.
3. **Complex parameters are drawn as draggable handles on every planar view of the object**, in addition to the pad. This is right for problem 10 (the roots live in the z-plane). It is debatable for problem 1, where `c` is a coefficient and not a point of the z-plane. `mi.param(..., overlay=False)` could switch it off.
4. **An object shows its own controls** next to the picture. `mi.controls(obj)` also exists (sidebar, layout only), but it duplicates them.
5. **The atlas displays two panels**: the map, and the object at the selected parameter. If the swept parameter is a `mi.param`, a click writes into it from JavaScript, so every cell that uses it follows (§1.3 of PHASE0).
6. **Viewers are kept alive across re-runs** of their cell (`_display.py:_keep_across_reruns`). By default marimo closes every widget comm a cell opened when the cell re-runs. A dragged picture would then die after the first move: this was observed, not inferred. marimo's own lifecycle API lets an item survive re-runs (`dispose` returning False); the viewer's comm is still closed when the cell is deleted. This relies on marimo internals. If they change, the code falls back to recreating the viewer, which is correct but makes drags on the picture choppy. It is worth asking the marimo team for a supported way.

No abstraction break was needed: no problem required a special case (see `ABSTRACTION_BREAKS.md`).

## 5. Known limits

- The colour scheme of each rendering is chosen automatically and cannot yet be overridden. `obj.render()` gives the raw layers.
- No numba path yet. The pure-NumPy speed is enough for the battery.
- `mo.persistent_cache` is not used yet; there is only an in-process LRU keyed by content hashes (`_fingerprint.py`). Atlases are recomputed after a kernel restart.
- No video export (phase 3). The animation player only plays the frames.
- WASM is not tested for the library yet. `mi` will need to be micropip-installable; see PHASE0 §2.6.

## 6. Running

```
uv run marimo edit examples/playground.py         # notebook to try things in
uv run marimo edit battery/03_van_der_pol.py
uv run pytest                                      # core + battery + examples (~50 s)
uv run python tests/browser/interact.py            # browser checks (needs Chrome)
uv run python tests/browser/latency.py             # drag latency
```

Environment note for this Mac: the Desktop is iCloud-synced, and the files in the venv intermittently get the macOS "hidden" flag. Python 3.13 then ignores the editable-install `.pth`. The venv therefore lives in `venv.nosync/` (with `.venv` as a symlink), and its `site-packages/sitecustomize.py` adds `src/` to the path. If you recreate the venv and `import mathillustrator` fails, that is the cause.
