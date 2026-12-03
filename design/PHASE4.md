# Phase 4: agent-friendly objects

Date: 2026-12-03. Version 0.4.0.

## 1. What was built

Every object answers `obj.describe()`. This covers the modes, `atlas`, `contact_sheet`, `compare`, `overlay`, `project`, `section` and `animate`. The result is a `mi.Description`:

- **a `str`**: compact, indented `key: value` lines, which read well in a prompt. In a marimo cell it is shown as preformatted text;
- **`.facts`**: the same content as plain Python data, to be used from code;
- **`.json()`**: the same as JSON; complex numbers become strings such as `"-0.75+0.1j"`.

The format was chosen for an agent (decision 1 of the review). The text is what an agent reads best. The data is there so that an agent working in code mode does not have to parse the text.

A description says:

| Section | Content |
|---|---|
| `object`, `definition` | the constructor, and the definition as written: the text of the lambda, extracted from the call even when the call has several lambdas, or the source of a `def`, cut at 15 lines |
| `variables`, `domain`, `parameters` | the current values, and for each control its kind and range |
| `drawn as` | the kind of picture the library chose (domain colouring, fate, cobweb, cycles, chords, ...) |
| `summary` | statistics at the current parameters, by mode (below) |
| `invariants that apply` | the next explorations within reach (`mi.period`, `mi.area`, `mi.spectrum`, ...) |

Summaries by mode:

- **map:**
  - complex output: zeros and poles, found from the winding of the argument around the cells;
  - vector field: equilibria of index +1 / −1;
  - real output: range and roots;
  - curve: bounding box, length, closed or not;
  - surface: bounding box.
- **iterate:**
  - fate of the plane: the attractors with the fraction of their basins, the escaping fraction, and what stays bounded without converging;
  - orbits: period and Lyapunov exponent per seed, or their distribution when there are more than 3 seeds;
  - integers: the cycles with how many integers reach each, and the longest transient.
- **region:** area, components, bounding box, whether the set touches the border; for partitions, the cells; for level functions, the components of the curve; for sets of integers, the members.
- **generate:**
  - L-system: word length and segments;
  - cellular automaton: density, and whether it becomes periodic;
  - IFS: number of generators, number of points, estimated box-counting dimension;
  - groups: the images.
- **sample:**
  - histogram: mean, sd, quantiles;
  - points: mean, spread, central box, fraction on the real axis;
  - lattice: filling, components, largest cluster;
  - process: the steps done.
- **relation:** elements, pairs, degrees, components, diameter, and the extremes of the spectrum.
- **atlas:** it always reports the marker and the value there, and it describes the object at the marker. Beyond that it depends on the invariant:
  - piecewise constant curve: the intervals where it is constant (for example period 1 | 2 | 4 with the doubling at r = 3.00);
  - other curves: the jumps (more than 5 % of the range in one column) and the sign changes;
  - set-valued: a profile at 5 parameter values, plus the regimes of "how many values" (logistic map: 1, 2, 4, 8, many, the window of period 3 at r ≈ 3.83, many);
  - random object: mean ± sd and the jumps of the mean (percolation: a jump at p ≈ 0.59);
  - 2D: values and their area fractions, or the fraction > 0.
- **Composites:** they describe their parts. An object that has already been described is not repeated; it appears as `same as: described above`.

Decision 2 of the review: pan and zoom in the browser are not described, only the home window. This is left for the future.

## 2. Verified

- **The whole battery:** every displayed object of all 30 notebooks describes itself without errors, with no `unavailable` and valid JSON. This now runs inside `tests/test_battery.py`.
- **`tests/test_phase4.py`** (13 tests) checks descriptions against known results:
  - the zeros of (z³ − 1)/(z² + c) are the cube roots of unity, and its poles are ±√(−c);
  - x'' = x − x³ has a saddle at 0 and centres at ±1;
  - the Newton basins find the three roots;
  - the regimes of the logistic map, with the doubling at r = 3;
  - Collatz: 97 has a transient of 74 steps, checked by iterating T by hand;
  - two discs have area 2π/4 and 2 components;
  - S₄ has 24 elements and one component;
  - a Gaussian sampler has mean 0 and sd 1;
  - a description follows `obj.at(...)`;
  - a composite does not repeat an object;
  - the lambda's text is extracted correctly when a line has two lambdas;
  - a broken statistic answers `unavailable` instead of raising.
- **The tests found one real error while I was writing them:** zeros and poles, and the index of equilibria, came out swapped. Row 0 of a picture grid is the top, so the cells were walked clockwise. It is fixed.
- **Playground:** section 25 is new. The description shows in marimo as text; I checked this with `marimo export html`.
- **Totals: 136 pytest tests pass in 57 s.** The battery test takes about 12 s longer because it also describes each object.

## 3. Costs

`describe()` computes its statistics at modest resolutions (planes at 128², 2001 points on intervals). For atlases it uses the same grid as the display, so after the first display it is a cache hit. Most descriptions take less than 0.1 s. The slowest, before anything is displayed, are:

| Notebook | Time | Why |
|---|---|---|
| 30_composition | 7.7 s | two atlases of a region |
| 17_riley_slice | 4.7 s | discreteness on the complex plane |
| 05_elliptic_components | 3.9 s | components over (a, b) |

## 4. To review

1. **The vocabulary of the keys** (for example `"drawn as"`, `"invariants that apply"`). It is in English, like the code, and is meant to be read by an agent rather than used as a stable schema. If you want to build on `.facts` from code, it would be worth fixing the names now.
2. **The `same as: described above` rule** identifies an object by its definition, parameter values and domain. Two calls with the same values are therefore described once.
3. **What the agent cannot see:**
   - pan and zoom (by decision);
   - the camera rotated in 3D;
   - the frame currently shown by an animation: the description gives the path and the first and middle values.
4. **Not done:** a description attached automatically to every output, so that an agent can read it without calling `describe()`. It could go in the HTML of the widget as hidden text, or in an `aria-label`. If your test with an agent shows that calling `describe()` is a burden, this is the next step.

## 5. Running

```
uv run pytest                                # 136 tests, ~57 s
uv run marimo edit examples/playground.py    # section 25
```
