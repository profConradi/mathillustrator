# MathIllustrator

Explore mathematics in [marimo](https://marimo.io) by writing only the definition of an object. The library chooses the picture, turns parameters into controls and keeps the picture responsive.

```python
import mathillustrator as mi

c = mi.param(-0.75 + 0.1j)
mi.map(lambda z, c: (z**3 - 1) / (z**2 + c), c=c, on=mi.plane(-2, 2))
mi.iterate(lambda z, c: z**2 + c, c=c, on=mi.plane(-1.6, 1.6))
```

![Domain colouring of a rational function and a filled Julia set](https://profconradi.github.io/mathillustrator/img/hero.png)

**[Documentation](https://profconradi.github.io/mathillustrator/)** — the pages are live notebooks that run in the browser (WebAssembly).

- [Gallery](https://profconradi.github.io/mathillustrator/gallery.html): 30 problems, each in at most five lines.
- [Reference](https://profconradi.github.io/mathillustrator/reference.html)

## Install

```
pip install mathillustrator      # or: uv add mathillustrator
```

Python 3.11 or later.

## What it does

Six constructors read a definition in six ways:

| Constructor | Reads the definition as | Draws |
|---|---|---|
| `mi.map` | a function to evaluate | domain colouring, curves, vector fields, surfaces |
| `mi.region` | a predicate, a labelling or a function that vanishes | sets, partitions, implicit curves |
| `mi.iterate` | a map or a field | escape times, basins, orbits, flows |
| `mi.generate` | generators or rules | IFS, Kleinian groups, L-systems, automata |
| `mi.sample` | a random sampler or process | densities, histograms, lattices |
| `mi.relation` | a relation | chord diagrams and graphs |

Operators combine objects:

- `mi.atlas`: an invariant over parameter space;
- `mi.contact_sheet`, `mi.compare`, `mi.overlay`, `mi.section`, `mi.project`, `mi.animate`.

`obj.describe()` gives a text description of what an object shows, written for an AI agent working in the notebook.

## Support

MathIllustrator relies on some marimo internals, such as cell lifecycles and the execution context. Because of this, each release supports a single minor version of marimo:

- this release supports marimo 0.26.x;
- a new marimo minor release is supported once it has been tested.

## License

Apache-2.0
