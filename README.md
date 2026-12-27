# MathIllustrator

[![test](https://github.com/profConradi/mathillustrator/actions/workflows/test.yml/badge.svg)](https://github.com/profConradi/mathillustrator/actions/workflows/test.yml)
[![docs](https://github.com/profConradi/mathillustrator/actions/workflows/docs.yml/badge.svg)](https://profconradi.github.io/mathillustrator/)

Explore mathematics in [marimo](https://marimo.io) by writing only the definition of an object. The library chooses the picture, turns parameters into controls and keeps the picture responsive.

```python
import mathillustrator as mi

c = mi.param(-0.75 + 0.1j)
mi.map(lambda z, c: (z**3 - 1) / (z**2 + c), c=c, on=mi.plane(-2, 2))
mi.iterate(lambda z, c: z**2 + c, c=c, on=mi.plane(-1.6, 1.6))
```

![Domain colouring of a rational function and a filled Julia set](https://profconradi.github.io/mathillustrator/img/hero.png)

**[Documentation](https://profconradi.github.io/mathillustrator/)** — the pages are live notebooks that run in the browser (WebAssembly).

- [Course](https://profconradi.github.io/mathillustrator/course.html): nine lessons with exercises, checked as you write.
- [Gallery](https://profconradi.github.io/mathillustrator/gallery.html): 30 problems, each in at most five lines.
- [Reference](https://profconradi.github.io/mathillustrator/reference.html)

Parameters are controls, and complex ones can be dragged on the picture. Here are the basins of Newton's method for a polynomial whose roots are a point set; one of the roots is moving:

```python
roots = mi.points([1, -0.5 + 0.8j, -0.5 - 0.8j, 0.4j])

def newton(z, roots):
    p = np.poly(roots)
    return z - np.polyval(p, z) / np.polyval(np.polyder(p), z)

mi.iterate(newton, roots=roots, on=mi.plane(-2, 2))
```

<img src="https://raw.githubusercontent.com/profConradi/mathillustrator/main/docs/assets/newton.gif" width="360" alt="Newton basins changing while a root moves">

## Install

```
pip install mathillustrator      # or: uv add mathillustrator
```

Python 3.11 or later. To write definitions as SymPy formulas, install `mathillustrator[sympy]`. To try it without installing anything, open the [documentation](https://profconradi.github.io/mathillustrator/): its pages run in the browser.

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

`mi.map`, `mi.region`, `mi.iterate` and `mi.relation` also accept a [SymPy](https://www.sympy.org) formula. A control goes straight into it, the picture shows it, and SymPy can compute derivatives for you:

```python
z = sp.Symbol("z")
c = mi.param(-0.75 + 0.1j)
mi.iterate(z**2 + c, on=mi.plane(-2, 2))     # the Julia set of z ↦ z² + c
```

`mi.theme("dark")`, written once in the setup cell, chooses the colours of the whole notebook ([palettes](https://profconradi.github.io/mathillustrator/colours.html)).

`obj.describe()` gives a text description of what an object shows, written for an AI agent working in the notebook.

## Support

MathIllustrator relies on some marimo internals, such as cell lifecycles and the execution context. Because of this, each release supports a single minor version of marimo:

- this release supports marimo 0.26.x;
- a new marimo minor release is supported once it has been tested.

## Contributing

Contributions are welcome: new examples, problems for the gallery, bug reports. See [CONTRIBUTING.md](https://github.com/profConradi/mathillustrator/blob/main/CONTRIBUTING.md).

## License

Apache-2.0
