# Contributing

Thank you for your interest. Examples, gallery problems, bug reports and ideas are all welcome. Open an issue first for anything larger than a fix, so that we can agree on the design before code is written.

## The one rule

**A user writes only the definition of the mathematical object; the library does the rest.**

- **Examples stay short.** Every problem in the [gallery](https://profconradi.github.io/mathillustrator/gallery.html) uses at most five lines of the library (`battery/`). Imports and the mathematical functions the user would write anyway do not count.
- **No special cases.** If something cannot be expressed in a few lines, do not add a special case for it. Open an issue that describes the problem; it usually points to a missing generic feature. `start=` in `mi.iterate` came from a figure in a paper on square roots of matrices. The place where a problem pushes against the design is recorded in [`design/ABSTRACTION_BREAKS.md`](design/ABSTRACTION_BREAKS.md).
- **No plotting or layout code in examples:** no matplotlib, no `mo.ui`, no layout. A picture that needs them is a request for the library.

The design and its history are in [`design/`](design/). [`design/SPEC.md`](design/SPEC.md) is the specification and the test battery.

## Setting up

```
git clone https://github.com/profConradi/mathillustrator
cd mathillustrator
uv sync
uv run marimo edit examples/playground.py
```

## Tests

```
MATHILLUSTRATOR_DISK_CACHE=0 uv run pytest          # about a minute
uv run marimo check battery docs/pages examples course
```

**Browser tests**, for changes to the viewer or the controls. They need Google Chrome:

```
uv run python tests/browser/interact.py
uv run python tests/browser/interact2.py
uv run python tests/browser/interact3.py
```

**Documentation**, see [`docs/README.md`](docs/README.md):

```
uv run python docs/build.py --serve
uv run python tests/browser/site.py
```

CI runs pytest on Python 3.11 and 3.13, and builds and checks the documentation site.

## Pull requests

- Keep each pull request to one change, with a test.
- New behaviour needs a docstring, since the reference is generated from the docstrings. Add a line to `CHANGELOG.md`, under "Unreleased".
- Code, docstrings and documentation are in English. Write short, precise sentences.
- **New gallery problems:** propose them in an issue first. The 30 problems of the specification are fixed, and new ones are numbered after them. A problem is a notebook in `battery/`, with its library lines in a cell marked `# battery`.
