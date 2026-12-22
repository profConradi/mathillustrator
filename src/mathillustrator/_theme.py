"""The colours of a notebook, chosen once: ``mi.theme("dark")``.

Colours are assigned to the meaning of a picture (an escape time, a basin, an argument), not to
the function that draws it, so definitions stay free of graphics.
"""

from __future__ import annotations

import contextlib
import contextvars
import warnings
from dataclasses import dataclass, replace

import numpy as np
from PIL import ImageColor

# -- palettes ---------------------------------------------------------------------------

# From one colour to another: escape times, real values, densities.
SEQUENTIAL = {
    "magma": "000004 100b2d 2c115f 51127c 721f81 932b80 b73779 d8456c f1605d fc8961 feb078 fed799 fcfdbf",
    "plasma": "0d0887 3a049a 5c01a6 7e03a8 9c179e b52f8c cc4778 de5f65 ed7953 f89540 fdb42f fbd524 f0f921",
    "cividis": "00224e 003170 2a3f6d 434e6c 575d6d 6a6c71 7d7c78 918b78 a59c74 bcae6c d2c060 e9d34e fee838",
    "gray": "000000 ffffff",
    "paper": "f4f0e8 383b3e",
    "xray": "1d252b fbfcfc",
    "ember": "0b0508 7a1f3d ff9e64 ffe9c7",
    "copper": "0f0f13 8c5a2b e8c39e",
    "algae": "f2f5f1 2f6b5e 08201c",
    "biofilm": "070d0b 163a33 2f6f5a 8fae3c e6e59a fbf8e4",
    "virus": "020308 0b1646 1f3fa8 3d8fe0 9fe0f5 f4fdff",
    "petri": "f3e6c4 e0a458 b3402f 5a1320 1e0710",
    "mould": "f7f4ea e2dcb4 a9b573 5f8f7c 35607a 1b2b3f",
    "alien": "050208 2a1142 55308a 1f8a70 7cff6b f0ffe0",
}

# The first colour is also the last: arguments and angles. The second entry is the colour of an empty
# pixel in a density, where the two ends of the cycle would otherwise look the same.
CYCLIC = {
    "twilight": ("e2d9e2 b3c6ce 7ba1c2 6276ba 5e43a5 4e186f 2f1436 581647 8e2c50 b25652 c6896c d4bcac e2d9e2", None),
    "circuit": ("06173a 083563 106592 359cb9 8bd0d3 f8f5e5 fcd38c f29c4c d3602b 923727 432135 06173a",
                "04060c"),
    "phosphor": ("02231c 05442f 0c6d3e 28984a 6ac154 bae171 f1f2a3 d9d970 8db460 458555 19513d 02231c",
                 "020a08"),
    "ink": ("2c3e50 3a667a 5a929a 9abab1 d3ceba d9a27b bf6952 904444 5f384d 3e385a 313a58 2c3e50",
            "f4f1e8"),
    "plasma-cycle": ("320752 650e73 9c216d cb4452 ec7134 fcab32 f8e06f ddaf8b ab7996 794d91 512371 320752",
                     "0a0708"),
    "duotone": ("0b2545 055587 008bbd 4fbad0 bde4e6 faecf0 eeafd0 d969a9 ad328a 731d6f 3c1958 0b2545",
                "070510"),
    "garnet": ("3a0b17 6b131e a22522 d45129 f29855 f8f5e5 b1d9cf 5daba9 2b7a80 194d5a 272138 3a0b17",
               None),
    "moss": ("06291e 0b4c2e 1d733c 4f9847 9dba5a f8f5e5 e5cd7b bf9851 8c6060 693965 352745 06291e",
             None),
    "iridescent": ("08140f 123b3a 1f6b63 4f9e6a b6c95a f4eec0 e9b7a6 c27a9e 7d5a9e 3f4a86 1a2748 08140f",
                   "030605"),
    "capsid": ("0b0a1f 1d2b6b 2f6fd1 58c7e8 c6f2e4 f7fbe9 f5b6d8 e0569f 9b2a8a 561d6b 251442 0b0a1f",
               "030309"),
    "colonies": ("efe3c2 e2b877 cf8445 b4533a 933d5c 6c3a78 3f4c8a 2f6f86 3f8f7a 7fae6a c4cf8f efe3c2",
                 "f3ecd9"),
    "mycelium": ("0e0a07 3a2415 7a4a24 b8823f dcc08a f4ecd6 bfc9a4 86a08a 5d7383 4d4a66 2a2230 0e0a07",
                 "090705"),
    "xeno": ("07030d 3a0a4a 8a137a e0408f f7a8c4 f2ffe6 9cff6e 2fd49a 138a8f 0f4a78 1a1a4a 07030d",
             "030105"),
}

# Two sides that meet at zero, in the middle.
DIVERGING = {
    "blue-orange": "08306b 2b7bba a6cee3 f7f7f7 fdbf6f e66101 7f3b08",
    "fire-ice": "ffe9c7 ff9e64 7a1f3d 0b0508 1f3fa8 3d8fe0 9fe0f5",
}

# Separate colours: basins, categories.
CATEGORICAL = {
    "tableau": "4e79a7 f28e2b e15759 76b7b2 59a14f edc948 b07aa1 ff9da7 9c755f bab0ac 86bcb6 d37295",
    "okabe-ito": "0072b2 e69f00 009e73 cc79a7 56b4e9 d55e00 f0e442 999999",
    "grays": "333333 bbbbbb 777777 dddddd 555555 999999",
    "agar": "3d8fe0 b3402f 8fae3c 9b2a8a e0a458 2f6f5a d86aa9 35607a e6e59a 7a1f3d",
}

ROLES = ("escape", "basins", "values", "signed", "phase", "density", "undecided", "line")


def lut(anchors, n: int = 256) -> np.ndarray:
    """(n, 3) bytes interpolated between evenly spaced colours, or between (position, colour) pairs."""
    if isinstance(anchors[0][0], (int, float)) and len(anchors[0]) == 2:
        pos, rgb = np.array([a[0] for a in anchors]), np.array([a[1] for a in anchors], float)
    else:
        rgb = np.array(anchors, float)
        pos = np.linspace(0, 1, len(rgb))
    t = np.linspace(0, 1, n)
    return np.stack([np.interp(t, pos, rgb[:, k]) for k in range(3)], -1).astype(np.uint8)


INFERNO = lut([(0, (0, 0, 4)), (0.13, (31, 12, 72)), (0.25, (85, 15, 109)), (0.38, (136, 34, 106)),
               (0.5, (186, 54, 85)), (0.63, (227, 89, 51)), (0.75, (249, 140, 10)), (0.88, (249, 201, 50)),
               (1, (252, 255, 164))])
VIRIDIS = lut([(0, (68, 1, 84)), (0.25, (59, 82, 139)), (0.5, (33, 145, 140)), (0.75, (94, 201, 98)),
               (1, (253, 231, 37))])
# Sharp at zero: negative = stable (brown -> yellow), positive = chaotic (black -> blue).
NEG = lut([(0, (45, 22, 0)), (0.55, (170, 105, 15)), (1, (255, 232, 110))])
POS = lut([(0, (8, 10, 28)), (0.5, (30, 60, 140)), (1, (120, 185, 255))])


def _words(s: str) -> np.ndarray:
    return np.array([[int(w[i:i + 2], 16) for i in (0, 2, 4)] for w in s.split()], np.uint8)


@dataclass(frozen=True)
class Theme:
    """Colours ready to use. ``None`` means the library's own formula or ink."""

    name: str = "default"
    changed: tuple = ()  # ((role, how it was given), ...)
    escape: np.ndarray = None
    basins: np.ndarray = None
    values: np.ndarray = None
    signed: tuple = None  # (negative side, from -max to 0; positive side, from 0 to max)
    phase: np.ndarray | None = None
    density: tuple | None = None  # (palette, colour of an empty pixel)
    undecided: tuple = None  # (flat colour, shade of small states, shade of large states)
    line: np.ndarray | None = None

    def __fingerprint__(self):
        return [self.escape, self.basins, self.values, self.signed, self.phase, self.density, self.undecided, self.line]

    def text(self) -> str:
        """For describe(): the theme's name and the roles given by hand."""
        roles = ", ".join(f"{r}={how}" for r, how in self.changed)
        return self.name + (f" ({roles})" if roles else "")


# -- reading a role's value -------------------------------------------------------------


def _colour(role: str, c) -> tuple[int, int, int]:
    try:
        if isinstance(c, str):
            return ImageColor.getrgb(c)[:3]
        r = [float(v) for v in c]
        if len(r) == 3 and all(0 <= v <= 1 for v in r):
            return tuple(round(255 * v) for v in r)
    except (TypeError, ValueError):
        pass
    raise ValueError(f"mi.theme: {role}: {c!r} is not a colour; write '#1b9e77', a CSS name, or three numbers in [0, 1]")


def _list(role: str, v, least: int) -> np.ndarray:
    cols = [_colour(role, c) for c in v]
    if len(cols) < least:
        raise ValueError(f"mi.theme: {role} needs at least {least} colour{'s' if least > 1 else ''}")
    return np.array(cols, np.uint8)


def names(kind: str) -> list[str]:
    """Names of the palettes of one kind (the reverse of each one is ``name_r``)."""
    return {"sequential": ["inferno", "viridis", *SEQUENTIAL], "cyclic": list(CYCLIC),
            "diverging": list(DIVERGING), "categorical": list(CATEGORICAL)}[kind]


def _named(role: str, name: str, kinds: tuple[str, ...]) -> tuple[str, np.ndarray]:
    """(kind, colours) of a palette."""
    base, back = (name[:-2], -1) if name.endswith("_r") else (name, 1)
    for kind in kinds:
        if base in names(kind):
            if kind == "sequential" and base in ("inferno", "viridis"):
                c = {"inferno": INFERNO, "viridis": VIRIDIS}[base]
            else:
                v = {"sequential": SEQUENTIAL, "cyclic": CYCLIC, "diverging": DIVERGING, "categorical": CATEGORICAL}[kind][base]
                c = _words(v[0] if kind == "cyclic" else v)
            return kind, c[::back]
    known = "; ".join(f"{k}: {', '.join(names(k))}" for k in kinds)
    raise ValueError(f"mi.theme: no palette {name!r} for {role}. Available — {known}")


def _read(role: str, v):
    """The value given for a role -> what Theme stores."""
    text = isinstance(v, str)
    if role in ("escape", "values"):
        return lut(_named(role, v, ("sequential", "cyclic"))[1] if text else _list(role, v, 2))
    if role == "density":
        c = _named(role, v, ("sequential", "cyclic"))[1] if text else _list(role, v, 2)
        bg = CYCLIC.get(v.removesuffix("_r"), (None, None))[1] if text else None
        return lut(c), (_words(bg)[0] if bg else c[0])
    if role == "basins":
        if not text:
            return _list(role, v, 1)
        kind, c = _named(role, v, ("categorical", "sequential", "cyclic"))
        return c if kind == "categorical" else lut(c)[np.linspace(20, 235, 8).astype(int)]
    if role == "signed":
        two = lut(_named(role, v, ("diverging", "sequential"))[1] if text else _list(role, v, 3), 511)
        return two[:256], two[255:]
    if role == "phase":
        if text:
            kind, c = _named(role, v, ("cyclic", "sequential"))
            closed = kind == "cyclic"
        else:
            c = _list(role, v, 2)
            closed = bool((c[0] == c[-1]).all())
        if not closed:
            warnings.warn(f"mi.theme: the colours of phase ({v if text else 'your list'}) are not cyclic: the picture "
                          "will show a jump where the argument passes from 2π to 0. End the list with its first "
                          f"colour, or use one of: {', '.join(CYCLIC)}", stacklevel=4)
        return lut(c, 1024)
    if role == "undecided":
        c = np.array(_colour(role, v), np.uint8)
        return c, c, np.array((24,) * 3 if c.mean() > 128 else (235,) * 3, np.uint8)
    c = np.array([_colour(role, v)], np.uint8) if text or np.ndim(v) == 1 and not isinstance(v[0], str) else _list(role, v, 1)
    return c  # line: the main colour, then a second one


DEFAULT = Theme(escape=INFERNO, basins=_words(CATEGORICAL["tableau"]), values=VIRIDIS, signed=(NEG, POS),
                undecided=(np.array((24, 24, 28), np.uint8), np.array((24,) * 3, np.uint8), np.array((235,) * 3, np.uint8)))

THEMES = {
    "default": {},
    "dark": dict(escape="ember", basins="agar", values="virus", signed="fire-ice", phase="circuit", density="ember",
                 undecided="#0b0508", line=["#1f3fa8", "#b3402f"]),
    "print": dict(escape="gray_r", basins="grays", values="gray", signed="gray", phase=["#222222", "#eeeeee", "#222222"],
                  density="gray_r", undecided="#ffffff", line=["#000000", "#777777"]),
    "colorblind": dict(escape="cividis", basins="okabe-ito", values="cividis", signed="blue-orange", phase="twilight",
                       line=["#0072b2", "#d55e00"]),
}


# -- the current theme ------------------------------------------------------------------

# One theme per marimo session: with `marimo run`, several readers share one process.
# It is kept on the session's registry of cell resources, under this name.
_SLOT = "_mathillustrator_theme"
_outside = DEFAULT  # plain Python, and the setup cell of a notebook imported as a module


def _session():
    try:
        from marimo._runtime.context import get_context

        return get_context().cell_lifecycle_registry  # shared by the kernel and its threads
    except Exception:
        return None


_USING: contextvars.ContextVar[Theme | None] = contextvars.ContextVar("mi_theme", default=None)


@contextlib.contextmanager
def using(theme: Theme):
    """Draw with this theme, for work in a plain thread: it has no marimo session to ask."""
    token = _USING.set(theme)
    try:
        yield
    finally:
        _USING.reset(token)


def current() -> Theme:
    if (t := _USING.get()) is not None:
        return t
    s = _session()
    return _outside if s is None else getattr(s, _SLOT, _outside)


def _forget_on_rerun(session) -> None:
    """The theme lasts as long as the cell that sets it: without this, deleting the line would change nothing."""
    try:
        from marimo._runtime.cell_lifecycle_item import CellLifecycleItem

        class Reset(CellLifecycleItem):
            def create(self, context) -> None:
                del context

            def dispose(self, context, deletion: bool) -> bool:
                del context, deletion
                session.__dict__.pop(_SLOT, None)
                return True

        session.add(Reset())
    except Exception:
        pass


def theme(name: str = "default", /, *, escape=None, basins=None, values=None, signed=None, phase=None, density=None,
          undecided=None, line=None) -> None:
    """Choose the colours of the whole notebook, once. Call it in the setup cell, after the imports::

        mi.theme("dark")
        mi.theme(escape="magma", phase="circuit")
        mi.theme("dark", basins=["#1b9e77", "#d95f02", "#7570b3"])

    Themes: ``default``, ``dark``, ``print`` (shades of grey), ``colorblind``. Each call starts again from the named
    theme. Colours are given to what a picture means:

    - ``escape``: escape times;
    - ``basins``: basins, attractors, categories (a list of separate colours);
    - ``values``: real values;
    - ``signed``: real values of both signs (zero is the middle colour);
    - ``phase``: the argument of a complex number (the colours should form a cycle);
    - ``density``: densities of points;
    - ``undecided``: points that neither escape nor converge (one colour);
    - ``line``: curves and sets (one colour, or two for pictures with two families of curves).

    A role takes the name of a palette or a list of colours (``"#1b9e77"``, ``"navy"``, or three numbers in [0, 1]),
    interpolated where needed. Add ``_r`` to a name to reverse it.

    - Sequential palettes: ``inferno``, ``viridis``, ``magma``, ``plasma``, ``cividis``, ``gray``, ``paper``, ``xray``,
      ``ember``, ``copper``, ``algae``, ``biofilm``, ``virus``, ``petri``, ``mould``, ``alien``.
    - Cyclic palettes: ``twilight``, ``circuit``, ``phosphor``, ``ink``, ``plasma-cycle``, ``duotone``, ``garnet``,
      ``moss``, ``iridescent``, ``capsid``, ``colonies``, ``mycelium``, ``xeno``.
    - Diverging palettes: ``blue-orange``, ``fire-ice``.
    - Separate colours: ``tableau``, ``okabe-ito``, ``grays``, ``agar``.
    """
    global _outside
    if name not in THEMES:
        raise ValueError(f"mi.theme: no theme {name!r}. Available: {', '.join(THEMES)}")
    given = {r: v for r, v in zip(ROLES, (escape, basins, values, signed, phase, density, undecided, line)) if v is not None}
    roles = {r: _read(r, v) for r, v in {**THEMES[name], **given}.items()}
    changed = tuple((r, v if isinstance(v, str) else "custom colours") for r, v in given.items())
    new = replace(DEFAULT, name=name, changed=changed, **roles)
    s = _session()
    if s is None:
        _outside = new
    else:
        setattr(s, _SLOT, new)
        _forget_on_rerun(s)
