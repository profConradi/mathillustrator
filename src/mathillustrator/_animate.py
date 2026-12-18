"""``mi.animate``: vary one parameter along an interval or a path.

Frames are computed in the background and streamed to the viewer, which plays
whatever has arrived. ``anim.save("julia.mp4")`` (or the viewer's "video" button)
exports the same frames as a video with ffmpeg, drawn by Pillow from the
intermediate forms -- no Matplotlib.
"""

from __future__ import annotations

from typing import Any, Callable

import numpy as np

from ._domain import Interval
from ._objects import MathObject
from ._params import Param


class Animation:
    """A parameter moving along a path; frames stream into one viewer (made by mi.animate)."""

    mode = "animate"

    def describe(self):
        """A compact text description for agents (``.facts`` holds the same as data)."""
        from ._describe import describe

        return describe(self)

    def __init__(self, obj: MathObject, param: str, path: Any, frames: int = 60, fps: float = 20,
                 quality: float = 1.0):
        if not (hasattr(obj, "params") and hasattr(obj, "at")):
            raise TypeError("mi.animate takes an object with parameters (a mode, a section, a projection, ...)")
        if param not in obj.params:
            raise KeyError(f"{param!r} is not a parameter of {obj!r}")
        self.obj, self.param, self.path = obj, param, path
        self.frames, self.fps, self.quality = int(frames), float(fps), float(quality)
        self._fn = _path_function(path)

    def value(self, i: int) -> Any:
        t = i / self.frames  # closed paths: t in [0, 1)
        v = self._fn(t)
        p = self.obj.params[self.param]
        if isinstance(p, Param) and p.kind == "integer":
            return int(round(float(np.real(v))))
        return v

    def frame(self, i: int) -> MathObject:
        return self.obj.at(**{self.param: self.value(i)})

    def values(self) -> list:
        return [self.value(i) for i in range(self.frames)]

    def controls(self) -> list[Param]:
        return [p for p in self.obj.controls() if p is not self.obj.params[self.param]]

    def render(self, extent=None, size=None, quality=1.0):
        """The first frame (the viewer streams the others)."""
        return self.frame(0).render(extent, size, quality)

    def home(self):
        return self.obj.home()

    def __fingerprint__(self):
        return ("animate", self.obj, self.param, [repr(v) for v in self.values()])

    # -- frames for every output ----------------------------------------------------
    def extent(self):
        """One window for all frames: the union of the homes at the start and half way."""
        homes = [h for h in (self.frame(0).home(), self.frame(self.frames // 2).home()) if h is not None]
        if not homes:
            return None
        a = np.array(homes, float)
        return (a[:, 0].min(), a[:, 1].max(), a[:, 2].min(), a[:, 3].max())

    def render_frame(self, i: int, extent=None, size=None, quality: float | None = None, like=None):
        """Frame i; ``like`` (the first frame's layers) keeps a 3D scene fixed across frames."""
        from ._fingerprint import CACHE, fingerprint
        from ._theme import current

        q = self.quality if quality is None else quality
        layers = CACHE.get(fingerprint("anim-frame", current(), self.frame(i), extent, size, q),
                           lambda: self.frame(i).render(extent, size, q))
        if like is not None and like.space is not None and layers.space is not None:
            import dataclasses

            layers = dataclasses.replace(layers, space=like.space, extent=like.extent)
        return layers

    def save(self, path, size=None, fps=None, progress=None) -> str:
        """Write the animation as a video (.mp4 / .webm with ffmpeg, or .gif)."""
        from ._video import write_video

        from ._display import _exec_context

        size = size or _even(self._size())
        ext = self.extent()
        first = self.render_frame(0, ext, size, 1.0)

        def frames(tick):
            for i in range(self.frames):
                yield (first if i == 0 else self.render_frame(i, ext, size, 1.0, like=first)), size
                tick(i + 1, self.frames)

        if progress is None and _exec_context() is not None:  # run from a cell: a marimo progress bar
            import marimo as mo

            with mo.status.progress_bar(total=self.frames, title="Exporting video") as bar:
                return write_video(frames(lambda i, n: bar.update()), path, fps or self.fps)
        return write_video(frames(progress or (lambda i, n: None)), path, fps or self.fps)

    def video(self, size=None, fps=None, fmt: str = "mp4", progress=None) -> bytes:
        """The video as bytes (for a download, or ``mo.video``)."""
        import os
        import tempfile

        with tempfile.TemporaryDirectory() as d:
            path = self.save(os.path.join(d, f"animation.{fmt}"), size=size, fps=fps, progress=progress)
            with open(path, "rb") as f:
                return f.read()

    def _size(self):
        from ._display import fit_size

        home = self.frame(0).home()
        return fit_size(home) if home is not None else self.frame(0).default_size()

    def _display_(self):
        from ._display import show_animation

        return show_animation(self)

    def __repr__(self) -> str:
        return f"<mi.animate {self.param} over {self.frames} frames of {self.obj!r}>"


def _even(size):
    w, h = size
    return (int(w) // 2 * 2 * 2, int(h) // 2 * 2 * 2)  # twice the screen size, even (yuv420p)


def _path_function(path: Any) -> Callable[[float], Any]:
    if callable(path):
        return path
    if isinstance(path, Interval):
        path = path.extent
    if isinstance(path, (tuple, list)) and len(path) == 2 and all(np.isscalar(p) for p in path):
        a, b = path
        # there and back, so the loop is seamless
        return lambda t: a + (b - a) * (1 - abs(1 - 2 * t))
    pts = np.asarray(path)
    if pts.ndim == 1 and len(pts) >= 2:  # closed polygon through the values
        closed = np.r_[pts, pts[:1]]
        s = np.linspace(0, 1, len(closed))
        if np.iscomplexobj(closed):
            return lambda t: complex(np.interp(t, s, closed.real), np.interp(t, s, closed.imag))
        return lambda t: float(np.interp(t, s, closed))
    raise TypeError("path: a function of t in [0, 1), a (lo, hi) pair, or a sequence of values")


def animate(obj: MathObject, param: str, path: Any, frames: int = 60, fps: float = 20, quality: float = 1.0):
    """Vary ``param`` along ``path``: ``(lo, hi)``, a list of values, or a function t -> value (t in [0, 1))."""
    return Animation(obj, param, path, frames=frames, fps=fps, quality=quality)
