"""Intermediate forms (SPEC 4.2): raster and vector geometry, plus their wire format.

``obj.render()`` returns a :class:`Layers`; nothing here depends on a GUI.
"""

from __future__ import annotations

import io
from dataclasses import dataclass, field

import numpy as np


@dataclass
class Raster:
    rgba: np.ndarray  # (h, w, 4) uint8, row 0 at the top
    extent: tuple[float, float, float, float]  # x0, x1, y0, y1
    smooth: bool = True  # False: crisp pixels (cells of an automaton)
    paper: bool = False  # drawn on white paper: an overlay may see through the white


@dataclass
class Lines:
    """Polylines in world coordinates, separated by NaN rows."""

    xy: np.ndarray  # (n, 2) float
    color: str = "#333333"
    colors: np.ndarray | None = None  # (n_polylines, 4) uint8, overrides color
    width: float = 1.2
    alpha: float = 1.0
    fill: np.ndarray | None = None  # (n_polylines, 4) uint8: fill each polyline as a polygon

    @staticmethod
    def join(polylines: list[np.ndarray], **kw) -> Lines:
        parts = []
        d = np.shape(polylines[0])[-1] if len(polylines) else 2
        for p in polylines:
            parts.append(np.asarray(p, float).reshape(-1, d))
            parts.append(np.full((1, d), np.nan))
        xy = np.concatenate(parts) if parts else np.zeros((0, d))
        return Lines(xy, **kw)


@dataclass
class Points:
    xy: np.ndarray  # (n, 2)
    color: str = "#222222"
    colors: np.ndarray | None = None  # (n, 4) uint8
    size: float = 1.5
    alpha: float = 1.0


@dataclass
class Texts:
    """Short labels centred on points, on a small white plate; their size is in pixels, at any zoom."""

    xy: np.ndarray  # (n, 2)
    text: list[str]
    color: str = "#111111"
    size: float = 11.0


@dataclass
class Layers:
    extent: tuple[float, float, float, float]
    layers: list = field(default_factory=list)
    aspect: str = "equal"  # "equal" for planes, "auto" for graphs
    xlabel: str = ""
    ylabel: str = ""
    zoom: str = "xy"  # "xy" or "x" (y follows the data)
    title: str = ""
    ydown: bool = False  # y grows downwards (e.g. generations of an automaton)
    space: dict | None = None  # 3D scene: vector layers hold (n, 3) points; {"center": [...], "radius": r}

    def rasters(self) -> list[Raster]:
        return [layer for layer in self.layers if isinstance(layer, Raster)]

    def to_wire(self, fmt: str = "png") -> tuple[dict, list[bytes]]:
        blobs: list[bytes] = []

        def add(b: bytes) -> int:
            blobs.append(b)
            return len(blobs) - 1

        out = []
        for layer in self.layers:
            if isinstance(layer, Raster):
                data, mime = encode(layer.rgba, fmt)
                out.append({"type": "raster", "extent": list(map(float, layer.extent)), "blob": add(data), "mime": mime,
                            "smooth": bool(layer.smooth)})
            elif isinstance(layer, Lines):
                d = {"type": "lines", "blob": add(np.asarray(layer.xy, np.float32).tobytes()), "color": layer.color,
                     "width": layer.width, "alpha": layer.alpha, "dim": int(np.shape(layer.xy)[-1])}
                if layer.colors is not None:
                    d["colors"] = add(np.asarray(layer.colors, np.uint8).tobytes())
                if layer.fill is not None:
                    d["fill"] = add(np.asarray(layer.fill, np.uint8).tobytes())
                out.append(d)
            elif isinstance(layer, Points):
                d = {"type": "points", "blob": add(np.asarray(layer.xy, np.float32).tobytes()), "color": layer.color,
                     "size": layer.size, "alpha": layer.alpha, "dim": int(np.shape(layer.xy)[-1])}
                if layer.colors is not None:
                    d["colors"] = add(np.asarray(layer.colors, np.uint8).tobytes())
                out.append(d)
            elif isinstance(layer, Texts):
                out.append({"type": "texts", "blob": add(np.asarray(layer.xy, np.float32).tobytes()),
                            "text": list(layer.text), "color": layer.color, "size": layer.size, "dim": 2})
        spec = {"extent": [float(v) for v in self.extent], "aspect": self.aspect, "xlabel": self.xlabel,
                "ylabel": self.ylabel, "zoom": self.zoom, "title": self.title, "ydown": self.ydown, "layers": out}
        if self.space is not None:
            spec["space"] = {"center": [float(c) for c in self.space["center"]], "radius": float(self.space["radius"]),
                             "az": float(self.space.get("az", AZ)), "el": float(self.space.get("el", EL))}
        return spec, blobs

    def to_png(self, size=None) -> bytes:
        """The whole picture drawn with Pillow (no axes); for static fallbacks (``mo.image``) and exports."""
        from ._raster import to_png

        return to_png(self, size or (440, 440))


AZ, EL = -0.6, 0.45  # default camera of 3D scenes (radians)


def scene(xyz: np.ndarray, robust: float = 99.0) -> dict:
    """Centre and radius of a 3D point cloud (robust to a few far points, e.g. near infinity)."""
    f = xyz[np.all(np.isfinite(xyz), axis=1)]
    if f.size == 0:
        return {"center": [0.0, 0.0, 0.0], "radius": 1.0}
    c = 0.5 * (np.percentile(f, 1, axis=0) + np.percentile(f, 99, axis=0))
    r = float(np.percentile(np.linalg.norm(f - c, axis=1), robust)) * 1.08
    return {"center": [float(v) for v in c], "radius": max(r, 1e-9)}


def camera(xyz: np.ndarray, space: dict, az: float | None = None, el: float | None = None) -> np.ndarray:
    """Orthographic view of 3D points: (n, 3) -> (n, 2) screen coordinates (same rule as the viewer)."""
    az = space.get("az", AZ) if az is None else az
    el = space.get("el", EL) if el is None else el
    p = np.asarray(xyz, float) - np.asarray(space["center"], float)
    ca, sa, ce, se = np.cos(az), np.sin(az), np.cos(el), np.sin(el)
    x = ca * p[:, 0] - sa * p[:, 1]
    d = sa * p[:, 0] + ca * p[:, 1]
    y = ce * p[:, 2] - se * d
    return np.stack([x, y], -1)


def encode(rgba: np.ndarray, fmt: str) -> tuple[bytes, str]:
    from PIL import Image

    buf = io.BytesIO()
    if fmt == "jpeg" and rgba[..., 3].min(initial=255) == 255:  # JPEG has no transparency
        Image.fromarray(np.ascontiguousarray(rgba[..., :3])).save(buf, "JPEG", quality=90)
        return buf.getvalue(), "image/jpeg"
    Image.fromarray(np.ascontiguousarray(rgba)).save(buf, "PNG", compress_level=1)
    return buf.getvalue(), "image/png"
