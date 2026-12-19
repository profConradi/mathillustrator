"""Draw an intermediate form (``Layers``) into an RGBA image with Pillow.

Used for video export and static PNGs (SPEC 4.2, layer 4). It mirrors what the
canvas viewer draws -- rasters, polylines (optionally filled), points -- without
axes. Vector layers are drawn at twice the size and downsampled (anti-aliasing).
"""

from __future__ import annotations

import numpy as np

from ._layers import Layers, Lines, Points, Raster, Texts, camera

SS = 2  # supersampling factor for vector layers


def _hex(c: str) -> tuple[int, int, int]:
    c = c.lstrip("#")
    return tuple(int(c[i : i + 2], 16) for i in (0, 2, 4))


def fit_extent(extent, size, aspect: str) -> tuple[float, float, float, float]:
    """Letterbox an extent to the image aspect when the axes have equal scales."""
    x0, x1, y0, y1 = map(float, extent)
    if aspect != "equal":
        return (x0, x1, y0, y1)
    w, h = size
    s = max((x1 - x0) / w, (y1 - y0) / h)
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    return (cx - s * w / 2, cx + s * w / 2, cy - s * h / 2, cy + s * h / 2)


def draw(layers: Layers, size: tuple[int, int], background=(255, 255, 255)) -> np.ndarray:
    """(h, w, 4) uint8 image of the layers in their extent."""
    from PIL import Image, ImageDraw

    w, h = int(size[0]), int(size[1])
    v = fit_extent(layers.extent, (w, h), layers.aspect)
    W, H = w * SS, h * SS

    def X(x):
        return (np.asarray(x, float) - v[0]) / (v[1] - v[0]) * W

    def Y(y):
        y = np.asarray(y, float)
        return ((y - v[2]) if layers.ydown else (v[3] - y)) / (v[3] - v[2]) * H

    img = Image.new("RGBA", (W, H), background + (255,))
    if layers.space is not None:  # 3D scene: the default camera
        import dataclasses

        flat = []
        for L in layers.layers:
            if isinstance(L, (Lines, Points)) and np.shape(L.xy)[-1] == 3:
                L = dataclasses.replace(L, xy=camera(L.xy, layers.space))
            flat.append(L)
        layers = dataclasses.replace(layers, layers=flat)
    for L in layers.layers:
        if isinstance(L, Raster):
            e = L.extent
            x0, x1 = X(e[0]), X(e[1])
            ya, yb = Y(e[2]), Y(e[3])
            top, bottom = min(ya, yb), max(ya, yb)
            pw, ph = int(round(x1 - x0)), int(round(bottom - top))
            if pw <= 0 or ph <= 0:
                continue
            src = Image.fromarray(np.ascontiguousarray(L.rgba))
            src = src.resize((pw, ph), Image.BILINEAR if L.smooth else Image.NEAREST)
            src = src.convert("RGBA")
            over = Image.new("RGBA", img.size, (0, 0, 0, 0))
            over.paste(src, (int(round(x0)), int(round(top))))
            img.alpha_composite(over)
        elif isinstance(L, Lines):
            _lines(img, L, X, Y)
        elif isinstance(L, Points):
            _points(img, L, X, Y)
        elif isinstance(L, Texts):
            _texts(img, L, X, Y)
    return np.asarray(img.resize((w, h), Image.LANCZOS))


def _split(xy: np.ndarray) -> list[np.ndarray]:
    """Polylines separated by NaN rows (one entry per polyline, empty ones kept)."""
    bad = ~np.all(np.isfinite(xy), axis=1)
    cuts = np.flatnonzero(bad)
    out, start = [], 0
    for c in cuts:
        out.append(xy[start:c])
        start = c + 1
    out.append(xy[start:])
    return out


def _lines(img, L: Lines, X, Y) -> None:
    from PIL import Image, ImageDraw

    layer = Image.new("RGBA", img.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    width = max(1, int(round(L.width * SS)))
    base = _hex(L.color)
    alpha = int(255 * L.alpha)
    xy = np.asarray(L.xy, float)
    # colours count polylines separated by NaN rows (same convention as the viewer)
    for k, poly in enumerate(_split(xy)):
        if len(poly) == 0:
            continue
        pts = list(zip(X(poly[:, 0]).tolist(), Y(poly[:, 1]).tolist()))
        if L.fill is not None and len(pts) >= 3:
            f = L.fill[k % len(L.fill)]
            d.polygon(pts, fill=tuple(int(c) for c in f[:3]) + (int(f[3]),),
                      outline=base + (alpha,) if L.width > 0 else None)
            continue
        if L.colors is not None:
            c = L.colors[k % len(L.colors)]
            col = tuple(int(v) for v in c[:3]) + (int(c[3] * L.alpha),)
        else:
            col = base + (alpha,)
        if len(pts) >= 2:
            d.line(pts, fill=col, width=width, joint="curve")
    img.alpha_composite(layer)


def _points(img, L: Points, X, Y) -> None:
    from PIL import Image

    xy = np.asarray(L.xy, float)
    ok = np.all(np.isfinite(xy), axis=1)
    px, py = X(xy[ok, 0]), Y(xy[ok, 1])
    s = max(1, int(round(L.size * SS)))
    W, H = img.size
    layer = np.zeros((H, W, 4), np.uint8)
    if L.colors is not None:
        cols = np.asarray(L.colors, np.uint8)[ok]
    else:
        cols = np.tile(np.array(_hex(L.color) + (255,), np.uint8), (ok.sum(), 1))
    cols = cols.copy()
    cols[:, 3] = (cols[:, 3] * L.alpha).astype(np.uint8)
    i0 = np.round(px - s / 2).astype(np.int64)
    j0 = np.round(py - s / 2).astype(np.int64)
    for di in range(s):
        for dj in range(s):
            i, j = i0 + di, j0 + dj
            m = (i >= 0) & (i < W) & (j >= 0) & (j < H)
            layer[j[m], i[m]] = cols[m]
    img.alpha_composite(Image.fromarray(layer))


def _texts(img, L: Texts, X, Y) -> None:
    from PIL import Image, ImageDraw, ImageFont

    layer = Image.new("RGBA", img.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    font = ImageFont.load_default(L.size * SS)
    h = (L.size + 3) * SS
    for (x, y), t in zip(np.asarray(L.xy, float), L.text):
        if not (np.isfinite(x) and np.isfinite(y)):
            continue
        px, py = float(X(x)), float(Y(y))
        w = d.textlength(t, font=font) + 4 * SS
        d.rectangle((px - w / 2, py - h / 2, px + w / 2, py + h / 2), fill=(255, 255, 255, 235))
        d.text((px, py), t, fill=_hex(L.color) + (255,), font=font, anchor="mm")
    img.alpha_composite(layer)


def to_png(layers: Layers, size) -> bytes:
    import io

    from PIL import Image

    buf = io.BytesIO()
    Image.fromarray(draw(layers, size)).save(buf, "PNG")
    return buf.getvalue()
