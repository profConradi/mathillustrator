"""Colour maps and value -> RGBA conversions. Pure NumPy."""

from __future__ import annotations

import numpy as np

from ._theme import current
from ._theme import lut as _lut


def categorical(i) -> np.ndarray:
    """The theme's separate colours, by index (cyclically)."""
    c = current().basins
    return c[np.asarray(i) % len(c)]


def ink(default, k: int = 0) -> tuple[int, int, int]:
    """The theme's line colour (``k = 1``: the second one), or ``default`` if the theme leaves lines as they are."""
    c = current().line
    if c is None or k >= len(c):
        return tuple(int(default[i:i + 2], 16) for i in (1, 3, 5)) if isinstance(default, str) else tuple(default)
    return tuple(int(v) for v in c[k])


def hexa(rgb) -> str:
    return "#%02x%02x%02x" % tuple(int(v) for v in rgb)


def tint(default, strength: float) -> np.ndarray:
    """A light tint of the line colour on white, or ``default``."""
    if current().line is None:
        return np.array(default, np.uint8)
    return (255 + (np.array(ink(default), float) - 255) * strength).astype(np.uint8)


def phase(h: np.ndarray, s, v: np.ndarray) -> np.ndarray:
    """Angle h in [0, 1) with brightness v: the theme's cycle, or the hue wheel with saturation s."""
    c = current().phase
    if c is None:
        return hsv(h, s, v)
    return _rgba((c[(h * (len(c) - 1)).astype(np.int32)] * np.asarray(v)[..., None]).astype(np.uint8))


def _rgba(rgb: np.ndarray) -> np.ndarray:
    out = np.empty(rgb.shape[:-1] + (4,), np.uint8)
    out[..., :3] = rgb
    out[..., 3] = 255
    return out


def apply(lut: np.ndarray, t: np.ndarray) -> np.ndarray:
    """t in [0, 1] (NaN allowed) -> RGBA."""
    tt = np.nan_to_num(np.clip(t, 0, 1), nan=0.0)
    rgb = lut[(tt * (len(lut) - 1)).astype(np.int32)]
    rgb[~np.isfinite(t)] = current().undecided[0]
    return _rgba(rgb)


def off_white(rgba: np.ndarray) -> np.ndarray:
    """The same picture without its white paper: white becomes transparent, a light tint becomes a
    translucent colour. On a white background the result looks exactly like ``rgba``."""
    c = rgba[..., :3].astype(np.float32)
    a = (255 - c.min(-1, keepdims=True)) / 255
    with np.errstate(all="ignore"):
        ink = np.where(a > 0, 255 - (255 - c) / a, 255)
    return np.concatenate([np.rint(ink), np.rint(a * rgba[..., 3:])], -1).astype(np.uint8)


def robust_range(v: np.ndarray, lo: float = 1, hi: float = 99) -> tuple[float, float]:
    f = v[np.isfinite(v)]
    if f.size == 0:
        return 0.0, 1.0
    a, b = np.percentile(f, [lo, hi])
    if b <= a:
        a, b = float(f.min()), float(f.max())
    if b <= a:
        b = a + 1.0
    return float(a), float(b)


def scalar_field(v: np.ndarray) -> np.ndarray:
    """Pick a colouring for a real field: categorical, diverging or sequential."""
    f = v[np.isfinite(v)]
    if f.size and np.all(f == np.round(f)):
        u = np.unique(f)
        if u.size <= len(current().basins):
            idx = np.searchsorted(u, np.nan_to_num(v, nan=u[0]))
            rgb = categorical(idx)
            rgb[~np.isfinite(v)] = current().undecided[0]
            return _rgba(rgb)
    if f.size and (f < 0).mean() > 0.02 and (f > 0).mean() > 0.02:
        return diverging(v)
    a, b = robust_range(v)
    return apply(current().values, (v - a) / (b - a))


def diverging(v: np.ndarray) -> np.ndarray:
    f = v[np.isfinite(v)]
    neg = np.percentile(-f[f < 0], 98) if (f < 0).any() else 1.0
    pos = np.percentile(f[f > 0], 98) if (f > 0).any() else 1.0
    below, above = current().signed
    out = apply(below, 1 + np.maximum(v, -neg) / neg)
    p = apply(above, np.minimum(v, pos) / pos)
    m = v > 0
    out[m] = p[m]
    return out


def hsv(h: np.ndarray, s, v: np.ndarray) -> np.ndarray:
    i = np.floor(h * 6).astype(np.int8) % 6
    f = h * 6 - np.floor(h * 6)
    p, q, r = v * (1 - s), v * (1 - s * f), v * (1 - s * (1 - f))
    sel = [i[..., None] == k for k in range(6)]
    rgb = np.select(sel, [np.stack(c, -1) for c in ((v, r, p), (q, v, p), (p, v, r), (p, q, v), (r, p, v), (v, p, q))])
    return _rgba((np.clip(rgb, 0, 1) * 255).astype(np.uint8))


def domain_colouring(w: np.ndarray) -> np.ndarray:
    """Enhanced phase portrait: hue = arg w, brightness bands = log2 |w|."""
    with np.errstate(all="ignore"):
        h = (np.angle(w) / (2 * np.pi)) % 1.0
        m = np.log2(np.abs(w))
        frac = np.nan_to_num(m - np.floor(m), nan=0.0)  # NaN at zeros, poles and overflows
    h = np.nan_to_num(h, nan=0.0)
    v = 0.62 + 0.38 * frac**0.6
    out = phase(h.astype(np.float32), np.float32(0.82), v.astype(np.float32))
    out[~np.isfinite(w)] = (255, 255, 255, 255)
    return out


def fate(escape: np.ndarray, label: np.ndarray, speed: np.ndarray, size: np.ndarray | None = None) -> np.ndarray:
    """Colour each seed by its fate.

    escape: smooth escape time (NaN if it did not escape); label: attractor index
    (-1 if undecided); speed: steps to converge; size: log of the size of the state of the
    undecided seeds (neither escaped nor converged). When their sizes spread over more than a
    decade they are shaded, dark (small) to light (large); otherwise they share one dark colour.
    """
    h, w = escape.shape
    out = np.empty((h, w, 4), np.uint8)
    flat, small, large = current().undecided
    out[..., :3] = flat
    out[..., 3] = 255
    if size is not None:
        und = np.isfinite(size) & ~np.isfinite(escape) & (label < 0)
        if und.sum() > 1:
            lo, hi = np.percentile(size[und], [1, 99])
            if hi - lo > np.log(10):
                v = size[und]
                t = np.argsort(np.argsort(v, kind="stable"), kind="stable") / max(v.size - 1, 1)  # equalised
                t = 0.5 * t + 0.5 * np.clip((v - lo) / (hi - lo), 0, 1)  # half by rank, half by size
                out[und, :3] = (small + (large.astype(float) - small) * t[:, None]).astype(np.uint8)
    esc = np.isfinite(escape)
    if esc.any():
        e = escape[esc]
        a, b = 0.0, max(np.percentile(e, 99.5), 1.0)
        t = np.log1p(e - a) / np.log1p(b - a)
        out[esc] = apply(current().escape, 0.08 + 0.92 * t)
    conv = label >= 0
    if conv.any():
        k = speed[conv].astype(float)
        kmax = max(np.percentile(k, 98), 2.0)
        bright = np.clip(1.0 - 0.55 * np.log1p(k) / np.log1p(kmax), 0.4, 1.0)
        rgb = categorical(label[conv]).astype(float) * bright[:, None]
        out[conv, :3] = rgb.astype(np.uint8)
    return out


def density(counts: np.ndarray, dark_on_light: bool = True) -> np.ndarray:
    c = counts.astype(float)
    hit = c > 0
    t = np.zeros_like(c)
    if hit.any():
        # half logarithmic, half equalised: hot spots do not wash out the rest, flat regions keep their texture
        u, inv = np.unique(c[hit], return_inverse=True)
        cdf = np.cumsum(np.bincount(inv)) / hit.sum()
        logt = np.log1p(c[hit]) / np.log1p(c.max())
        t[hit] = 0.15 + 0.85 * (0.5 * logt + 0.5 * cdf[inv])
    if current().density is not None:
        palette, empty = current().density
        out = apply(palette, t)
        out[~hit, :3] = empty
        return out
    g = 1.0 - t**0.55 if dark_on_light else t**0.55
    rgb = np.repeat((g * 255).astype(np.uint8)[..., None], 3, -1)
    if dark_on_light:  # a hint of ink colour
        rgb[..., 2] = np.minimum(255, rgb[..., 2].astype(int) + (40 * t).astype(int)).astype(np.uint8)
    return _rgba(rgb)


def speed_colours(s: np.ndarray, alpha: int = 230) -> np.ndarray:
    a, b = robust_range(np.log1p(s), 2, 98)
    t = (np.log1p(s) - a) / (b - a)
    lut = _lut([(0, (70, 90, 140)), (0.5, (40, 120, 120)), (1, (190, 70, 40))])
    if current().name != "default" or "values" in dict(current().changed):
        lut = current().values.astype(float)
        light = lut @ (0.299, 0.587, 0.114)
        lut = (lut * np.minimum(1, 150 / np.maximum(light, 1))[:, None]).astype(np.uint8)  # to be seen on white
    rgba = apply(lut, t)
    rgba[..., 3] = alpha
    return rgba


def density_by_label(x: np.ndarray, y: np.ndarray, label: np.ndarray, extent, size) -> np.ndarray:
    """Point density on a pixel grid, tinted by the label of the points (e.g. last generator)."""
    w, h = size
    x0, x1, y0, y1 = extent
    i = ((x - x0) / (x1 - x0) * w).astype(np.int64)
    j = ((y1 - y) / (y1 - y0) * h).astype(np.int64)
    ok = (i >= 0) & (i < w) & (j >= 0) & (j < h)
    pix = j[ok] * w + i[ok]
    colours = current().basins
    lab = label[ok] % len(colours)
    n = np.bincount(pix, minlength=w * h).astype(float)
    out = np.empty((h * w, 4), np.uint8)
    out[:, 3] = 255
    out[:, :3] = 255
    if n.max() == 0:
        return out.reshape(h, w, 4)
    rgb = np.zeros((w * h, 3))
    for k in np.unique(lab):
        m = lab == k
        c = np.bincount(pix[m], minlength=w * h)
        rgb += c[:, None] * (colours[k].astype(float) * 0.75)
    has = n > 0
    rgb[has] /= n[has, None]
    t = np.log1p(n) / np.log1p(max(np.percentile(n[has], 99.5), 1.0))
    t = np.where(has, 0.3 + 0.7 * np.clip(t, 0, 1) ** 0.6, 0.0)  # any hit stays visible
    out[:, :3] = (255 * (1 - t[:, None]) + rgb * t[:, None]).astype(np.uint8)
    return out.reshape(h, w, 4)
