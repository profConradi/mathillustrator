"""Domains: where an object lives. Pure NumPy."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

GOLDEN = 0.6180339887498949


@dataclass(frozen=True)
class Plane:
    """Rectangle [x0, x1] x [y0, y1]; also the complex plane when one variable is used."""

    x0: float
    x1: float
    y0: float
    y1: float

    @property
    def extent(self) -> tuple[float, float, float, float]:
        return (self.x0, self.x1, self.y0, self.y1)

    def grid(self, w: int, h: int) -> tuple[np.ndarray, np.ndarray]:
        """Pixel-centre grid; row 0 is the top (y1)."""
        xs = self.x0 + (np.arange(w) + 0.5) * (self.x1 - self.x0) / w
        ys = self.y1 - (np.arange(h) + 0.5) * (self.y1 - self.y0) / h
        return np.meshgrid(xs, ys)

    def sample(self, n: int, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
        rng = np.random.default_rng(seed)
        return rng.uniform(self.x0, self.x1, n), rng.uniform(self.y0, self.y1, n)

    def generic_point(self) -> tuple[float, float]:
        """A deterministic point unlikely to sit on a symmetry (fixed point, axis)."""
        return (self.x0 + GOLDEN * (self.x1 - self.x0), self.y0 + (1 - GOLDEN) * (self.y1 - self.y0))

    def aspect(self) -> float:
        return (self.y1 - self.y0) / (self.x1 - self.x0)

    def __fingerprint__(self):
        return ("plane", self.extent)


@dataclass(frozen=True)
class Interval:
    lo: float
    hi: float

    @property
    def extent(self) -> tuple[float, float]:
        return (self.lo, self.hi)

    def grid(self, n: int) -> np.ndarray:
        return np.linspace(self.lo, self.hi, n)

    def sample(self, n: int, seed: int = 0) -> np.ndarray:
        return np.random.default_rng(seed).uniform(self.lo, self.hi, n)

    def generic_point(self) -> float:
        return self.lo + GOLDEN * (self.hi - self.lo)

    def __fingerprint__(self):
        return ("interval", self.extent)


def plane(x0: float = -2.0, x1: float = 2.0, y0: float | None = None, y1: float | None = None) -> Plane:
    """``mi.plane(-2, 2)`` is [-2, 2]^2; ``mi.plane(-4, 4, -6, 6)`` a rectangle."""
    if y0 is None:
        y0, y1 = x0, x1
    if y1 is None:
        raise ValueError("give both y0 and y1")
    if not (x1 > x0 and y1 > y0):
        raise ValueError("empty plane")
    return Plane(float(x0), float(x1), float(y0), float(y1))


def interval(lo: float, hi: float) -> Interval:
    """``mi.interval(0, 1)``: the real interval [0, 1] (a domain for curves, graphs, 1D maps)."""
    if not hi > lo:
        raise ValueError("empty interval")
    return Interval(float(lo), float(hi))


@dataclass(frozen=True)
class Integers:
    """The integers lo, lo + 1, ..., hi (both included)."""

    lo: int
    hi: int

    @property
    def extent(self) -> tuple[float, float]:
        return (float(self.lo), float(self.hi))

    def grid(self, n: int | None = None) -> np.ndarray:
        return np.arange(self.lo, self.hi + 1, dtype=np.int64)

    def sample(self, n: int, seed: int = 0) -> np.ndarray:
        return np.random.default_rng(seed).integers(self.lo, self.hi + 1, n)

    def generic_point(self) -> int:
        return int(self.lo + round(GOLDEN * (self.hi - self.lo)))

    def __len__(self) -> int:
        return self.hi - self.lo + 1

    def __fingerprint__(self):
        return ("integers", self.lo, self.hi)


@dataclass(frozen=True)
class Cycle:
    """Z/nZ: the residues 0, ..., n - 1, drawn on a circle. Values are taken mod n."""

    n: int

    @property
    def extent(self) -> tuple[float, float, float, float]:
        return (-1.15, 1.15, -1.15, 1.15)

    def grid(self, n: int | None = None) -> np.ndarray:
        return np.arange(self.n, dtype=np.int64)

    def position(self, k) -> np.ndarray:
        """Point of the circle for a (possibly non-integer) residue k."""
        a = np.pi / 2 - 2 * np.pi * np.mod(np.asarray(k, float), self.n) / self.n
        return np.stack([np.cos(a), np.sin(a)], -1)

    def __len__(self) -> int:
        return self.n

    def __fingerprint__(self):
        return ("cycle", self.n)


def integers(lo: int, hi: int) -> Integers:
    """``mi.integers(1, 1000)``: the integers 1, ..., 1000 (a domain of seeds or of a predicate)."""
    lo, hi = int(lo), int(hi)
    if hi < lo:
        raise ValueError("empty range of integers")
    return Integers(lo, hi)


def cycle(n: int) -> Cycle:
    """``mi.cycle(200)``: the residues mod 200, placed on a circle."""
    if int(n) < 1:
        raise ValueError("a cycle needs n >= 1")
    return Cycle(int(n))
