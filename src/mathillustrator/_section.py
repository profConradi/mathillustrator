"""Poincaré sections: ``mi.section`` applied to a flow.

``mi.section(H, x=0)`` integrates the seeds of the flow ``H`` and records where each
orbit crosses the hypersurface x = 0 upwards (x increasing). The result shows the
remaining coordinates: a plane for two, a 3D scene for three; ``mi.project`` picks
others. The level may be a ``mi.param``, so it gets a control and can be swept.
"""

from __future__ import annotations

import copy

import numpy as np

from . import _colour as col
from . import _geometry as geo
from ._fingerprint import CACHE, fingerprint
from ._layers import Layers, Points, scene
from ._objects import PLANE_SIZE, Iterate, resolve
from ._params import Param


class PoincareSection:
    """Where the orbits of a flow cross a coordinate level upwards (made by mi.section)."""

    mode = "section"

    def describe(self):
        """A compact text description for agents (``.facts`` holds the same as data)."""
        from ._describe import describe

        return describe(self)

    def __init__(self, flow: Iterate, name: str, level, direction: int = 1):
        if not flow.flow:
            raise TypeError("a Poincaré section needs a flow (mi.iterate(field, flow=True) or of a mi.map field)")
        if name not in flow.state_names:
            raise KeyError(f"{name!r} is not a coordinate of {flow!r}; coordinates are {flow.state_names}")
        if flow.seeds is None:
            raise ValueError("a Poincaré section needs seeds (initial conditions) on the flow")
        self.flow, self.name, self.level, self.direction = flow, name, level, int(np.sign(direction) or 1)
        self.state_names = [n for n in flow.state_names if n != name]
        if isinstance(level, Param) and not level.widget.label:
            level.widget.label = name

    # -- parameters -------------------------------------------------------------------
    @property
    def params(self) -> dict:
        return {**self.flow.params, self.name: self.level}

    def values(self) -> dict:
        return {**self.flow.values(), self.name: resolve(self.level)}

    def controls(self) -> list[Param]:
        out = self.flow.controls()
        if isinstance(self.level, Param) and all(p is not self.level for p in out):
            out.append(self.level)
        return out

    def handles(self) -> list[dict]:
        return []

    def at(self, **values) -> PoincareSection:
        new = copy.copy(self)
        if self.name in values:
            new.level = values.pop(self.name)
        if values:
            new.flow = self.flow.at(**values)
        return new

    def __fingerprint__(self):
        return ("poincare", self.flow, self.name, resolve(self.level), self.direction)

    # -- computation --------------------------------------------------------------------
    def section_points(self) -> list[np.ndarray]:
        """For each seed, the crossings as an array (crossings, remaining coordinates)."""
        return CACHE.get(fingerprint("poincare-points", self), self._compute)

    def _compute(self) -> list[np.ndarray]:
        f = self.flow
        j = f.state_names.index(self.name)
        keep = [i for i in range(f.dim) if i != j]
        lev = float(resolve(self.level))
        state = f.seed_state()
        vals = f.values()
        K = len(state[0])
        hits: list[list[np.ndarray]] = [[] for _ in range(K)]
        g0 = self.direction * (state[j] - lev)
        with np.errstate(all="ignore"):
            for n in range(f._default_steps()):
                new = f.advance(state, vals, n)
                g1 = self.direction * (new[j] - lev)
                cross = np.flatnonzero((g0 < 0) & (g1 >= 0))
                if cross.size:
                    w = (g0[cross] / (g0[cross] - g1[cross]))[:, None]
                    a = np.stack([state[i][cross] for i in keep], -1)
                    b = np.stack([new[i][cross] for i in keep], -1)
                    p = a + w * (b - a)
                    for k, row in zip(cross, p):
                        hits[k].append(row)
                state, g0 = new, g1
        d = len(keep)
        return [np.array(h, float).reshape(-1, d) for h in hits]

    def data(self) -> dict:
        return {"points": self.section_points(), "coordinates": self.state_names}

    # -- rendering ----------------------------------------------------------------------
    def _all(self) -> tuple[np.ndarray, np.ndarray]:
        pts = self.section_points()
        xy = np.concatenate(pts) if pts else np.zeros((0, len(self.state_names)))
        seed = np.repeat(np.arange(len(pts)), [len(p) for p in pts])
        return xy, seed

    def home(self):
        xy, _ = self._all()
        if xy.shape[1] >= 3:
            return (-1.0, 1.0, -1.0, 1.0)
        return geo.bbox(xy[:, :2], equal=True) if len(xy) else (-1.0, 1.0, -1.0, 1.0)

    def default_size(self):
        return PLANE_SIZE

    def is_space(self) -> bool:
        return len(self.state_names) >= 3

    def render(self, extent=None, size=None, quality=1.0) -> Layers:
        xy, seed = self._all()
        rgb = col.PALETTE[seed % len(col.PALETTE)]
        rgba = np.concatenate([rgb, np.full((len(rgb), 1), 255, np.uint8)], 1)
        if xy.shape[1] >= 3:
            sc = scene(xy[:, :3])
            r = sc["radius"]
            return Layers((-r, r, -r, r), [Points(xy[:, :3], colors=rgba, size=1.5)], space=sc,
                          title=" · ".join(self.state_names[:3]))
        extent = tuple(extent or self.home())
        return Layers(extent, [Points(xy[:, :2], colors=rgba, size=1.5)], xlabel=self.state_names[0],
                      ylabel=self.state_names[1] if len(self.state_names) > 1 else "")

    def _display_(self):
        from ._display import show_object

        return show_object(self)

    def __repr__(self) -> str:
        return f"<mi.section {self.name}={resolve(self.level)!r} of {self.flow!r}>"
