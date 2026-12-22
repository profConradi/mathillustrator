"""MathIllustrator: explore mathematics in marimo by writing only the definition of an object.

API (phase 4)::

    import mathillustrator as mi

    c = mi.param(-0.75 + 0.1j)                                              # a control
    mi.map(lambda z, c: (z**3 - 1) / (z**2 + c), c=c, on=mi.plane(-2, 2))  # explicit mode
    mi.region(lambda x, y, a: y**2 - x**3 - a*x, a=a)                       # implicit mode
    mi.iterate(lambda z, c: z**2 + c, c=c, on=mi.plane(-2, 2))             # iterative mode
    mi.generate(matrices) · mi.generate("F -> F+F-F", depth=4)              # generative mode
    mi.sample(lambda rng, n: roots(rng.choice([-1, 1], (5000, n))), n=n)    # random mode
    mi.relation(lambda k, m: m * k, on=mi.cycle(200), m=m)                  # relational mode
    mi.atlas(obj, mi.period, over="mu")                                     # invariant over parameters
    mi.contact_sheet(obj, over={"rule": range(256)})                        # thumbnails over parameters
    mi.compare(a, b) · mi.overlay(a, b)                                     # several views, one view
    mi.section(obj, c=0) · mi.project(obj, f)                               # slices, Poincaré sections, maps to the plane / space
    mi.animate(obj, "c", path).save("c.mp4")                                # parameter along a path, video

Every object displays itself, exposes ``obj.data()`` (arrays),
``obj.render()`` (intermediate form) and ``obj.describe()`` (text for agents, with
the same content as data in ``.facts``), and accepts ``obj.at(name=value)``.
"""

from ._animate import Animation, animate
from ._atlas import Atlas, atlas
from ._display import controls, static
from ._domain import Cycle, Integers, Interval, Plane, cycle, integers, interval, plane
from ._generate import Generate
from ._generate import make_generate as generate
from ._invariants import Invariant, attractor, escape_time, lyapunov, period
from ._layers import Layers, Lines, Points, Raster
from ._objects import Iterate, Map, MathObject
from ._objects import make_iterate as iterate
from ._objects import make_map as map  # noqa: A001 - mi.map is the SPEC name
from ._operators import Compare, ContactSheet, Overlay, Projection, compare, contact_sheet, overlay, project
from ._params import Param, param, points
from ._region import Region, area, components, section
from ._sample import Sample, largest
from ._sample import make_sample as sample
from ._section import PoincareSection
from ._theme import theme
from ._relation import Relation, spectrum
from ._relation import make_relation as relation
from ._region import make_region as region

__version__ = "0.1.2"
from ._describe import Description

__all__ = [
    "Animation", "Atlas", "Compare", "ContactSheet", "Cycle", "Description", "Generate", "Integers", "Interval", "Invariant",
    "Iterate", "Layers", "Lines", "Map", "MathObject", "Overlay", "Param", "Plane", "PoincareSection", "Points",
    "Projection", "Raster", "Region", "Relation", "Sample", "animate", "area", "atlas", "attractor", "compare",
    "components", "contact_sheet", "controls", "cycle", "escape_time", "generate", "integers", "interval", "iterate",
    "largest", "lyapunov", "map", "overlay", "param", "period", "plane", "points", "project", "region", "relation",
    "sample", "section", "spectrum", "static", "theme",
]
