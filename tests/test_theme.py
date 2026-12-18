"""mi.theme: the colours of the notebook, chosen once."""

import inspect
import warnings

import numpy as np
import pytest

import mathillustrator as mi
from mathillustrator import _theme as T


@pytest.fixture(autouse=True)
def back_to_default():
    yield
    mi.theme()


def pixels(o):
    return o.render(size=(48, 48)).layers[0].rgba


def phase_map():
    return mi.map(lambda z: z**2 - 1, on=mi.plane(-2, 2))


def test_the_theme_changes_the_picture_and_comes_back():
    julia = mi.iterate(lambda z: z**2 - 1, on=mi.plane(-2, 2))
    for o in (phase_map(), julia):  # the same objects: cached pictures must not survive a change of theme
        before = pixels(o).copy()
        mi.theme("dark")
        assert not np.array_equal(pixels(o), before)
        mi.theme()
        assert np.array_equal(pixels(o), before)


def test_each_call_starts_from_the_named_theme():
    mi.theme(line="navy")
    assert mi.map(np.sin, on=mi.interval(0, 1)).render().layers[0].color == "#000080"
    mi.theme(escape="ember")
    assert T.current().line is None


def test_every_palette_and_theme_is_readable_and_documented():
    doc = inspect.getdoc(mi.theme)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        for name in T.THEMES:
            mi.theme(name)
            assert f"``{name}``" in doc
        for kind, role in (("sequential", "escape"), ("cyclic", "phase"), ("diverging", "signed"), ("categorical", "basins")):
            for name in T.names(kind):
                mi.theme(**{role: name})
                mi.theme(**{role: name + "_r"})
                assert f"``{name}``" in doc


def test_lists_of_colours():
    mi.theme(basins=["#1b9e77", (1.0, 0.0, 0.0)])
    v = pixels(mi.map(lambda x, y: np.sign(x), on=mi.plane(-1, 1)))[..., :3]
    assert {tuple(c) for c in v.reshape(-1, 3)} == {(0x1B, 0x9E, 0x77), (255, 0, 0)}


def test_mistakes_are_explained():
    with pytest.raises(ValueError, match="Available: default, dark"):
        mi.theme("darkk")
    with pytest.raises(ValueError, match="ember"):
        mi.theme(escape="embers")
    with pytest.raises(ValueError, match="not a colour"):
        mi.theme(line="#12")
    with pytest.raises(TypeError):
        mi.theme(escapes="ember")
    with pytest.warns(UserWarning, match="not cyclic"):
        mi.theme(phase="ember")


def test_density_has_the_background_of_its_palette():
    mi.theme(density="ink")
    o = mi.sample(lambda rng: rng.normal(size=(50000, 2)) @ (1, 1j), on=mi.plane(-9, 9))
    assert tuple(pixels(o)[0, 0, :3]) == tuple(T._words(T.CYCLIC["ink"][1])[0])


def test_describe_tells_the_theme():
    assert "colour theme" not in phase_map().describe()
    mi.theme("dark", escape="copper")
    assert phase_map().describe().facts["colour theme"] == "dark (escape=copper)"
