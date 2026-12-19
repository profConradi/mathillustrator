"""Overlays of raster pictures: a region lets what is beneath show through."""

import io

import numpy as np
import pytest
from PIL import Image

import mathillustrator as mi
from mathillustrator import _colour as col
from mathillustrator._raster import draw

P = mi.plane(-2, 2)
disc = mi.region(lambda x, y: x**2 + y**2 < 1, on=P)
circle = mi.region(lambda x, y: x**2 + y**2 - 1, on=P)
cells = mi.region(lambda x, y: (x > 0).astype(int) + (y > 0), on=P)
field = mi.map(lambda x, y: x + y, on=P)
S = (80, 80)


def over(rgba, background=255):
    a = rgba[..., 3:] / 255
    return rgba[..., :3] * a + background * (1 - a)


@pytest.mark.parametrize("obj", [disc, circle, cells])
def test_same_picture_on_white(obj):
    alone = obj.render(size=S).layers[0].rgba
    see = mi.overlay(obj).render(size=S).layers[0].rgba
    assert np.abs(over(see) - alone[..., :3]).max() <= 2
    assert alone[..., 3].min() == 255  # the object on its own is unchanged


@pytest.mark.parametrize("obj", [disc, circle])
def test_map_is_visible_outside_the_set_in_any_order(obj):
    for o in (mi.overlay(field, obj), mi.overlay(obj, field)):
        bottom, top = o.render(size=S).layers
        assert bottom.rgba[..., 3].min() == 255
        assert top.rgba[0, 0, 3] == 0  # a corner is outside
        assert 0 < top.rgba[40, 40, 3] < 128  # inside, a light veil
        image, alone = draw(o.render(size=S), S), draw(field.render(size=S), S)
        assert np.array_equal(image[2, 2], alone[2, 2])
        assert image[..., 3].min() == 255


def test_two_regions_both_visible():
    left = mi.region(lambda x, y: x < 0, on=P)
    image = draw(mi.overlay(left, disc).render(size=S), S).astype(int)
    white, only_left, only_disc, both = image[4, 76], image[4, 4], image[40, 50], image[40, 30]
    assert (white[:3] == 255).all()
    assert both[:3].sum() < min(only_left[:3].sum(), only_disc[:3].sum()) < 765


def test_transparency_survives_the_fast_frames():
    spec, blobs = mi.overlay(field, disc).render(size=S).to_wire("jpeg")
    assert [L["mime"] for L in spec["layers"]] == ["image/jpeg", "image/png"]
    assert np.asarray(Image.open(io.BytesIO(blobs[1])))[0, 0, 3] == 0


def test_off_white_keeps_dark_lines_opaque():
    out = col.off_white(np.array([[[0, 0, 0, 255], [255, 255, 255, 255], [255, 0, 0, 255]]], np.uint8))
    assert out[0, :, 3].tolist() == [255, 0, 255]
