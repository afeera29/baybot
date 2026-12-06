"""Tests for colour_tools: run with `colcon test --packages-select baybot_tools`."""
import numpy as np

from baybot_tools.colour_tools import (colour_mask, describe_blob, largest_blob,
                                       whole_mask_blob)


def solid_image(rgb, shade=1.0, size=(120, 160)):
    """An image filled with one colour given as 0-1 RGB (like Gazebo materials), as BGR uint8."""
    r, g, b = (int(255 * c * shade) for c in rgb)
    img = np.zeros((size[0], size[1], 3), np.uint8)
    img[:] = (b, g, r)
    return img


def matches(rgb, colour, shade=1.0):
    """True if the whole image of that colour is detected as `colour`."""
    return colour_mask(solid_image(rgb, shade), colour).mean() > 250


def test_world_colours_match_their_ranges():
    # colours from the assessment_bay world, fully lit and in shade
    for shade in (1.0, 0.5):
        assert matches((1.0, 0.8, 0.0), 'yellow', shade)
        assert matches((0.1, 0.3, 0.9), 'blue', shade)
        assert matches((0.9, 0.1, 0.1), 'red', shade)
        assert matches((0.1, 0.7, 0.2), 'green', shade)


def test_background_does_not_match():
    for grey in ((0.8, 0.8, 0.8), (0.7, 0.7, 0.7), (0.35, 0.35, 0.4)):
        for colour in ('yellow', 'blue', 'red', 'green'):
            assert not matches(grey, colour)
    # the light-blue start pad must not look like the blue sphere
    assert not matches((0.55, 0.7, 0.95), 'blue')


def test_largest_blob_and_offsets():
    img = solid_image((0.8, 0.8, 0.8), size=(100, 200))
    img[40:60, 150:190] = (0, 204, 255)  # yellow patch on the right (BGR)
    blob = largest_blob(colour_mask(img, 'yellow'))
    offset, row, size = describe_blob(blob, 200, 100)
    assert 0.6 < offset < 0.8        # right of centre
    assert 0.45 < row < 0.55         # middle row
    assert 0.03 < size < 0.05        # 800 of 20000 pixels


def test_whole_mask_keeps_split_strip_centred():
    img = solid_image((0.8, 0.8, 0.8), size=(100, 200))
    img[50:60, 20:60] = (0, 204, 255)    # left end of the strip
    img[50:60, 140:180] = (0, 204, 255)  # right end (middle hidden by an object)
    mask = colour_mask(img, 'yellow')
    whole = describe_blob(whole_mask_blob(mask), 200, 100)
    single = describe_blob(largest_blob(mask), 200, 100)
    assert abs(whole[0]) < 0.02          # both ends together: centred
    assert abs(single[0]) > 0.5          # one end alone: far off-centre


def test_nothing_found_returns_none():
    mask = colour_mask(solid_image((0.8, 0.8, 0.8)), 'yellow')
    assert largest_blob(mask) is None
    assert whole_mask_blob(mask) is None