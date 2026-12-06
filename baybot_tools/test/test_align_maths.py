"""Tests for the maths in align_assist (no robot needed to run them)."""
import math

from baybot_tools.align_assist import align_step, angle_difference, strip_distance

CAM = {'height': 0.90, 'pitch': 0.45, 'hfov': 1.3, 'width': 640, 'height_px': 480}
PARAMS = {'turn_gain': 1.2, 'max_turn': 0.4, 'align_tolerance': 0.05, 'approach_speed': 0.1}


def row_for_distance(d):
    """Forward model: which image row (0..1) shows the floor d metres ahead."""
    focal = 320 / math.tan(0.65)
    angle = math.atan(0.90 / d) - 0.45
    return (240 + focal * math.tan(angle)) / 480


def test_strip_distance_inverts_the_camera_model():
    for d in (0.8, 1.0, 1.5, 2.0, 3.0, 4.0):
        assert abs(strip_distance(row_for_distance(d), CAM) - d) < 1e-6


def test_closer_means_lower_in_the_image():
    assert row_for_distance(1.0) > row_for_distance(3.0)


def test_above_horizon_is_infinitely_far():
    assert strip_distance(0.0, CAM) == math.inf


def test_align_turns_towards_the_strip():
    lin, ang = align_step(0.5, PARAMS)    # strip to the right
    assert ang < 0 and lin == 0.0         # turn right, do not drive yet
    lin, ang = align_step(-0.5, PARAMS)   # strip to the left
    assert ang > 0
    lin, ang = align_step(0.01, PARAMS)   # centred
    assert lin > 0 and abs(ang) < 0.05


def test_turn_rate_is_capped():
    _, ang = align_step(1.0, PARAMS)
    assert abs(ang) <= PARAMS['max_turn']


def test_angle_difference_wraps():
    assert abs(angle_difference(math.radians(179), math.radians(-179)) - math.radians(-2)) < 1e-9