"""Tests for the gripper poses (no ROS needed)."""
import math

import pytest

from baybot_tools.gripper import SHAPES, joint_angles, poses_for


def test_stow_is_all_zero():
    # the robot spawns with every joint at 0, which must be the stowed pose
    assert joint_angles('stow') == [0.0, 0.0, 0.0, 0.0]


def test_right_side_mirrors_left():
    for name in SHAPES:
        la, lf, ra, rf = joint_angles(name)
        assert ra == -la and rf == -lf


def test_angles_inside_the_urdf_limits():
    for name in SHAPES:
        la, lf, _, _ = joint_angles(name)
        assert -3.5 <= la <= 0.05       # left arm limits in gripper.xacro
        assert -5.1 <= lf <= 0.05       # left finger limits


def test_fingers_close_the_long_way_round():
    _, lf, _, _ = joint_angles('hold_large')
    assert math.isclose(lf, -1.88 - math.pi)


def test_pose_choice_by_size():
    assert poses_for(0.30) == ('ready_large', 'hold_large')
    assert poses_for(0.10) == ('ready_small', 'hold_small')


def test_unknown_pose_is_refused():
    with pytest.raises(ValueError):
        joint_angles('wave')
