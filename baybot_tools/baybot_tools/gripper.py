"""gripper.py - named poses for BayBot's caging gripper (no ROS needed to import).

The gripper has four position-controlled joints (urdf/gripper.xacro), commanded
on /gripper_controller/commands as a std_msgs/msg/Float64MultiArray in this order:
    [left_arm_joint, left_finger_joint, right_arm_joint, right_finger_joint]

Angles are easier to think about as directions, so each pose is written as:
    arm     the LEFT arm's direction from straight ahead (rad, + = outward)
    finger  the LEFT finger's angle relative to its arm (rad; pi = folded back along the arm)
The right side is the mirror image. Joint angle 0 = folded back, because the
joints are mounted turned by pi (see gripper.xacro).

Poses (in the order they are used):
    stow          folded along the sides; robot fits 0.5 m x 0.5 m (spawn, driving, Nav2)
    ready_large   arms swung out 38 deg, fingers folded: wide mouth for the large sphere
    hold_large    fingers swung round in front of the large sphere: it is caged
    ready_small   arms 11 deg outward: mouth for the small sphere / cylinder
    hold_small    arms 17 deg inward: the small object cannot escape (front gap 0.17 m)

Always go ready -> hold -> ready -> stow: the fingers must fold before the arms
swing back, and must only close once the arms are out.
"""
import math

TOPIC = '/gripper_controller/commands'
JOINTS = ['left_arm_joint', 'left_finger_joint', 'right_arm_joint', 'right_finger_joint']

# name -> (left arm direction, left finger angle relative to the arm), in radians
SHAPES = {
    'stow': (math.pi, math.pi),
    'ready_large': (0.66, math.pi),
    'hold_large': (0.66, -1.88),
    'ready_small': (0.20, math.pi),
    'hold_small': (-0.30, math.pi),
}


def joint_angles(name):
    """Joint commands [left arm, left finger, right arm, right finger] for a named pose.

    The joints are mounted turned by pi, so joint angle = direction - pi.
    The fingers turn the long way round (outside the object), which is why the
    closed finger angle is -1.88 - pi = -5.02 rad rather than a short turn.
    """
    if name not in SHAPES:
        raise ValueError(f'unknown gripper pose {name!r}; choose from {sorted(SHAPES)}')
    arm, finger = SHAPES[name]
    left_arm = arm - math.pi
    left_finger = finger - math.pi
    return [left_arm, left_finger, -left_arm, -left_finger]


def poses_for(radius):
    """(ready, hold) pose names for an object of this radius (m)."""
    return ('ready_large', 'hold_large') if radius > 0.2 else ('ready_small', 'hold_small')
