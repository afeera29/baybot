"""Tests for carry_planner (no ROS needed): run with colcon test."""
import math

import numpy as np

from baybot_tools.carry_planner import POSES, CarryPlanner, body_points

# The assessment_bay arena, from its world file: walls at +/-3.95, nine pillars, bay walls
PILLARS = [(-1.5, 1.2, .15), (1.0, -1.5, .25), (1.8, 1.0, .10), (-1.2, -0.8, .175), (-2.6, 0.6, .2),
           (-2.8, -2.5, .125), (2.5, -2.0, .225), (-0.5, -3.2, .15), (3.0, 1.5, .175)]
BAY = [(-0.55, 2.25, 0.1, 1.3), (0.55, 2.25, 0.1, 1.3), (0.0, 2.85, 1.2, 0.1)]
HOLD_LARGE = 0.09 + 0.3 / math.sin(1.0083)
HOLD_SMALL = 0.09 + 0.1 / math.sin(1.0083)


def arena(others=()):
    """Clearance function for the arena plus extra round objects (x, y, r)."""
    def clear(xs, ys):
        x, y = np.asarray(xs, float), np.asarray(ys, float)
        m = np.minimum(3.95 - np.abs(x), 3.95 - np.abs(y))
        for px, py, r in list(PILLARS) + list(others):
            m = np.minimum(m, np.hypot(x - px, y - py) - r)
        for cx, cy, sx, sy in BAY:
            m = np.minimum(m, np.hypot(np.maximum(np.abs(x - cx) - sx / 2, 0),
                                       np.maximum(np.abs(y - cy) - sy / 2, 0)))
        return m
    return clear


def lane(x, release_y, hold):
    return (x, release_y - hold), (x, release_y - hold - 0.4)


def test_stowed_robot_fits_the_spawn_square():
    pts = body_points(*POSES['stow'])
    assert np.max(np.abs(pts)) <= 0.25


def test_large_sphere_plan_on_the_fixed_layout():
    planner = CarryPlanner(arena([(-2.2, -1.5, 0.1), (-2.5, 2.5, 0.1)]), 0.3, HOLD_LARGE, 0.45)
    goal, pre = lane(0.0, 0.5, HOLD_LARGE)
    plan = planner.plan((2.2, 0.0), goal, pre)
    assert plan is not None
    assert plan['waypoints'][-1] == (round(goal[0], 3), round(goal[1], 3))
    # the last leg points straight at the bay (north)
    (x1, y1), (x2, y2) = plan['waypoints'][-2], plan['waypoints'][-1]
    assert abs(math.atan2(y2 - y1, x2 - x1) - math.pi / 2) < 0.05


def test_small_objects_plan_on_the_fixed_layout():
    for obj, lane_x in (((-2.2, -1.5), -0.18), ((-2.5, 2.5), 0.18)):
        planner = CarryPlanner(arena(), 0.1, HOLD_SMALL, 0.65)
        goal, pre = lane(lane_x, 0.6, HOLD_SMALL)
        assert planner.plan(obj, goal, pre) is not None


def test_legs_through_a_pillar_are_refused():
    planner = CarryPlanner(arena(), 0.3, HOLD_LARGE, 0.45)
    assert not planner.leg_ok((0.0, -1.5), (2.0, -1.5))     # pillar at (1.0, -1.5)
    assert planner.leg_ok((-0.3, 0.0), (0.6, 0.0))          # open floor


def test_boxed_in_sphere_gets_a_push_route_instead():
    # a corner: too tight to cage the large sphere where it is
    planner = CarryPlanner(arena(), 0.3, HOLD_LARGE, 0.45)
    goal, pre = lane(0.0, 0.5, HOLD_LARGE)
    obj = (-2.89, 2.74)
    assert planner.plan(obj, goal, pre) is None
    route = planner.plan_push_route(obj, goal, pre)
    assert route is not None and len(route) >= 2
    end = route[-1]
    assert planner.plan(end, goal, pre) is not None
