"""Tests for mission_geometry (no ROS needed)."""
import math

from baybot_tools.mission_geometry import (behind_pose, hold_distance, map_to_world,
                                           object_from_detection, path_passes_near,
                                           push_command, side_waypoint, world_to_map)

CAM = {'x': -0.07, 'height': 0.90, 'pitch': 0.45, 'hfov': 1.3, 'width': 640, 'height_px': 480}
PUSH = {'speed': 0.12, 'heading_gain': 1.5, 'track_gain': 2.0, 'max_turn': 0.3}


def close(a, b, tol=1e-6):
    return all(abs(x - y) < tol for x, y in zip(a, b))


def test_map_origin_is_the_start_pad():
    assert close(map_to_world((0.0, 0.0, 0.0)), (0.0, -2.6, math.pi / 2))
    # 1 m forward from the start (map +x) is 1 m north in the world
    assert close(map_to_world((1.0, 0.0, 0.0))[:2], (0.0, -1.6))


def test_world_and_map_round_trip():
    for pose in [(2.2, 0.0, 0.3), (-2.5, 2.5, -2.0), (0.0, 1.6, 1.57)]:
        assert close(map_to_world(world_to_map(pose)), pose)


def test_hold_distance_matches_the_v_geometry():
    assert abs(hold_distance(0.30) - 0.444) < 0.002   # large sphere
    assert abs(hold_distance(0.10) - 0.208) < 0.002   # small sphere / cylinder


def test_behind_pose_faces_the_target():
    x, y, yaw = behind_pose((2.2, 0.0), (0.0, 0.0), hold=0.444, gap=0.45)
    assert close((x, y), (2.2 + 0.894, 0.0), 1e-3)
    assert abs(abs(yaw) - math.pi) < 1e-6           # facing west


def test_side_waypoint_picks_the_nearer_side():
    wp = side_waypoint(robot=(0.0, -2.0), obj=(0.0, 0.0), target=(-2.0, 0.0), clearance=0.8)
    assert close(wp, (0.0, -0.8))


def test_path_passes_near():
    assert path_passes_near((0, -2), (0, 2), (0.1, 0), 0.5)
    assert not path_passes_near((0, -2), (0, 2), (1.0, 0), 0.5)


def test_object_from_detection_inverts_the_camera_model():
    robot = (0.0, -2.6, math.pi / 2)            # on the start pad, facing north
    focal = 320 / math.tan(0.65)
    for true_ahead in (1.0, 2.0, 3.0):
        angle = math.atan((0.90 - 0.30) / true_ahead) - 0.45
        row = (240 + focal * math.tan(angle)) / 480
        est = object_from_detection(robot, 0.0, row, CAM, target_height=0.30)
        assert close(est, (0.0, -2.6 - 0.07 + true_ahead), 1e-6)


def test_object_to_the_right_is_east_when_facing_north():
    est = object_from_detection((0.0, 0.0, math.pi / 2), 0.5, 0.6, CAM, 0.1)
    assert est[0] > 0.0


def test_push_command_drives_along_the_line_and_stops():
    start, end = (2.2, 0.0), (0.0, 0.0)
    robot = (2.2 + 0.444, 0.0, math.pi)          # object at start, facing west
    lin, ang, done, progress = push_command(robot, start, end, 0.444, PUSH)
    assert lin > 0 and abs(ang) < 1e-6 and not done and abs(progress) < 1e-6
    robot = (0.444 - 0.01, 0.0, math.pi)         # object just past the end
    assert push_command(robot, start, end, 0.444, PUSH)[2]


def test_push_command_steers_back_to_the_line():
    start, end = (0.0, 0.0), (0.0, 2.0)          # pushing north
    robot = (0.2, 0.0, math.pi / 2)              # robot (and object) 0.2 m east of the line
    _, ang, _, _ = push_command(robot, start, end, 0.208, PUSH)
    assert ang > 0                               # turn left (west) back to the line