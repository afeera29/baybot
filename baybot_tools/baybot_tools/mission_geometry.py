"""mission_geometry.py - plain maths for the autonomous mission (no ROS, unit-tested).

Frames:
  world  the Gazebo arena frame: origin at the arena centre, x east, y north.
         The bay, the pillars and the start pad have fixed world coordinates.
  map    the SLAM map frame. The map was built starting on the start pad, so the
         map origin IS the start pose: world (0, -2.6), facing north (yaw 90 deg).
  A pose is (x, y, yaw) in metres and radians.

Only fixed facts about the arena (where the bay is, the start pad) are used in
world coordinates. Object positions are always measured by the robot's camera.
"""
import math

# The map origin expressed in world coordinates (the start pad).
START_POSE_WORLD = (0.0, -2.6, math.pi / 2)


def wrap(angle):
    """Wrap an angle to -pi .. pi."""
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


def map_to_world(pose, start=START_POSE_WORLD):
    """Convert a map-frame pose (x, y, yaw) to the world frame."""
    sx, sy, syaw = start
    x, y, yaw = pose
    c, s = math.cos(syaw), math.sin(syaw)
    return (sx + c * x - s * y, sy + s * x + c * y, wrap(yaw + syaw))


def world_to_map(pose, start=START_POSE_WORLD):
    """Convert a world-frame pose (x, y, yaw) to the map frame."""
    sx, sy, syaw = start
    x, y, yaw = pose
    dx, dy = x - sx, y - sy
    c, s = math.cos(syaw), math.sin(syaw)
    return (c * dx + s * dy, -s * dx + c * dy, wrap(yaw - syaw))


def hold_distance(radius, apex_x=0.09, arm_yaw=1.0083):
    """How far ahead of base_footprint a round object sits in the V-plough (m).

    A circle of radius r touching both arms of a V with half-angle arm_yaw has
    its centre r / sin(arm_yaw) in front of the apex (see pusher.xacro).
    """
    return apex_x + radius / math.sin(arm_yaw)


def unit(dx, dy):
    """Unit vector in the direction (dx, dy); (0, 0) stays (0, 0)."""
    length = math.hypot(dx, dy)
    if length < 1e-9:
        return 0.0, 0.0
    return dx / length, dy / length


def behind_pose(obj, target, hold, gap):
    """Where the robot must stand to push obj towards target.

    The robot faces from obj towards target and stands hold + gap behind obj,
    so it can drive forward `gap` metres to capture the object in the V.
    Returns a pose (x, y, yaw).
    """
    ux, uy = unit(target[0] - obj[0], target[1] - obj[1])
    back = hold + gap
    return (obj[0] - ux * back, obj[1] - uy * back, math.atan2(uy, ux))


def side_waypoint(robot, obj, target, clearance=0.8):
    """A point beside the object, so the robot drives AROUND it, not through it.

    The LiDAR cannot see the small objects, so Nav2 might plan straight through
    them. Going via a point `clearance` m to the side of the object avoids that.
    Picks the side closer to the robot. Returns (x, y).
    """
    ux, uy = unit(target[0] - obj[0], target[1] - obj[1])
    nx, ny = -uy, ux  # perpendicular to the push direction
    left = (obj[0] + nx * clearance, obj[1] + ny * clearance)
    right = (obj[0] - nx * clearance, obj[1] - ny * clearance)
    d_left = math.hypot(left[0] - robot[0], left[1] - robot[1])
    d_right = math.hypot(right[0] - robot[0], right[1] - robot[1])
    return left if d_left <= d_right else right


def path_passes_near(start, end, point, distance):
    """True if the straight segment start -> end passes within `distance` of point."""
    sx, sy = start
    ex, ey = end
    px, py = point
    dx, dy = ex - sx, ey - sy
    length_sq = dx * dx + dy * dy
    t = 0.0 if length_sq < 1e-12 else max(0.0, min(1.0, ((px - sx) * dx + (py - sy) * dy) / length_sq))
    cx, cy = sx + t * dx, sy + t * dy
    return math.hypot(px - cx, py - cy) < distance


def object_from_detection(robot, offset, row, cam, target_height):
    """Estimate where a detected object is in the world, from one camera image.

    robot          robot pose (x, y, yaw) in the world
    offset, row    from colour_detector: offset -1 (left) .. +1 (right), row 0 (top) .. 1 (bottom)
    cam            dict: x (camera position ahead of base_footprint, m), height (m),
                   pitch (rad, + = down), hfov (rad), width, height_px (pixels)
    target_height  height of the blob's centre above the floor (sphere: its radius;
                   upright cylinder: half its length)
    Returns (x, y) in the world, or None if the blob is above the horizon.
    """
    focal = (cam['width'] / 2.0) / math.tan(cam['hfov'] / 2.0)
    v = row * cam['height_px']
    below_horizontal = cam['pitch'] + math.atan((v - cam['height_px'] / 2.0) / focal)
    drop = cam['height'] - target_height
    if below_horizontal <= 0.0 or drop <= 0.0:
        return None
    ahead = drop / math.tan(below_horizontal)
    # offset > 0 means right of centre, which is a negative (clockwise) bearing
    bearing = -math.atan(offset * math.tan(cam['hfov'] / 2.0))
    x, y, yaw = robot
    cam_x = x + cam['x'] * math.cos(yaw)
    cam_y = y + cam['x'] * math.sin(yaw)
    distance = ahead / math.cos(bearing)
    return (cam_x + distance * math.cos(yaw + bearing),
            cam_y + distance * math.sin(yaw + bearing))


def push_command(robot, start, end, hold, p):
    """One control step while pushing an object in a straight line from start to end.

    The object sits `hold` m ahead of the robot, so the robot follows the same
    line and stops once the OBJECT (not the robot) has reached `end`.
    p: dict with speed, heading_gain, track_gain, max_turn.
    Returns (linear, angular, done, progress) where progress is metres along the line.
    """
    ux, uy = unit(end[0] - start[0], end[1] - start[1])
    length = math.hypot(end[0] - start[0], end[1] - start[1])
    x, y, yaw = robot
    obj_x, obj_y = x + hold * math.cos(yaw), y + hold * math.sin(yaw)
    rel_x, rel_y = obj_x - start[0], obj_y - start[1]
    progress = rel_x * ux + rel_y * uy
    if progress >= length:
        return 0.0, 0.0, True, progress
    cross = rel_x * -uy + rel_y * ux        # + = object left of the line
    heading_error = wrap(math.atan2(uy, ux) - yaw)
    angular = p['heading_gain'] * heading_error - p['track_gain'] * cross
    angular = max(-p['max_turn'], min(p['max_turn'], angular))
    # Slow down while turning hard, so a rolling object stays in the V
    linear = p['speed'] * max(0.3, 1.0 - abs(angular) / p['max_turn'])
    return linear, angular, False, progress