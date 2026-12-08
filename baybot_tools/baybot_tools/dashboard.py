"""dashboard.py - one window that shows what BayBot sees, knows and is doing.

Left:   the robot's camera, with every colour detection marked on it
        (yellow strip, blue large sphere, red small sphere, green cylinder)
Right:  mission progress (each object waiting / in progress / delivered / failed),
        the current step, gripper pose, speed, LiDAR distances, elapsed time,
        and a map: the SLAM map with the robot (AMCL pose), the measured object
        positions and the planned route.

Everything shown comes from the robot's own sensors and the mission node.
No Gazebo ground-truth topics are used.

Subscribes:
  /camera/image_raw          sensor_msgs/msg/Image
  /<detector>/target         geometry_msgs/msg/Point   (bay_strip, large_sphere, small_sphere, cylinder)
  /mission/status            std_msgs/msg/String       (JSON from mission.py, latched)
  /odom                      nav_msgs/msg/Odometry     (speed)
  /scan_monitor/sectors      std_msgs/msg/Float32MultiArray (front, left, right, back)
  /map                       nav_msgs/msg/OccupancyGrid (latched, from map_server)
  TF map -> base_footprint   (AMCL)

Keys (click the window first):  s = save a screenshot to your home folder,  q = close

    ros2 run baybot_tools dashboard
    ros2 run baybot_tools dashboard --ros-args -p window_x:=0 -p window_width:=1280

Parameters: window_x, window_y (top-left corner, pixels) and window_width. The
default puts the dashboard on the right half of a 1920 x 1080 screen, so the
Gazebo window can sit on the left half.
"""
import json
import math
import os
import time

import cv2
import numpy as np
import rclpy
from cv_bridge import CvBridge, CvBridgeError
from geometry_msgs.msg import Point
from nav_msgs.msg import OccupancyGrid, Odometry
from rclpy.clock import Clock
from rclpy.node import Node
from rclpy.parameter import Parameter
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
from sensor_msgs.msg import Image
from std_msgs.msg import Float32MultiArray, String
from tf2_ros import Buffer, TransformException, TransformListener

from baybot_tools.mission_geometry import map_to_world

WINDOW = 'BayBot mission dashboard'
WIDTH, HEIGHT = 1280, 720
CAM_W, CAM_H = 840, 630          # camera view (4:3), below the 40 px title bar
PANEL_X = CAM_W + 10             # right-hand panel starts here
MAP_SIZE = 300                   # mini-map is MAP_SIZE x MAP_SIZE pixels
ARENA_HALF = 4.2                 # the mini-map shows world x, y in -4.2 .. 4.2 m

# OpenCV colours are BGR
BG = (32, 30, 28)
PANEL = (48, 45, 42)
TEXT = (235, 235, 235)
DIM = (150, 150, 150)
ACCENT = (0, 190, 255)           # amber
GOOD = (90, 200, 90)
BAD = (80, 80, 230)

# detector name -> (label, colour)
DETECTORS = {
    'bay_strip': ('bay strip', (0, 220, 255)),
    'large_sphere': ('large sphere', (255, 120, 40)),
    'small_sphere': ('small sphere', (60, 60, 240)),
    'cylinder': ('cylinder', (60, 200, 60)),
}
STATUS_STYLE = {'waiting': ('waiting', DIM), 'active': ('IN PROGRESS', ACCENT),
                'done': ('DELIVERED', GOOD)}


def yaw_from_quaternion(q):
    """Heading (rad) from a quaternion."""
    return math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))


def put(img, text, org, scale=0.55, colour=TEXT, thickness=1):
    """Draw anti-aliased text."""
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, colour, thickness, cv2.LINE_AA)


def wrap(text, width):
    """Split text into lines of at most `width` characters, at spaces."""
    lines, line = [], ''
    for word in text.split():
        if len(line) + len(word) + 1 > width and line:
            lines.append(line)
            line = word
        else:
            line = f'{line} {word}'.strip()
    return lines + ([line] if line else [])


def world_to_pixel(x, y):
    """World coordinates (m) -> mini-map pixel (col, row); north is up."""
    scale = MAP_SIZE / (2 * ARENA_HALF)
    return int((x + ARENA_HALF) * scale), int((ARENA_HALF - y) * scale)


def render_map(grid):
    """Turn the SLAM OccupancyGrid into a north-up mini-map image (BGR).

    Each mini-map pixel is converted world -> map frame -> grid cell, so it does
    not matter how the map is rotated or where its origin is.
    """
    info = grid.info
    data = np.array(grid.data, dtype=np.int16).reshape(info.height, info.width)
    scale = MAP_SIZE / (2 * ARENA_HALF)
    cols, rows = np.meshgrid(np.arange(MAP_SIZE), np.arange(MAP_SIZE))
    wx = (cols + 0.5) / scale - ARENA_HALF
    wy = ARENA_HALF - (rows + 0.5) / scale
    # world -> map (same maths as mission_geometry.world_to_map, on arrays)
    sx, sy, syaw = map_to_world((0.0, 0.0, 0.0))
    dx, dy = wx - sx, wy - sy
    mx = math.cos(syaw) * dx + math.sin(syaw) * dy
    my = -math.sin(syaw) * dx + math.cos(syaw) * dy
    oyaw = yaw_from_quaternion(info.origin.orientation)
    gx = math.cos(-oyaw) * (mx - info.origin.position.x) - math.sin(-oyaw) * (my - info.origin.position.y)
    gy = math.sin(-oyaw) * (mx - info.origin.position.x) + math.cos(-oyaw) * (my - info.origin.position.y)
    j = np.floor(gx / info.resolution).astype(int)
    i = np.floor(gy / info.resolution).astype(int)
    inside = (i >= 0) & (i < info.height) & (j >= 0) & (j < info.width)
    cell = np.full(wx.shape, -1, dtype=np.int16)
    cell[inside] = data[i[inside], j[inside]]
    img = np.empty((MAP_SIZE, MAP_SIZE, 3), np.uint8)
    img[:] = (70, 66, 62)                      # unknown
    img[cell == 0] = (95, 90, 85)              # free floor
    img[cell >= 50] = (225, 225, 225)          # walls and pillars
    return img


class Dashboard(Node):
    """Collects the latest data and redraws the window 10 times a second."""

    def __init__(self):
        super().__init__('dashboard',
                         parameter_overrides=[Parameter('use_sim_time', Parameter.Type.BOOL, True)])
        self.bridge = CvBridge()
        self.frame = None
        self.targets = {}
        self.status = None
        self.speed = (0.0, 0.0)
        self.sectors = None
        self.map_img = None

        self.create_subscription(Image, '/camera/image_raw', self.on_image, qos_profile_sensor_data)
        for name in DETECTORS:
            self.create_subscription(Point, f'/{name}/target',
                                     lambda msg, n=name: self.targets.__setitem__(n, msg), 10)
        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.create_subscription(String, '/mission/status', self.on_status, latched)
        self.create_subscription(Odometry, '/odom', self.on_odom, 10)
        self.create_subscription(Float32MultiArray, '/scan_monitor/sectors', self.on_sectors, 10)
        map_qos = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL,
                             reliability=ReliabilityPolicy.RELIABLE)
        self.create_subscription(OccupancyGrid, '/map', self.on_map, map_qos)
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)

        # Window placement: by default the RIGHT half of a 1920 x 1080 screen, so
        # Gazebo fits on the left half (Super + Left arrow snaps it there).
        x = self.declare_parameter('window_x', 960).value
        y = self.declare_parameter('window_y', 60).value
        width = self.declare_parameter('window_width', 960).value
        cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO | cv2.WINDOW_GUI_NORMAL)
        cv2.resizeWindow(WINDOW, int(width), int(width * HEIGHT / WIDTH))
        cv2.moveWindow(WINDOW, int(x), int(y))
        # Wall-clock timer: the window must keep redrawing even if sim time stalls
        self.create_timer(0.1, self.redraw, clock=Clock())
        self.get_logger().info('Dashboard open. Keys in the window: s = screenshot, q = close')

    # ---------- inputs ----------
    def on_image(self, msg):
        """Keep the latest camera frame."""
        try:
            self.frame = self.bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
        except CvBridgeError as err:
            self.get_logger().warn(f'Could not convert image: {err}', throttle_duration_sec=5.0)

    def on_status(self, msg):
        """Mission progress, as JSON from mission.py."""
        try:
            self.status = json.loads(msg.data)
        except json.JSONDecodeError:
            pass

    def on_odom(self, msg):
        """Forward and turning speed from wheel odometry."""
        self.speed = (msg.twist.twist.linear.x, msg.twist.twist.angular.z)

    def on_sectors(self, msg):
        """Nearest LiDAR distance front / left / right / back."""
        self.sectors = list(msg.data)

    def on_map(self, msg):
        """Render the SLAM map once, when it arrives."""
        self.map_img = render_map(msg)
        self.get_logger().info('Map received')

    def robot_world(self):
        """Robot pose (x, y, yaw) in the world frame from AMCL, or None."""
        try:
            t = self.tf_buffer.lookup_transform('map', 'base_footprint', rclpy.time.Time())
        except TransformException:
            return None
        tr = t.transform
        return map_to_world((tr.translation.x, tr.translation.y, yaw_from_quaternion(tr.rotation)))

    # ---------- drawing ----------
    def redraw(self):
        """Build the whole window and show it."""
        img = np.empty((HEIGHT, WIDTH, 3), np.uint8)
        img[:] = BG
        self.draw_title(img)
        self.draw_camera(img)
        cv2.rectangle(img, (CAM_W, 40), (WIDTH, HEIGHT), PANEL, -1)
        y = self.draw_objects(img, 70)
        y = self.draw_step(img, y + 10)
        y = self.draw_robot(img, y + 10)
        self.draw_map(img, HEIGHT - MAP_SIZE - 12)
        cv2.imshow(WINDOW, img)
        key = cv2.waitKey(1) & 0xFF
        if key == ord('s'):
            path = os.path.expanduser(time.strftime('~/baybot_dashboard_%Y%m%d_%H%M%S.png'))
            cv2.imwrite(path, img)
            self.get_logger().info(f'Screenshot saved: {path}')
        elif key == ord('q'):
            raise KeyboardInterrupt

    def draw_title(self, img):
        """Top bar: title, overall state and elapsed time."""
        put(img, 'BayBot  |  autonomous delivery', (14, 27), 0.75, TEXT, 2)
        s = self.status
        if s is None:
            state, colour, elapsed = 'waiting for the mission to start...', DIM, 0.0
        elif s.get('finished'):
            state, colour = 'MISSION COMPLETE', GOOD
            elapsed = s['finished'] - s['started']
        else:
            state, colour = 'RUNNING', ACCENT
            elapsed = time.time() - s['started']
        put(img, state, (470, 27), 0.65, colour, 2)
        put(img, f'{int(elapsed // 60):02d}:{int(elapsed % 60):02d}', (WIDTH - 95, 28), 0.8, TEXT, 2)

    def draw_camera(self, img):
        """Camera image with the detections drawn on it."""
        top = 40
        if self.frame is None:
            put(img, 'No camera image yet (/camera/image_raw)', (220, top + CAM_H // 2), 0.7, DIM)
            return
        view = cv2.resize(self.frame, (CAM_W, CAM_H))
        cv2.line(view, (CAM_W // 2, 0), (CAM_W // 2, CAM_H), (200, 200, 200), 1)
        label_y = 24
        for name, (label, colour) in DETECTORS.items():
            t = self.targets.get(name)
            seen = t is not None and t.z > 0.0
            if seen:
                cx, cy = int((t.x + 1.0) / 2.0 * CAM_W), int(t.y * CAM_H)
                radius = max(12, int(math.sqrt(t.z * CAM_W * CAM_H / math.pi)))
                cv2.circle(view, (cx, cy), radius, colour, 2, cv2.LINE_AA)
                cv2.drawMarker(view, (cx, cy), colour, cv2.MARKER_CROSS, 18, 2)
                put(view, label, (cx + 10, cy - radius - 6), 0.55, colour, 2)
            # legend in the corner: which detectors see their target now
            cv2.rectangle(view, (8, label_y - 14), (190, label_y + 6), (20, 20, 20), -1)
            cv2.circle(view, (18, label_y - 4), 6, colour if seen else (90, 90, 90), -1)
            put(view, f'{label}: {"seen" if seen else "-"}', (30, label_y + 1), 0.5,
                TEXT if seen else DIM)
            label_y += 24
        img[top:top + CAM_H, 0:CAM_W] = view
        put(img, 'robot camera (0.9 m pole, tilted 26 deg down)', (10, HEIGHT - 20), 0.5, DIM)

    def draw_objects(self, img, y):
        """One row per object: colour dot, name and status."""
        put(img, 'OBJECTS', (PANEL_X, y), 0.55, DIM)
        y += 26
        objects = (self.status or {}).get('objects') or {n: 'waiting' for n in list(DETECTORS)[1:]}
        for name, state in objects.items():
            label, colour = DETECTORS.get(name, (name, TEXT))
            if state in STATUS_STYLE:
                text, state_colour = STATUS_STYLE[state]
            else:
                text, state_colour = 'FAILED', BAD
            cv2.circle(img, (PANEL_X + 8, y - 5), 7, colour, -1, cv2.LINE_AA)
            put(img, label, (PANEL_X + 24, y), 0.6, TEXT)
            put(img, text, (PANEL_X + 230, y), 0.6, state_colour, 2)
            y += 28
        return y

    def draw_step(self, img, y):
        """The step the mission is on now (wrapped over a few lines)."""
        put(img, 'NOW', (PANEL_X, y), 0.55, DIM)
        y += 24
        step = (self.status or {}).get('step', 'waiting for /mission/status')
        for line in wrap(step, 40)[:3]:
            put(img, line, (PANEL_X, y), 0.55, TEXT)
            y += 22
        return y

    def draw_robot(self, img, y):
        """Gripper pose, speed and LiDAR distances."""
        put(img, 'ROBOT', (PANEL_X, y), 0.55, DIM)
        y += 24
        gripper = (self.status or {}).get('gripper', '-')
        put(img, f'gripper  {gripper}', (PANEL_X, y), 0.55, TEXT)
        y += 22
        put(img, f'speed    {self.speed[0]:+.2f} m/s   turn {self.speed[1]:+.2f} rad/s',
            (PANEL_X, y), 0.55, TEXT)
        y += 22
        if self.sectors and len(self.sectors) == 4:
            text = '  '.join(f'{n} {d:.1f}' if math.isfinite(d) else f'{n} -'
                             for n, d in zip('FLRB', self.sectors))
            put(img, f'LiDAR    {text} m', (PANEL_X, y), 0.55, TEXT)
            y += 22
        return y

    def draw_map(self, img, top):
        """SLAM map with the robot, measured objects, route and bay opening."""
        left = PANEL_X + (WIDTH - PANEL_X - MAP_SIZE) // 2
        if self.map_img is None:
            view = np.empty((MAP_SIZE, MAP_SIZE, 3), np.uint8)
            view[:] = (70, 66, 62)
            put(view, 'waiting for /map', (80, MAP_SIZE // 2), 0.6, DIM)
        else:
            view = self.map_img.copy()
        # bay opening (the yellow strip)
        cv2.line(view, world_to_pixel(-0.5, 1.6), world_to_pixel(0.5, 1.6), (0, 220, 255), 2)
        s = self.status or {}
        route = s.get('route') or []
        if len(route) > 1:
            pts = np.array([world_to_pixel(*p) for p in route], np.int32)
            cv2.polylines(view, [pts], False, ACCENT, 1, cv2.LINE_AA)
        for name, (x, y) in (s.get('measured') or {}).items():
            colour = DETECTORS.get(name, ('', TEXT))[1]
            cv2.circle(view, world_to_pixel(x, y), 5, colour, -1, cv2.LINE_AA)
        robot = self.robot_world()
        if robot is not None:
            x, y, yaw = robot
            tip = world_to_pixel(x + 0.35 * math.cos(yaw), y + 0.35 * math.sin(yaw))
            cv2.circle(view, world_to_pixel(x, y), 7, (255, 200, 80), -1, cv2.LINE_AA)
            cv2.line(view, world_to_pixel(x, y), tip, (255, 255, 255), 2, cv2.LINE_AA)
        img[top:top + MAP_SIZE, left:left + MAP_SIZE] = view
        cv2.rectangle(img, (left, top), (left + MAP_SIZE, top + MAP_SIZE), DIM, 1)
        put(img, 'MAP (SLAM + AMCL)', (PANEL_X, top - 8), 0.5, DIM)


def main(args=None):
    """Entry point for `ros2 run baybot_tools dashboard`."""
    rclpy.init(args=args)
    node = Dashboard()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        cv2.destroyAllWindows()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
