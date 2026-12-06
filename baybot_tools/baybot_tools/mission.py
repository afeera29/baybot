"""mission.py - fully autonomous delivery of all three objects into the bay.

For each object in the plan (large sphere first) the robot:
  1. GO TO VIEWPOINT  Nav2 drives to a planned point to look for the object
  2. SEARCH           turns until the colour detector sees it, then measures
                      where it is from the camera image (no ground truth)
  3. for each leg of the planned route:
       GET BEHIND     Nav2 drives to a point behind the object, facing the leg
                      target (via a side point if the path would cross the object)
       CAPTURE        drives slowly forward onto the object, steering with the camera
       PUSH           pushes it in a straight line to the leg target (AMCL pose)
       BACK OFF       reverses a little
  4. FINAL            gets behind it facing the bay, captures it, then hands over
                      to align_assist (camera-guided push through the opening)

Needs running: the simulation, navigation.launch.py (map + AMCL + Nav2) and
perception.launch.py (detectors + align_assist). Do NOT run teleop at the same
time: it publishes zero velocities that would fight the mission.

    ros2 run baybot_tools mission
    ros2 run baybot_tools mission --ros-args -p only:=large_sphere     # one object

The robot's position comes from AMCL (LiDAR on the SLAM map); object positions
come from the camera. Gazebo ground-truth topics are never used.
"""
import math
import os
import threading
import time

import rclpy
import yaml
from ament_index_python.packages import get_package_share_directory
from geometry_msgs.msg import Point, PoseStamped, TwistStamped
from nav2_simple_commander.robot_navigator import BasicNavigator, TaskResult
from rcl_interfaces.srv import SetParameters
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from rclpy.parameter import Parameter
from std_msgs.msg import Bool
from std_srvs.srv import SetBool
from tf2_ros import Buffer, TransformException, TransformListener

from baybot_tools.mission_geometry import (behind_pose, hold_distance, map_to_world,
                                           object_from_detection, path_passes_near,
                                           push_command, side_waypoint, world_to_map)

# Camera numbers: must match camera.xacro (camera 0.07 m behind base_footprint)
CAMERA = {'x': -0.07, 'height': 0.90, 'pitch': 0.45, 'hfov': 1.3,
          'width': 640, 'height_px': 480}


class MissionAborted(Exception):
    """Raised when a step cannot be completed."""


def yaw_from_quaternion(q):
    """Heading (rad) from a quaternion."""
    return math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))


class MissionIO(Node):
    """Sensors and actuators for the mission: spun in a background thread."""

    def __init__(self, detectors):
        super().__init__('mission',
                         parameter_overrides=[Parameter('use_sim_time', Parameter.Type.BOOL, True)])
        self.plan_file = self.declare_parameter('plan_file', '').value
        self.only = self.declare_parameter('only', '').value

        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)
        self.cmd_pub = self.create_publisher(TwistStamped, '/cmd_vel', 10)

        self.targets = {}  # detector name -> latest Point
        for name in detectors:
            self.create_subscription(Point, f'/{name}/target',
                                     lambda msg, n=name: self.targets.__setitem__(n, msg), 10)

        self.align_enable = self.create_client(SetBool, '/align_assist/enable')
        self.align_params = self.create_client(SetParameters, '/align_assist/set_parameters')
        self.align_active = False
        self.create_subscription(Bool, '/align_assist/active', self.on_align_active, 10)

    def on_align_active(self, msg):
        """align_assist reports whether it is currently driving."""
        self.align_active = msg.data

    def pose_map(self):
        """Robot pose (x, y, yaw) in the map frame from TF (AMCL), or None."""
        try:
            t = self.tf_buffer.lookup_transform('map', 'base_footprint', rclpy.time.Time())
        except TransformException:
            return None
        tr = t.transform
        return (tr.translation.x, tr.translation.y, yaw_from_quaternion(tr.rotation))

    def drive(self, linear, angular):
        """Publish one velocity command."""
        msg = TwistStamped()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = 'base_link'
        msg.twist.linear.x = float(linear)
        msg.twist.angular.z = float(angular)
        self.cmd_pub.publish(msg)


class Mission:
    """The mission steps, run in the main thread."""

    def __init__(self, io, nav, plan):
        self.io = io
        self.nav = nav
        self.plan = plan
        self.log = io.get_logger()

    # ---------- helpers ----------
    def pose(self):
        """Robot pose in the WORLD frame (converted from the map frame)."""
        for _ in range(50):
            p = self.io.pose_map()
            if p is not None:
                return map_to_world(p)
            time.sleep(0.1)
        raise MissionAborted('no map -> base_footprint transform (is AMCL running?)')

    def stop(self):
        """Stop the robot."""
        for _ in range(3):
            self.io.drive(0.0, 0.0)
            time.sleep(0.05)

    def wait_future(self, future, timeout):
        """Wait for a service reply (the IO thread processes it)."""
        end = time.time() + timeout
        while not future.done() and time.time() < end:
            time.sleep(0.05)
        return future.result() if future.done() else None

    # ---------- steps ----------
    def go_to(self, world_pose, label):
        """Nav2 to a world pose (x, y, yaw)."""
        mx, my, myaw = world_to_map(world_pose)
        goal = PoseStamped()
        goal.header.frame_id = 'map'
        goal.header.stamp = self.nav.get_clock().now().to_msg()
        goal.pose.position.x, goal.pose.position.y = mx, my
        goal.pose.orientation.z = math.sin(myaw / 2.0)
        goal.pose.orientation.w = math.cos(myaw / 2.0)
        self.log.info(f'Nav2 -> {label} ({world_pose[0]:.2f}, {world_pose[1]:.2f})')
        if not self.nav.goToPose(goal):
            raise MissionAborted(f'Nav2 rejected the goal {label}')
        start = time.time()
        while not self.nav.isTaskComplete():
            if time.time() - start > 90.0:
                self.nav.cancelTask()
                raise MissionAborted(f'Nav2 took too long to reach {label}')
        if self.nav.getResult() != TaskResult.SUCCEEDED:
            raise MissionAborted(f'Nav2 failed to reach {label}')

    def search(self, cfg):
        """Turn until the object is near the image centre; return its world (x, y)."""
        name = cfg['detector']
        turned, last_yaw = 0.0, self.pose()[2]
        self.log.info(f'Searching for {name}')
        while turned < 4.0 * math.pi:
            t = self.io.targets.get(name)
            if t is not None and t.z > 0.0 and abs(t.x) < 0.15:
                break
            self.io.drive(0.0, self.plan['search_turn_speed'])
            time.sleep(0.05)
            yaw = self.pose()[2]
            turned += abs(math.atan2(math.sin(yaw - last_yaw), math.cos(yaw - last_yaw)))
            last_yaw = yaw
        else:
            self.stop()
            raise MissionAborted(f'{name} not found')
        self.stop()
        time.sleep(0.5)  # let the robot settle before measuring
        estimates = []
        for _ in range(10):
            t = self.io.targets.get(name)
            if t is not None and t.z > 0.0:
                est = object_from_detection(self.pose(), t.x, t.y, CAMERA, cfg['target_height'])
                if est is not None:
                    estimates.append(est)
            time.sleep(0.1)
        if not estimates:
            raise MissionAborted(f'could not measure where {name} is')
        x = sum(e[0] for e in estimates) / len(estimates)
        y = sum(e[1] for e in estimates) / len(estimates)
        self.log.info(f'{name} measured at ({x:.2f}, {y:.2f})')
        return (x, y)

    def get_behind(self, obj, target, hold):
        """Nav2 to the push start pose, going around the object if needed."""
        start = behind_pose(obj, target, hold, self.plan['approach_gap'])
        robot = self.pose()
        if path_passes_near(robot[:2], start[:2], obj, 0.6):
            wx, wy = side_waypoint(robot[:2], obj, target)
            self.go_to((wx, wy, start[2]), 'side point')
        self.go_to(start, 'behind the object')

    def capture(self, cfg):
        """Drive forward onto the object, steering to keep it centred while visible."""
        gap = self.plan['approach_gap'] + 0.05
        x0, y0, _ = self.pose()
        end = time.time() + 20.0
        while time.time() < end:
            x, y, _ = self.pose()
            if math.hypot(x - x0, y - y0) >= gap:
                break
            t = self.io.targets.get(cfg['detector'])
            steer = -1.0 * t.x if (t is not None and t.z > 0.0) else 0.0
            self.io.drive(self.plan['capture_speed'], max(-0.3, min(0.3, steer)))
            time.sleep(0.05)
        self.stop()

    def push(self, start, end, hold):
        """Push the captured object in a straight line from start to end."""
        self.log.info(f'Pushing to ({end[0]:.2f}, {end[1]:.2f})')
        deadline = time.time() + 60.0
        while time.time() < deadline:
            lin, ang, done, _ = push_command(self.pose(), start, end, hold, self.plan['push'])
            if done:
                break
            self.io.drive(lin, ang)
            time.sleep(0.05)
        else:
            self.stop()
            raise MissionAborted('push took too long')
        self.stop()

    def back_off(self, distance):
        """Reverse straight for `distance` metres."""
        x0, y0, _ = self.pose()
        end = time.time() + 15.0
        while time.time() < end:
            x, y, _ = self.pose()
            if math.hypot(x - x0, y - y0) >= distance:
                break
            self.io.drive(-0.10, 0.0)
            time.sleep(0.05)
        self.stop()

    def final_push(self, cfg):
        """Hand over to align_assist for the last push through the opening."""
        req = SetParameters.Request()
        req.parameters = [Parameter('push_extra', Parameter.Type.DOUBLE,
                                    float(cfg['push_extra'])).to_parameter_msg()]
        if self.io.align_params.wait_for_service(timeout_sec=5.0):
            self.wait_future(self.io.align_params.call_async(req), 5.0)
        for attempt in range(10):  # the strip can flicker: try a few times
            reply = self.wait_future(self.io.align_enable.call_async(SetBool.Request(data=True)), 5.0)
            if reply is not None and reply.success:
                break
            time.sleep(0.5)
        else:
            raise MissionAborted('align_assist would not start (strip not visible?)')
        self.io.align_active = True
        self.log.info('align_assist is pushing the object into the bay')
        deadline = time.time() + 120.0
        while self.io.align_active and time.time() < deadline:
            time.sleep(0.2)
        if self.io.align_active:
            raise MissionAborted('align_assist did not finish')

    # ---------- one object ----------
    def deliver(self, name):
        """Run all steps for one object."""
        cfg = self.plan['objects'][name]
        hold = hold_distance(cfg['radius'])
        self.log.info(f'===== {name} =====')
        self.go_to(tuple(cfg['viewpoint']), 'viewpoint')
        obj = self.search(cfg)
        targets = [tuple(t) for t in cfg['legs']]
        for target in targets:
            self.get_behind(obj, target, hold)
            self.capture(cfg)
            self.push(obj, target, hold)
            self.back_off(self.plan['backoff_distance'])
            obj = target
        # Final: behind the staging point, facing north (straight at the bay)
        self.get_behind(obj, (obj[0], obj[1] + 1.0), hold)
        self.capture(cfg)
        self.final_push(cfg)
        self.back_off(0.8)
        self.log.info(f'{name}: done')

    def run(self):
        """Deliver every object in the plan's order."""
        names = [self.io.only] if self.io.only else self.plan['order']
        results = {}
        for name in names:
            try:
                self.deliver(name)
                results[name] = 'done'
            except MissionAborted as err:
                self.stop()
                self.log.error(f'{name}: {err}')
                results[name] = f'failed: {err}'
        self.log.info('Mission finished: ' + ', '.join(f'{k} {v}' for k, v in results.items()))


def load_plan(path):
    """Read the mission plan YAML."""
    if not path:
        path = os.path.join(get_package_share_directory('baybot_bringup'), 'config', 'mission_fixed.yaml')
    with open(path, encoding='utf-8') as f:
        return yaml.safe_load(f)


def main(args=None):
    """Entry point for `ros2 run baybot_tools mission`."""
    rclpy.init(args=args)
    # Read the plan first so we know which detector topics to subscribe to
    probe = Node('mission_probe')
    plan_path = probe.declare_parameter('plan_file', '').value
    probe.destroy_node()
    plan = load_plan(plan_path)
    detectors = [plan['objects'][n]['detector'] for n in plan['order']]

    io = MissionIO(detectors)
    executor = MultiThreadedExecutor()
    executor.add_node(io)
    threading.Thread(target=executor.spin, daemon=True).start()

    nav = BasicNavigator()
    nav.set_parameters([Parameter('use_sim_time', Parameter.Type.BOOL, True)])
    io.get_logger().info('Waiting for Nav2 to be active...')
    nav.waitUntilNav2Active(localizer='amcl')

    mission = Mission(io, nav, plan)
    try:
        mission.run()
    except KeyboardInterrupt:
        pass
    finally:
        try:
            mission.stop()
        except Exception:  # noqa: BLE001 - ROS may already be shutting down
            pass
        executor.shutdown()
        io.destroy_node()
        nav.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()