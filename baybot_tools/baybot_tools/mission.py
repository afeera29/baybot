"""mission.py - fully autonomous delivery of all three objects into the bay.

For each object in the plan (large sphere first) the robot:
  1. GO TO VIEWPOINT  Nav2 drives to a planned point (gripper stowed)
  2. SEARCH           turns until the colour detector sees the object, then
                      measures where it is from the camera image (no ground truth)
  3. GET BEHIND       Nav2 drives to a point behind the object, facing the first
                      leg (via a side point if the path would cross the object;
                      retries once from further back if Nav2 refuses the goal),
                      then AIMS: turns until the object is dead centre in the
                      camera and measures it again (Nav2 stops up to 0.15 m off)
  4. GRAB             opens the gripper, drives onto the object and closes the
                      gripper WITHOUT stopping (a ball rolls away if the robot slows):
                      the object is caged and cannot roll away
  5. CARRY            for each leg: turns on the spot to face the leg's end, then
                      drives along the line; the caged object goes with the robot
  6. RELEASE          turns to face the bay, opens and stows the gripper
  7. FINAL            align_assist pushes the object through the opening (camera)
  8. BACK OFF         reverses, ready for the next object

Needs running: the simulation, navigation.launch.py (map + AMCL + Nav2) and
perception.launch.py (detectors + align_assist). Do NOT run teleop at the same
time: it publishes zero velocities that would fight the mission.

    ros2 launch baybot_bringup autonomy.launch.py                      # everything, one command
    ros2 run baybot_tools mission
    ros2 run baybot_tools mission --ros-args -p only:=large_sphere     # one object
    (only:=all, or leaving it out, delivers every object in the plan's order)

Publishes /mission/status (std_msgs/String, JSON, latched): the current object,
step, gripper pose, measured object positions and per-object results, for the
dashboard node. Speeds and waits come from the plan file (mission_fixed.yaml).

The robot's position comes from AMCL (LiDAR on the SLAM map); object positions
come from the camera. Gazebo ground-truth topics are never used. The gripper
only cages the object: it still moves only because the robot touches it.
"""
import json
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
from nav_msgs.msg import OccupancyGrid
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from std_msgs.msg import Bool, Float64MultiArray, String
from std_srvs.srv import SetBool
from tf2_ros import Buffer, TransformException, TransformListener

from baybot_tools.gripper import TOPIC as GRIPPER_TOPIC
from baybot_tools.gripper import joint_angles, poses_for
from baybot_tools.mission_geometry import (behind_pose, hold_distance, map_to_world,
                                           object_from_detection, path_passes_near,
                                           push_command, side_waypoint, world_to_map)

# Centre of the bay opening (world frame): the robot faces this before releasing
BAY_OPENING = (0.0, 1.6)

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
        self.gripper_pub = self.create_publisher(Float64MultiArray, GRIPPER_TOPIC, 10)
        # Progress for the dashboard (JSON text). Latched, so a dashboard that
        # starts later still gets the latest state.
        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.status_pub = self.create_publisher(String, '/mission/status', latched)
        # The SLAM map from map_server (latched): the general mode plans carry routes on it
        self.map_msg = None
        map_qos = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL,
                             reliability=ReliabilityPolicy.RELIABLE)
        self.create_subscription(OccupancyGrid, '/map', self.on_map, map_qos)

        self.targets = {}  # detector name -> latest Point
        for name in detectors:
            self.create_subscription(Point, f'/{name}/target',
                                     lambda msg, n=name: self.targets.__setitem__(n, msg), 10)

        self.align_enable = self.create_client(SetBool, '/align_assist/enable')
        self.align_params = self.create_client(SetParameters, '/align_assist/set_parameters')
        self.align_active = False
        self.create_subscription(Bool, '/align_assist/active', self.on_align_active, 10)

    def on_map(self, msg):
        """Keep the SLAM map."""
        self.map_msg = msg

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

    def grip(self, pose):
        """Send one named gripper pose (see gripper.py)."""
        self.gripper_pub.publish(Float64MultiArray(data=joint_angles(pose)))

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
        # What the dashboard shows. Positions are in the WORLD frame.
        self.state = {'objects': {}, 'current': '', 'step': 'starting', 'gripper': 'stow',
                      'measured': {}, 'route': [], 'started': time.time(), 'finished': None}

    def report(self, step=None, **changes):
        """Update the mission state, log the step and publish it on /mission/status."""
        if step is not None:
            self.state['step'] = step
            self.log.info(step)
        self.state.update(changes)
        self.io.status_pub.publish(String(data=json.dumps(self.state)))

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
        self.report(f'Nav2 -> {label} ({world_pose[0]:.2f}, {world_pose[1]:.2f})')
        if not self.nav.goToPose(goal):
            raise MissionAborted(f'Nav2 rejected the goal {label}')
        start = time.time()
        while not self.nav.isTaskComplete():
            if time.time() - start > 90.0:
                self.nav.cancelTask()
                raise MissionAborted(f'Nav2 took too long to reach {label}')
        if self.nav.getResult() != TaskResult.SUCCEEDED:
            raise MissionAborted(f'Nav2 failed to reach {label}')

    def search(self, cfg, max_turn=4.0 * math.pi):
        """Turn until the object is near the image centre; return its world (x, y)."""
        name = cfg['detector']
        turned, last_yaw = 0.0, self.pose()[2]
        self.report(f'Searching for {name} with the camera')
        while turned < max_turn:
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
        return self.measure(cfg)

    def measure(self, cfg, settle=0.5):
        """Average 10 camera measurements of the object; return its world (x, y)."""
        name = cfg['detector']
        time.sleep(settle)  # let the robot settle before measuring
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
        self.state['measured'][name] = [round(x, 2), round(y, 2)]
        self.report(f'{name} measured at ({x:.2f}, {y:.2f})')
        return (x, y)

    def aim(self, cfg, obj, tolerance=0.03, timeout=12.0):
        """Turn on the spot until the object is dead centre in the camera, then measure it again.

        Nav2 stops within 0.15 m and 0.25 rad of the goal, which is enough to
        miss a 0.2 m object. Lining up with the camera removes that error.
        Returns the object's freshly measured world (x, y).
        """
        name = cfg['detector']
        self.report(f'Lining up with {name} using the camera')
        self.face(obj)
        centred, unseen_since = 0, None
        deadline = time.time() + timeout
        while time.time() < deadline and centred < 4:
            t = self.io.targets.get(name)
            if t is not None and t.z > 0.0:
                unseen_since = None
                centred = centred + 1 if abs(t.x) < tolerance else 0
                self.io.drive(0.0, max(-0.25, min(0.25, -1.2 * t.x)))
            else:
                self.io.drive(0.0, 0.0)
                unseen_since = unseen_since or time.time()
                if time.time() - unseen_since > 2.0:
                    self.log.warn(f'{name} not in view after Nav2: searching again')
                    return self.search(cfg, max_turn=2.0 * math.pi)
            time.sleep(0.05)
        self.stop()
        try:
            return self.measure(cfg, settle=0.3)
        except MissionAborted:
            return obj

    def get_behind(self, obj, target, hold, gap=None):
        """Nav2 to the push start pose, going around the object if needed.

        If Nav2 refuses the goal (for example it is too close to the object or a
        pillar), try once more from 0.25 m further back.
        """
        gap = self.plan['approach_gap'] if gap is None else gap
        start = behind_pose(obj, target, hold, gap)
        robot = self.pose()
        if path_passes_near(robot[:2], start[:2], obj, 0.6):
            wx, wy = side_waypoint(robot[:2], obj, target)
            self.go_to((wx, wy, start[2]), 'side point')
        try:
            self.go_to(start, 'behind the object')
        except MissionAborted as err:
            self.log.warn(f'{err}: retrying from further back')
            further = behind_pose(obj, target, hold, gap + 0.25)
            self.go_to(further, 'further behind the object')

    def face(self, point):
        """Turn on the spot until the robot faces a world point."""
        deadline = time.time() + 15.0
        while time.time() < deadline:
            x, y, yaw = self.pose()
            wanted = math.atan2(point[1] - y, point[0] - x)
            error = math.atan2(math.sin(wanted - yaw), math.cos(wanted - yaw))
            if abs(error) < 0.05:
                break
            limit = self.plan.get('turn_speed', 0.4)
            self.io.drive(0.0, max(-limit, min(limit, 1.5 * error)))
            time.sleep(0.05)
        self.stop()

    def grip(self, pose, wait=None):
        """Move the gripper to a named pose and wait for it to get there."""
        self.stop()
        self.report(f'Gripper -> {pose}', gripper=pose)
        for _ in range(3):
            self.io.grip(pose)
            time.sleep(0.05)
        time.sleep(self.plan.get('gripper_wait', 2.5) if wait is None else wait)

    def carry(self, target, hold):
        """Turn on the spot to face target, then drive the caged object to it."""
        self.face(target)
        x, y, yaw = self.pose()
        obj = (x + hold * math.cos(yaw), y + hold * math.sin(yaw))
        self.push(obj, target, hold)

    def capture(self, cfg, hold_pose, obj, close_after=0.0, close_time=None):
        """Drive onto the object and close the gripper WITHOUT stopping.

        A ball rolls on by itself as soon as the robot slows down, so the robot
        keeps one steady, slow speed the whole time: it drives onto the object,
        pushes it on for `close_after` metres (room for the fingers to swing round),
        then sends the hold pose and keeps driving for `close_time` seconds while
        the fingers close in front of it. Only then does it stop.
        Steering keeps the object centred in the camera while it is visible.
        """
        if close_time is None:
            close_time = self.plan.get('close_time', 2.5)
        speed = self.plan['capture_speed']
        x0, y0, _ = self.pose()
        if obj is not None:
            # aimed: drive the measured distance until the object sits in the V
            # (its centre `hold` ahead), a little further, then on for close_after
            hold = hold_distance(cfg['radius'])
            reach = max(0.1, math.hypot(obj[0] - x0, obj[1] - y0) - hold) + 0.05 + close_after
        else:
            # not aimed: the robot stopped approach_gap behind the object
            reach = self.plan['approach_gap'] + 0.05 + close_after
        closing_since = None
        end = time.time() + 40.0
        while time.time() < end:
            x, y, _ = self.pose()
            if closing_since is None and math.hypot(x - x0, y - y0) >= reach:
                self.report(f'Closing the gripper on the move ({hold_pose})', gripper=hold_pose)
                closing_since = time.time()
            if closing_since is not None:
                self.io.grip(hold_pose)
                if time.time() - closing_since >= close_time:
                    break
            t = self.io.targets.get(cfg['detector'])
            steer = -0.8 * t.x if (t is not None and t.z > 0.0) else 0.0
            self.io.drive(speed, max(-0.2, min(0.2, steer)))
            time.sleep(0.05)
        else:
            self.stop()
            raise MissionAborted('capture took too long')
        self.stop()

    def push(self, start, end, hold):
        """Push the captured object in a straight line from start to end."""
        self.report(f'Carrying it to ({end[0]:.2f}, {end[1]:.2f})')
        length = math.hypot(end[0] - start[0], end[1] - start[1])
        deadline = time.time() + 60.0
        while time.time() < deadline:
            lin, ang, done, progress = push_command(self.pose(), start, end, hold, self.plan['push'])
            if done:
                break
            # Slow down over the last 0.4 m, so the object is not flung onward
            lin *= max(0.35, min(1.0, (length - progress) / 0.4))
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
            self.io.drive(-self.plan.get('backoff_speed', 0.10), 0.0)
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
        self.report('align_assist is pushing it into the bay')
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
        ready, hold_pose = poses_for(cfg['radius'])
        legs = [tuple(t) for t in cfg['legs']]
        self.state['objects'][name] = 'active'
        self.report(f'===== {name} =====', current=name,
                    route=[list(cfg['viewpoint'][:2])] + [list(t) for t in legs])
        self.grip('stow', wait=0.5)

        # 1-3: find it and get behind it, facing the first leg
        self.go_to(tuple(cfg['viewpoint']), 'viewpoint')
        obj = self.search(cfg)
        gap = float(cfg.get('approach_gap', self.plan['approach_gap']))
        self.get_behind(obj, legs[0], hold, gap)
        aimed = bool(cfg.get('aim', False))
        if aimed:
            obj = self.aim(cfg, obj)

        # 4: grab. Open, then drive onto it and close the fingers on the move
        #    (close_after: push it a little first, so the fingers have room)
        self.grip(ready)
        self.capture(cfg, hold_pose, obj if aimed else None, float(cfg.get('close_after', 0.0)))

        # 5: carry it along the legs
        for target in legs:
            self.carry(target, hold)

        # 6-8: face the bay, let go, and push it in with align_assist
        self.face(BAY_OPENING)
        # Release slowly and in two stages: the fingers must be fully open
        # before the arms swing back, or a finger sweeps across the object
        # and knocks it sideways
        self.grip(ready, wait=2.5)
        self.grip('stow', wait=2.0)
        self.final_push(cfg)
        self.back_off(0.8)
        self.report(f'{name}: done')

    def run(self):
        """Deliver every object in the plan's order."""
        only = self.io.only
        names = [only] if only and only != 'all' else self.plan['order']
        self.report('Mission started', objects={n: 'waiting' for n in names},
                    started=time.time())
        for name in names:
            try:
                self.deliver(name)
                self.state['objects'][name] = 'done'
            except MissionAborted as err:
                self.stop()
                self.log.error(f'{name}: {err}')
                self.state['objects'][name] = f'failed: {err}'
            self.report(current='')
        took = time.time() - self.state['started']
        summary = ', '.join(f'{k} {v}' for k, v in self.state['objects'].items())
        self.report(f'Mission finished in {took / 60:.1f} min: {summary}', finished=time.time())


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
    detectors = list({plan['objects'][n]['detector'] for n in plan['order']} | {'bay_strip'})

    io = MissionIO(detectors)
    executor = MultiThreadedExecutor()
    executor.add_node(io)
    threading.Thread(target=executor.spin, daemon=True).start()

    nav = BasicNavigator()
    nav.set_parameters([Parameter('use_sim_time', Parameter.Type.BOOL, True)])
    io.get_logger().info('Waiting for Nav2 to be active...')
    nav.waitUntilNav2Active(localizer='amcl')

    if plan.get('mode') == 'general':
        from baybot_tools.general_mission import GeneralMission
        mission = GeneralMission(io, nav, plan)
    else:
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
