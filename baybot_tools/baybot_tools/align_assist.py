"""align_assist.py - semi-autonomous final approach through the bay opening.

You bring an object (held in the V of the pusher) roughly in front of the bay
by teleop, so the yellow strip is in the camera view, then press `g` in the
teleop window. This node then:

  ALIGN  turns until the strip is centred in the camera image and creeps towards
         it while centred. From the strip's row in the image it works out how
         far away the strip is (flat-floor camera geometry, see strip_distance).
  PUSH   once the strip is handover_distance away (before the large sphere hides
         it), drives straight for that distance + push_extra, holding its
         heading with wheel odometry, so the object ends up inside the bay.
  IDLE   stops and hands control back to teleop.

How far to push: the object's centre must end past y = 1.65 + its radius.
push_extra moves it deeper. Suggested values (tune with bay_checker):
  large sphere  0.20 m   (pushes it near the back wall, leaving room in front)
  small sphere / cylinder  0.07 m
Change it while running:  ros2 param set /align_assist push_extra 0.2

Safety: stops and hands back control if the strip is lost for lost_timeout
seconds, if you press a drive key in teleop (enable=false), or if there is no
odometry. Turning speed is capped by max_turn.

Only the robot's own sensors are used (camera via the bay_strip detector, and
wheel odometry). No Gazebo ground-truth topics.

Subscribes:  /bay_strip/target  geometry_msgs/msg/Point   (from colour_detector)
             /odom              nav_msgs/msg/Odometry
Publishes:   /cmd_vel           geometry_msgs/msg/TwistStamped  (only while active)
             ~/active           std_msgs/msg/Bool               (/align_assist/active)
Service:     ~/enable           std_srvs/srv/SetBool            (/align_assist/enable)
"""
import math

import rclpy
from geometry_msgs.msg import Point, TwistStamped
from nav_msgs.msg import Odometry
from rcl_interfaces.msg import SetParametersResult
from rclpy.node import Node
from rclpy.parameter import Parameter
from std_msgs.msg import Bool
from std_srvs.srv import SetBool

IDLE, ALIGN, PUSH = 'IDLE', 'ALIGN', 'PUSH'


def clamp(value, limit):
    """Keep value within -limit .. +limit."""
    return max(-limit, min(limit, value))


def yaw_from_quaternion(q):
    """Heading (rotation about z) in radians from a geometry_msgs Quaternion."""
    return math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))


def angle_difference(a, b):
    """a - b, wrapped to -pi .. pi."""
    return (a - b + math.pi) % (2.0 * math.pi) - math.pi


def strip_distance(row, cam):
    """Horizontal distance (m) from the camera to a point on the floor seen at `row`.

    row  0 (top of image) .. 1 (bottom), as published by colour_detector.
    cam  dict with height (m), pitch (rad, positive = down), hfov (rad),
         width and height_px (image size in pixels).

    The pixel's angle below the camera's centre line is atan((v - centre) / f),
    where f = (width / 2) / tan(hfov / 2) is the focal length in pixels.
    Add the camera's tilt to get the angle below horizontal; then
    distance = camera height / tan(angle). Returns math.inf above the horizon.
    """
    focal = (cam['width'] / 2.0) / math.tan(cam['hfov'] / 2.0)
    v = row * cam['height_px']
    below_horizontal = cam['pitch'] + math.atan((v - cam['height_px'] / 2.0) / focal)
    if below_horizontal <= 0.0:
        return math.inf
    return cam['height'] / math.tan(below_horizontal)


def align_step(offset, p):
    """One ALIGN decision from the strip's horizontal offset (-1 left .. +1 right).

    Returns (linear m/s, angular rad/s).
    """
    # Strip to the right (offset > 0) -> turn right, which is negative angular.z
    angular = clamp(-p['turn_gain'] * offset, p['max_turn'])
    # Creep forward only when nearly centred, so the robot does not drift sideways
    linear = p['approach_speed'] if abs(offset) < p['align_tolerance'] else 0.0
    return linear, angular


class AlignAssist(Node):
    """State machine: IDLE -> ALIGN -> PUSH -> IDLE."""

    def __init__(self):
        super().__init__('align_assist',
                         parameter_overrides=[Parameter('use_sim_time', Parameter.Type.BOOL, True)])
        declare = lambda name, default: self.declare_parameter(name, default).value  # noqa: E731
        self.p = {
            'turn_gain': declare('turn_gain', 1.2),
            'max_turn': declare('max_turn', 0.4),
            'align_tolerance': declare('align_tolerance', 0.05),
            'approach_speed': declare('approach_speed', 0.10),
            'handover_distance': declare('handover_distance', 2.0),
            'push_extra': declare('push_extra', 0.10),
            'push_speed': declare('push_speed', 0.12),
            'heading_gain': declare('heading_gain', 2.0),
            'lost_timeout': declare('lost_timeout', 2.0),
        }
        # Must match camera.xacro and the camera image size
        self.cam = {
            'height': declare('camera_height', 0.90),
            'pitch': declare('camera_pitch', 0.45),
            'hfov': declare('camera_hfov', 1.3),
            'width': declare('image_width', 640),
            'height_px': declare('image_height', 480),
        }

        self.cmd_pub = self.create_publisher(TwistStamped, '/cmd_vel', 10)
        self.active_pub = self.create_publisher(Bool, '~/active', 10)
        self.create_subscription(Point, '/bay_strip/target', self.on_strip, 10)
        self.create_subscription(Odometry, '/odom', self.on_odom, 10)
        self.create_service(SetBool, '~/enable', self.on_enable)
        self.add_on_set_parameters_callback(self.on_param_change)
        self.create_timer(0.05, self.control_loop)  # 20 Hz

        self.state = IDLE
        self.strip = None          # latest Point from the detector
        self.last_seen = None      # when the strip was last visible
        self.pose = None           # (x, y, yaw) from odometry
        self.push_start = None     # pose when PUSH began
        self.push_length = 0.0     # metres to drive in PUSH
        self.get_logger().info('Ready. Press g in teleop, or: ros2 service call '
                               '/align_assist/enable std_srvs/srv/SetBool "{data: true}"')

    # ---------- inputs ----------
    def on_strip(self, msg):
        """Store the detector's latest output; z > 0 means the strip is visible."""
        self.strip = msg
        if msg.z > 0.0:
            self.last_seen = self.get_clock().now()

    def on_odom(self, msg):
        """Store the robot's own estimate of its position and heading."""
        pos = msg.pose.pose.position
        self.pose = (pos.x, pos.y, yaw_from_quaternion(msg.pose.pose.orientation))

    def on_param_change(self, params):
        """Allow `ros2 param set` on the tuning values while the node runs."""
        for param in params:
            if param.name in self.p:
                self.p[param.name] = param.value
                self.get_logger().info(f'{param.name} = {param.value}')
        return SetParametersResult(successful=True)

    def on_enable(self, request, response):
        """Service: data=true starts the approach, data=false stops it."""
        if request.data:
            if self.strip is None or self.strip.z <= 0.0:
                response.success = False
                response.message = 'Bay strip not visible: face the bay first'
                self.get_logger().warn(response.message)
                self.set_active(False)
                return response
            if self.pose is None:
                response.success = False
                response.message = 'No odometry on /odom yet'
                self.set_active(False)
                return response
            self.last_seen = self.get_clock().now()
            self.change_state(ALIGN)
        else:
            self.stop('cancelled by the operator')
        response.success = True
        response.message = f'state {self.state}'
        return response

    # ---------- control ----------
    def control_loop(self):
        """Called 20 times a second: decide and send one command."""
        if self.state == ALIGN:
            self.run_align()
        elif self.state == PUSH:
            self.run_push()

    def run_align(self):
        """Centre the strip, creep towards it, and hand over to PUSH when close."""
        lost_for = (self.get_clock().now() - self.last_seen).nanoseconds * 1e-9
        if lost_for > self.p['lost_timeout']:
            self.stop(f'strip lost for {lost_for:.1f} s')
            return
        if self.strip.z <= 0.0:
            self.send(0.0, 0.0)  # briefly lost: wait in place
            return

        distance = strip_distance(self.strip.y, self.cam)
        centred = abs(self.strip.x) < self.p['align_tolerance']
        if centred and distance <= self.p['handover_distance']:
            self.push_start = self.pose
            self.push_length = distance + self.p['push_extra']
            self.get_logger().info(f'Strip {distance:.2f} m ahead: pushing {self.push_length:.2f} m')
            self.change_state(PUSH)
            return
        linear, angular = align_step(self.strip.x, self.p)
        self.send(linear, angular)

    def run_push(self):
        """Drive straight for push_length, holding the starting heading."""
        x0, y0, yaw0 = self.push_start
        x, y, yaw = self.pose
        travelled = math.hypot(x - x0, y - y0)
        if travelled >= self.push_length:
            self.stop(f'pushed {travelled:.2f} m: object should be in the bay')
            return
        angular = clamp(-self.p['heading_gain'] * angle_difference(yaw, yaw0), self.p['max_turn'])
        self.send(self.p['push_speed'], angular)

    # ---------- helpers ----------
    def send(self, linear, angular):
        """Publish one velocity command."""
        msg = TwistStamped()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = 'base_link'
        msg.twist.linear.x = float(linear)
        msg.twist.angular.z = float(angular)
        self.cmd_pub.publish(msg)

    def change_state(self, new_state):
        """Switch state, log it and tell teleop whether this node is driving."""
        self.get_logger().info(f'{self.state} -> {new_state}')
        self.state = new_state
        self.set_active(new_state != IDLE)

    def set_active(self, active):
        """Publish whether this node is currently driving the robot."""
        self.active_pub.publish(Bool(data=active))

    def stop(self, reason):
        """Stop the robot and return to IDLE."""
        if self.state != IDLE:
            self.send(0.0, 0.0)
            self.get_logger().info(f'Stopped: {reason}')
            self.change_state(IDLE)


def main(args=None):
    """Entry point for `ros2 run baybot_tools align_assist`."""
    rclpy.init(args=args)
    node = AlignAssist()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        try:
            node.stop('node shutting down')  # leave the robot stopped
        except Exception:  # noqa: BLE001 - ROS may already be shut down after Ctrl+C
            pass
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()