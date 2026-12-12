"""teleop.py - keyboard driving for BayBot with speed modes and assisted alignment.

Why not teleop_twist_keyboard? Pushing objects into a 1 m opening needs small,
careful corrections. This tool adds:
  - three speed modes (precise / normal / fast), switched with 1, 2, 3
  - hold-to-move: the robot stops by itself shortly after you let go of a key
  - a key (g) that hands control to the align_assist node and back
  - gripper keys that run the safe gripper sequences (see gripper.py)
  - a status line showing the current mode, command and gripper pose

Publishes:
  /cmd_vel                      geometry_msgs/msg/TwistStamped   (20 Hz while you drive)
  /gripper_controller/commands  std_msgs/msg/Float64MultiArray   (when a gripper key is pressed)
Calls (if the align_assist node is running):
  /align_assist/enable   std_srvs/srv/SetBool
Subscribes:
  /align_assist/active   std_msgs/msg/Bool   (to know when the assistant has finished)

Keys:
  w forward    s backward    a turn left    d turn right
  q forward+left    e forward+right
  space / k  stop          1 / 2 / 3  precise / normal / fast
  g  start assisted alignment (any drive key or space takes control back)
  o / p   open the gripper for the large sphere / for a small object
  c       close the gripper (cage the object)
  r       release (open the fingers / arms again)
  t       stow the gripper (folds it back along the sides)
  Ctrl+C  quit (the robot is stopped first)

    ros2 run baybot_tools teleop
"""
import select
import sys
import termios
import tty

import rclpy
import rclpy.duration
from geometry_msgs.msg import TwistStamped
from rclpy.node import Node
from rclpy.parameter import Parameter
from std_msgs.msg import Bool, Float64MultiArray
from std_srvs.srv import SetBool

from baybot_tools.gripper import TOPIC as GRIPPER_TOPIC
from baybot_tools.gripper import joint_angles

# key -> (forward direction, turn direction). Multiplied by the mode's speeds.
DRIVE_KEYS = {
    'w': (1.0, 0.0), 's': (-1.0, 0.0),
    'a': (0.0, 1.0), 'd': (0.0, -1.0),
    'q': (1.0, 0.5), 'e': (1.0, -0.5),
}
STOP_KEYS = (' ', 'k')

# mode name -> (linear speed m/s, angular speed rad/s)
SPEED_MODES = {
    '1': ('precise', 0.08, 0.30),
    '2': ('normal', 0.20, 0.80),
    '3': ('fast', 0.40, 1.50),
}

HELP = """
BayBot teleop
  w/s forward/back   a/d turn   q/e forward + turn
  space or k stop    1/2/3 precise/normal/fast
  g  assisted alignment with the bay opening
  o/p open gripper (large/small)  c close  r release  t stow
  Ctrl+C quit
"""

# Seconds to wait between the steps of a gripper sequence, so the fingers fold
# before the arms swing back (and the arms are out before the fingers close)
GRIPPER_STEP_TIME = 2.5


class Teleop(Node):
    """Turns key presses into velocity commands."""

    def __init__(self):
        super().__init__('baybot_teleop',
                         parameter_overrides=[Parameter('use_sim_time', Parameter.Type.BOOL, True)])
        # How long a key press keeps the robot moving. Longer than the
        # keyboard's auto-repeat delay (~0.5 s), so holding a key is smooth.
        self.key_timeout = self.declare_parameter('key_timeout', 0.6).value

        self.cmd_pub = self.create_publisher(TwistStamped, '/cmd_vel', 10)
        self.assist_client = self.create_client(SetBool, '/align_assist/enable')
        self.create_subscription(Bool, '/align_assist/active', self.on_assist_active, 10)

        self.gripper_pub = self.create_publisher(Float64MultiArray, GRIPPER_TOPIC, 10)
        self.gripper_pose = 'stow'     # the pose last commanded
        self.gripper_size = 'large'    # which ready/hold pair the next c/r uses
        # [(time to send, pose name), ...]; start by holding the gripper stowed,
        # so the arms do not swing loose while driving
        self.gripper_queue = [(self.get_clock().now(), 'stow')]

        self.mode = SPEED_MODES['2']  # start in normal mode
        self.direction = (0.0, 0.0)   # current (forward, turn) direction
        self.last_key_time = None
        self.assist_active = False

    # ---------- commands ----------
    def handle_key(self, key):
        """Update the state for one key press."""
        now = self.get_clock().now()
        if key in SPEED_MODES:
            self.mode = SPEED_MODES[key]
        elif key in DRIVE_KEYS:
            self.stop_assist()  # driving by hand always wins over the assistant
            self.direction = DRIVE_KEYS[key]
            self.last_key_time = now
        elif key in STOP_KEYS:
            self.stop_assist()
            self.direction = (0.0, 0.0)
            self.last_key_time = None
        elif key == 'g':
            self.start_assist()
        elif key in 'opcrt':
            self.gripper_key(key)

    # ---------- gripper ----------
    def gripper_key(self, key):
        """Turn a gripper key into a safe sequence of poses."""
        size = self.gripper_size
        if key in 'op':
            size = 'large' if key == 'o' else 'small'
            self.gripper_size = size
            steps = [f'ready_{size}']
            # switching size while holding: release first
            if self.gripper_pose.startswith('hold'):
                steps = [self.gripper_pose.replace('hold', 'ready')] + steps
        elif key == 'c':
            steps = [f'ready_{size}', f'hold_{size}'] if self.gripper_pose == 'stow' else [f'hold_{size}']
        elif key == 'r':
            steps = [f'ready_{size}']
        else:  # 't': fold the fingers back before the arms swing in
            steps = ['stow']
            if self.gripper_pose.startswith('hold'):
                steps = [self.gripper_pose.replace('hold', 'ready'), 'stow']
        now = self.get_clock().now()
        self.gripper_queue = [(now + rclpy.duration.Duration(seconds=GRIPPER_STEP_TIME * i), pose)
                              for i, pose in enumerate(steps)]

    def send_gripper(self):
        """Send any gripper pose whose time has come (called from update)."""
        now = self.get_clock().now()
        while self.gripper_queue and self.gripper_queue[0][0] <= now:
            _, pose = self.gripper_queue.pop(0)
            self.gripper_pub.publish(Float64MultiArray(data=joint_angles(pose)))
            self.gripper_pose = pose

    def update(self):
        """Publish the current command (called about 20 times a second)."""
        self.send_gripper()
        if self.assist_active:
            return  # align_assist is driving; we must not fight it
        # Hold-to-move: stop once no key has arrived for key_timeout seconds
        if self.last_key_time is not None:
            idle = (self.get_clock().now() - self.last_key_time).nanoseconds * 1e-9
            if idle > self.key_timeout:
                self.direction = (0.0, 0.0)
                self.last_key_time = None
        _, max_lin, max_ang = self.mode
        self.publish(self.direction[0] * max_lin, self.direction[1] * max_ang)

    def publish(self, linear, angular):
        """Send one TwistStamped on /cmd_vel."""
        msg = TwistStamped()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = 'base_link'
        msg.twist.linear.x = float(linear)
        msg.twist.angular.z = float(angular)
        self.cmd_pub.publish(msg)

    # ---------- assisted alignment ----------
    def start_assist(self):
        """Ask align_assist to take over."""
        if not self.assist_client.service_is_ready():
            self.get_logger().warn('align_assist is not running (ros2 launch baybot_bringup perception.launch.py)')
            return
        self.publish(0.0, 0.0)
        self.direction = (0.0, 0.0)
        self.assist_client.call_async(SetBool.Request(data=True))
        self.assist_active = True

    def stop_assist(self):
        """Take control back from align_assist (it stops the robot)."""
        if self.assist_active and self.assist_client.service_is_ready():
            self.assist_client.call_async(SetBool.Request(data=False))
        self.assist_active = False

    def on_assist_active(self, msg):
        """align_assist reports when it stops (finished, target lost, or cancelled)."""
        if not msg.data:
            self.assist_active = False

    def status_line(self):
        """One-line summary for the terminal."""
        name, max_lin, max_ang = self.mode
        if self.assist_active:
            return f'mode {name:8s} | ASSIST driving (any drive key or space to take over)'
        return (f'mode {name:8s} | forward {self.direction[0] * max_lin:+.2f} m/s'
                f' | turn {self.direction[1] * max_ang:+.2f} rad/s | gripper {self.gripper_pose}')


def read_key(timeout):
    """Return one key press, or '' if none arrives within timeout seconds."""
    ready, _, _ = select.select([sys.stdin], [], [], timeout)
    return sys.stdin.read(1) if ready else ''


def main(args=None):
    """Entry point for `ros2 run baybot_tools teleop`."""
    if not sys.stdin.isatty():
        print('teleop needs a real terminal: run it with `ros2 run`, not from a launch file.')
        return
    rclpy.init(args=args)
    node = Teleop()
    saved_terminal = termios.tcgetattr(sys.stdin)
    print(HELP)
    try:
        tty.setcbreak(sys.stdin.fileno())  # read keys one at a time, without Enter
        while rclpy.ok():
            key = read_key(0.05)
            if key == '\x03':  # Ctrl+C
                break
            if key:
                node.handle_key(key.lower())
            node.update()
            rclpy.spin_once(node, timeout_sec=0.0)  # lets service replies arrive
            print('\r' + node.status_line().ljust(78), end='', flush=True)
    except KeyboardInterrupt:
        pass
    finally:
        # Safety: always leave the terminal usable and the robot stopped
        termios.tcsetattr(sys.stdin, termios.TCSADRAIN, saved_terminal)
        try:
            node.stop_assist()
            node.publish(0.0, 0.0)
        except Exception:  # noqa: BLE001 - ROS may already be shut down after Ctrl+C
            pass
        print()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
