"""scan_monitor.py - summarise the LiDAR scan as four distances, for teleoperation.

Watching 360 red dots in RViz while driving is hard. This node reduces the scan
to the nearest obstacle in four sectors around the robot and warns when the
robot is about to touch something at its sides or back.

Subscribes:
  /scan                    sensor_msgs/msg/LaserScan
Publishes:
  /scan_monitor/sectors    std_msgs/msg/Float32MultiArray
                           data = [front, left, right, back] in metres (inf = nothing in range)
Parameters:
  front_half_angle_deg (default 20)   width of the front sector each side of straight ahead
  side_half_angle_deg  (default 30)   width of the left/right/back sectors
  warn_distance        (default 0.30) warn when the sides or back are closer than this (m)

Plot it outside Gazebo with:
  ros2 run rqt_plot rqt_plot /scan_monitor/sectors/data[0] /scan_monitor/sectors/data[3]

The front is not warned about: while pushing, the object is in front on purpose.
"""
import math

import rclpy
from rclpy.node import Node
from rclpy.parameter import Parameter
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import LaserScan
from std_msgs.msg import Float32MultiArray

SECTOR_NAMES = ('front', 'left', 'right', 'back')


def sector_minimum(scan, centre_deg, half_width_deg):
    """Nearest valid range within +/- half_width_deg of centre_deg (0 = straight ahead).

    Readings outside [range_min, range_max] or not finite are ignored.
    Returns math.inf if there is no valid reading in the sector.
    """
    nearest = math.inf
    for i, distance in enumerate(scan.ranges):
        if not math.isfinite(distance) or not scan.range_min <= distance <= scan.range_max:
            continue
        angle_deg = math.degrees(scan.angle_min + i * scan.angle_increment)
        # smallest signed difference between the two angles, in -180..180
        diff = (angle_deg - centre_deg + 180.0) % 360.0 - 180.0
        if abs(diff) <= half_width_deg:
            nearest = min(nearest, distance)
    return nearest


class ScanMonitor(Node):
    """Publishes the nearest distance in front, left, right and back sectors."""

    def __init__(self):
        super().__init__('scan_monitor',
                         parameter_overrides=[Parameter('use_sim_time', Parameter.Type.BOOL, True)])
        self.front_half = self.declare_parameter('front_half_angle_deg', 20.0).value
        self.side_half = self.declare_parameter('side_half_angle_deg', 30.0).value
        self.warn_distance = self.declare_parameter('warn_distance', 0.30).value

        self.pub = self.create_publisher(Float32MultiArray, '/scan_monitor/sectors', 10)
        self.create_subscription(LaserScan, '/scan', self.on_scan, qos_profile_sensor_data)
        self.latest = None
        # Print a summary once a second rather than at the scan rate (10 Hz)
        self.create_timer(1.0, self.print_summary)

    def on_scan(self, scan):
        """Reduce one scan to four numbers and publish them."""
        front = sector_minimum(scan, 0.0, self.front_half)
        left = sector_minimum(scan, 90.0, self.side_half)
        right = sector_minimum(scan, -90.0, self.side_half)
        back = sector_minimum(scan, 180.0, self.side_half)
        self.latest = (front, left, right, back)
        self.pub.publish(Float32MultiArray(data=[float(d) for d in self.latest]))

    def print_summary(self):
        """Log the four distances, and a warning if a side or the back is too close."""
        if self.latest is None:
            self.get_logger().info('Waiting for /scan ...', throttle_duration_sec=5.0)
            return
        text = ' | '.join(f'{name} {dist:4.2f} m' for name, dist in zip(SECTOR_NAMES, self.latest))
        self.get_logger().info(text)
        for name, dist in zip(SECTOR_NAMES[1:], self.latest[1:]):
            if dist < self.warn_distance:
                self.get_logger().warn(f'Close to something on the {name}: {dist:.2f} m')


def main(args=None):
    """Entry point for `ros2 run baybot_tools scan_monitor`."""
    rclpy.init(args=args)
    node = ScanMonitor()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()