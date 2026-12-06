"""colour_detector.py - find one coloured target in the camera image.

One node finds ONE colour. The launch file starts several copies with
different names and colours:
  bay_strip     colour:=yellow   the strip across the bay opening
  large_sphere  colour:=blue
  small_sphere  colour:=red
  cylinder      colour:=green

Subscribes:
  /camera/image_raw          sensor_msgs/msg/Image
Publishes (relative to the node's name, e.g. /bay_strip/target):
  ~/target                   geometry_msgs/msg/Point
        x = horizontal offset, -1 (left) .. +1 (right)
        y = row of the centre, 0 (top of image) .. 1 (bottom); on the floor, bigger = closer
        z = size, fraction of the image covered; 0.0 means NOT SEEN
  ~/debug_image              sensor_msgs/msg/Image (only built when someone watches it)
Parameters:
  colour       (string, default 'yellow')   which colour range from colour_tools
  min_area_px  (int, default 150)           ignore anything smaller (noise)
  whole_mask   (bool, default false)        true = all matching pixels are one target
                                            (used for the strip, which the object can split in two)

This uses only the robot's own camera: no Gazebo ground-truth topics.

    ros2 run baybot_tools colour_detector --ros-args -r __node:=bay_strip -p colour:=yellow
"""
import rclpy
from cv_bridge import CvBridge, CvBridgeError
from geometry_msgs.msg import Point
from rclpy.node import Node
from rclpy.parameter import Parameter
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image

from baybot_tools.colour_tools import (COLOUR_RANGES, colour_mask, describe_blob,
                                       draw_blob, largest_blob, whole_mask_blob)


class ColourDetector(Node):
    """Publishes where the largest blob of one colour is in each camera frame."""

    def __init__(self):
        # This project always runs in Gazebo, so follow the simulation clock
        super().__init__('colour_detector',
                         parameter_overrides=[Parameter('use_sim_time', Parameter.Type.BOOL, True)])
        self.colour = self.declare_parameter('colour', 'yellow').value
        self.min_area = self.declare_parameter('min_area_px', 150).value
        self.whole_mask = self.declare_parameter('whole_mask', False).value
        if self.colour not in COLOUR_RANGES:
            raise ValueError(f'colour must be one of {sorted(COLOUR_RANGES)}, got {self.colour!r}')

        self.bridge = CvBridge()
        self.target_pub = self.create_publisher(Point, '~/target', 10)
        self.debug_pub = self.create_publisher(Image, '~/debug_image', 1)
        self.create_subscription(Image, '/camera/image_raw', self.on_image, qos_profile_sensor_data)
        self.was_seen = None  # remember the last state so we only log changes
        self.get_logger().info(f'Looking for {self.colour} on /camera/image_raw')

    def on_image(self, msg):
        """Process one camera frame."""
        try:
            frame = self.bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
        except CvBridgeError as err:
            self.get_logger().warn(f'Could not convert image: {err}')
            return

        height, width = frame.shape[:2]
        mask = colour_mask(frame, self.colour)
        find = whole_mask_blob if self.whole_mask else largest_blob
        blob = find(mask, self.min_area)

        target = Point()  # all zeros = not seen
        if blob is not None:
            target.x, target.y, target.z = describe_blob(blob, width, height)
        self.target_pub.publish(target)
        self.log_change(blob is not None, target)

        # Building the debug picture costs time, so skip it if nobody is watching
        if self.debug_pub.get_subscription_count() > 0:
            debug = draw_blob(frame, blob, self.colour)
            debug_msg = self.bridge.cv2_to_imgmsg(debug, encoding='bgr8')
            debug_msg.header = msg.header
            self.debug_pub.publish(debug_msg)

    def log_change(self, seen, target):
        """Log only when the target appears or disappears, not every frame."""
        if seen != self.was_seen:
            if seen:
                self.get_logger().info(f'{self.colour} seen (offset {target.x:+.2f})')
            else:
                self.get_logger().info(f'{self.colour} lost')
            self.was_seen = seen


def main(args=None):
    """Entry point for `ros2 run baybot_tools colour_detector`."""
    rclpy.init(args=args)
    node = ColourDetector()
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