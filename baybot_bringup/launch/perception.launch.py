"""perception.launch.py - start BayBot's sensing nodes.

Run it in a second terminal while sim.launch.py is running:

    ros2 launch baybot_bringup perception.launch.py
"""
from launch import LaunchDescription
from launch_ros.actions import Node


def generate_launch_description():
    """Build the list of perception nodes."""
    return LaunchDescription([
        # nearest distance front/left/right/back from the LiDAR
        Node(package='baybot_tools', executable='scan_monitor', output='screen'),

        # the yellow strip; whole_mask because an object in the plough can split it in two
        Node(package='baybot_tools', executable='colour_detector', name='bay_strip',
             parameters=[{'colour': 'yellow', 'whole_mask': True}], output='screen'),
    ])