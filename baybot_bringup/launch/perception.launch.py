"""perception.launch.py - start BayBot's sensing and assistance nodes.

Run it in a second terminal while sim.launch.py is running:

    ros2 launch baybot_bringup perception.launch.py

Starts:
  scan_monitor      nearest distance front/left/right/back from the LiDAR
  bay_strip         colour_detector for the yellow strip (whole_mask: the object can split it;
                    min area 40 px so the thin strip is still found from about 3 m)
  large_sphere      colour_detector for blue
  small_sphere      colour_detector for red
  cylinder          colour_detector for green
  align_assist      camera-guided final push through the opening (teleop key g, or the mission)

Drive with `ros2 run baybot_tools teleop` in another terminal (teleop needs its
own terminal to read the keyboard, so it is not started here).
"""
from launch import LaunchDescription
from launch_ros.actions import Node


def detector(name, colour, whole_mask=False, min_area_px=150):
    """One colour_detector node; its topics are /<name>/target and /<name>/debug_image."""
    return Node(
        package='baybot_tools', executable='colour_detector', name=name,
        parameters=[{'colour': colour, 'whole_mask': whole_mask, 'min_area_px': min_area_px}],
        output='screen',
    )


def generate_launch_description():
    """Build the list of perception nodes."""
    return LaunchDescription([
        Node(package='baybot_tools', executable='scan_monitor', output='screen'),
        detector('bay_strip', 'yellow', whole_mask=True, min_area_px=40),
        detector('large_sphere', 'blue'),
        detector('small_sphere', 'red'),
        detector('cylinder', 'green'),
        # lost_timeout 4 s: ride out brief flickers of the strip far away
        Node(package='baybot_tools', executable='align_assist', output='screen',
             parameters=[{'lost_timeout': 4.0}]),
    ])