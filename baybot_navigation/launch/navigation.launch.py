"""navigation.launch.py - localise BayBot on the saved map and start Nav2.

Start the simulation first, without its own RViz:
    ros2 launch baybot_bringup sim.launch.py spawn_objects:=false rviz:=false
Then:
    ros2 launch baybot_navigation navigation.launch.py              # maps/bay_map.yaml
    ros2 launch baybot_navigation navigation.launch.py map:=other.yaml

nav2_bringup's bringup_launch.py starts map_server + AMCL (where am I on the map?)
and the navigation servers (planner, controller, behaviours, ...), all configured
from config/nav2_params.yaml. Test it in RViz with the "2D Goal Pose" button.
(Pattern from the PDE4430 PushBot repository.)
"""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration, PythonExpression
from launch_ros.actions import Node


def generate_launch_description():
    """Nav2 bringup with BayBot's map and parameters, plus RViz."""
    pkg = get_package_share_directory('baybot_navigation')
    nav2_bringup = get_package_share_directory('nav2_bringup')
    maps_dir = os.path.join(pkg, 'maps', '')

    map_arg = LaunchConfiguration('map')
    # map:=bay_map.yaml (a file in maps/) or a full path
    map_file = PythonExpression([
        "'", map_arg, "' if '/' in '", map_arg, "' else '", maps_dir, "' + '", map_arg, "'"
    ])

    return LaunchDescription([
        DeclareLaunchArgument('map', default_value='bay_map.yaml',
                              description='Map yaml: a name in baybot_navigation/maps or a full path'),
        DeclareLaunchArgument('params_file',
                              default_value=os.path.join(pkg, 'config', 'nav2_params.yaml'),
                              description='Nav2 parameter file'),
        DeclareLaunchArgument('rviz', default_value='true', description='Start RViz'),
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(os.path.join(nav2_bringup, 'launch', 'bringup_launch.py')),
            launch_arguments={
                'map': map_file,
                'params_file': LaunchConfiguration('params_file'),
                'use_sim_time': 'true',
                'autostart': 'true',
                'slam': 'False',
            }.items(),
        ),
        Node(package='rviz2', executable='rviz2',
             arguments=['-d', os.path.join(pkg, 'rviz', 'nav.rviz')],
             parameters=[{'use_sim_time': True}],
             condition=IfCondition(LaunchConfiguration('rviz'))),
    ])