"""slam.launch.py - build a map of the empty arena with slam_toolbox.

Start the simulation WITHOUT objects (they would be saved into the map as walls):
    ros2 launch baybot_bringup sim.launch.py spawn_objects:=false rviz:=false
Then:
    ros2 launch baybot_navigation slam.launch.py
Drive around slowly with teleop until the whole arena is mapped, then save:
    cd ~/baybot_ws/src/baybot/baybot_navigation/maps
    ros2 run nav2_map_server map_saver_cli -f bay_map

slam_toolbox is a lifecycle node in Jazzy; its own launch file configures and
activates it, so we include that file and pass our parameters.
(Pattern from the PDE4430 PushBot repository.)
"""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    """slam_toolbox (online async) + RViz showing the map as it grows."""
    pkg = get_package_share_directory('baybot_navigation')
    slam_pkg = get_package_share_directory('slam_toolbox')

    return LaunchDescription([
        DeclareLaunchArgument('params_file',
                              default_value=os.path.join(pkg, 'config', 'slam_params.yaml'),
                              description='slam_toolbox parameter file'),
        DeclareLaunchArgument('rviz', default_value='true', description='Start RViz'),
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(
                os.path.join(slam_pkg, 'launch', 'online_async_launch.py')),
            launch_arguments={
                'slam_params_file': LaunchConfiguration('params_file'),
                'use_sim_time': 'true',
            }.items(),
        ),
        Node(package='rviz2', executable='rviz2',
             arguments=['-d', os.path.join(pkg, 'rviz', 'nav.rviz')],
             parameters=[{'use_sim_time': True}],
             condition=IfCondition(LaunchConfiguration('rviz'))),
    ])