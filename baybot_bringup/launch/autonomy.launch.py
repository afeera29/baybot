"""autonomy.launch.py - the whole autonomous run with ONE command.

Starts, in order (the delays give each part time to come up):
   0 s  simulation: world + BayBot, no objects yet, no RViz   (sim.launch.py)
   8 s  map + AMCL + Nav2                                     (navigation.launch.py)
  12 s  the three objects                                     (assessment_bay spawn_objects)
  14 s  detectors + scan monitor + align_assist               (perception.launch.py)
  15 s  dashboard window: camera, detections, progress, map   (dashboard node)
  18 s  the mission: delivers every object in the plan        (mission node)

    ros2 launch baybot_bringup autonomy.launch.py
    ros2 launch baybot_bringup autonomy.launch.py only:=cylinder        # one object
    ros2 launch baybot_bringup autonomy.launch.py rviz:=true            # also show Nav2 in RViz
    ros2 launch baybot_bringup autonomy.launch.py headless:=true        # no Gazebo window: faster

The mission waits for Nav2 to be active before it moves, so a slow start is safe.
Do not run teleop at the same time. Stop everything with Ctrl+C.
"""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription, TimerAction
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def include(package, launch_file, arguments=None):
    """Include another package's launch file, passing it some arguments."""
    path = os.path.join(get_package_share_directory(package), 'launch', launch_file)
    return IncludeLaunchDescription(PythonLaunchDescriptionSource(path),
                                    launch_arguments=(arguments or {}).items())


def generate_launch_description():
    """Everything for a fully autonomous run, started with timed delays."""
    sim = include('baybot_bringup', 'sim.launch.py', {
        'spawn_objects': 'false',          # objects come later, after the map is up
        'rviz': 'false',
        'headless': LaunchConfiguration('headless'),
    })
    navigation = include('baybot_navigation', 'navigation.launch.py', {
        'rviz': LaunchConfiguration('rviz'),
    })
    objects = include('assessment_bay', 'spawn_objects.launch.py', {
        'layout': LaunchConfiguration('layout'),
        'exit_when_done': 'false',         # 'true' would shut down this whole launch
    })
    perception = include('baybot_bringup', 'perception.launch.py')
    dashboard = Node(package='baybot_tools', executable='dashboard', output='screen',
                     condition=IfCondition(LaunchConfiguration('dashboard')))
    mission = Node(package='baybot_tools', executable='mission', output='screen',
                   parameters=[{'only': LaunchConfiguration('only')}])

    return LaunchDescription([
        DeclareLaunchArgument('only', default_value='all',
                              description='all, or one of large_sphere / small_sphere / cylinder'),
        DeclareLaunchArgument('rviz', default_value='false',
                              description='true = also open RViz with the map and Nav2 paths'),
        DeclareLaunchArgument('dashboard', default_value='true',
                              description='true = open the BayBot dashboard window'),
        DeclareLaunchArgument('headless', default_value='false',
                              description='true = no Gazebo window (the simulation runs faster)'),
        DeclareLaunchArgument('layout', default_value='fixed',
                              description='object layout (the mission plan is for fixed)'),
        sim,
        TimerAction(period=8.0, actions=[navigation]),
        TimerAction(period=12.0, actions=[objects]),
        TimerAction(period=14.0, actions=[perception]),
        TimerAction(period=15.0, actions=[dashboard]),
        TimerAction(period=18.0, actions=[mission]),
    ])
