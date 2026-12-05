"""sim.launch.py - version 1: start the assessment_bay world and spawn BayBot.

The robot appears on the start pad but cannot drive yet (no controllers).

    ros2 launch baybot_bringup sim.launch.py
"""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import Command
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue

# The start pad in the assessment_bay world: (0, -2.6), facing the bay (+y = 90 degrees)
START_X, START_Y, START_YAW = '0.0', '-2.6', '1.5708'


def generate_launch_description():
    """World + robot description + spawn + clock bridge."""
    desc_pkg = get_package_share_directory('baybot_description')
    bringup_pkg = get_package_share_directory('baybot_bringup')
    world_pkg = get_package_share_directory('assessment_bay')

    xacro_file = os.path.join(desc_pkg, 'urdf', 'baybot.urdf.xacro')
    bridge_config = os.path.join(bringup_pkg, 'config', 'bridge.yaml')
    robot_description = ParameterValue(Command(['xacro ', xacro_file]), value_type=str)

    # 1. The professor's world: Gazebo plus the three objects
    world = IncludeLaunchDescription(PythonLaunchDescriptionSource(
        os.path.join(world_pkg, 'launch', 'assessment_bay.launch.py')))

    # 2. Publishes /robot_description and the TF of every link
    robot_state_publisher = Node(
        package='robot_state_publisher', executable='robot_state_publisher',
        parameters=[{'robot_description': robot_description, 'use_sim_time': True}],
        output='screen')

    # 3. Reads /robot_description and creates the robot in Gazebo on the start pad
    spawn = Node(
        package='ros_gz_sim', executable='create',
        arguments=['-topic', 'robot_description', '-name', 'baybot',
                   '-x', START_X, '-y', START_Y, '-z', '0.05', '-Y', START_YAW],
        output='screen')

    # 4. Bridge: copies the simulation clock from Gazebo to ROS
    bridge = Node(
        package='ros_gz_bridge', executable='parameter_bridge',
        parameters=[{'config_file': bridge_config, 'use_sim_time': True}],
        output='screen')

    return LaunchDescription([world, robot_state_publisher, spawn, bridge])