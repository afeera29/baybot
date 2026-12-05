"""display.launch.py - show BayBot in RViz with no physics.

Use it while editing the URDF. The joint_state_publisher_gui window has a
slider per moving joint, so you can turn the wheels by hand to check them.

    ros2 launch baybot_description display.launch.py
    ros2 launch baybot_description display.launch.py gui:=false
"""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.conditions import IfCondition, UnlessCondition
from launch.substitutions import Command, LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description():
    """Start robot_state_publisher, a joint state publisher and RViz."""
    pkg = get_package_share_directory('baybot_description')
    xacro_file = os.path.join(pkg, 'urdf', 'baybot.urdf.xacro')
    rviz_config = os.path.join(pkg, 'rviz', 'display.rviz')

    # Run xacro when the launch file starts: it turns the .xacro into plain URDF text
    robot_description = ParameterValue(Command(['xacro ', xacro_file]), value_type=str)

    # Use the saved RViz layout if there is one; otherwise RViz opens empty
    rviz_args = ['-d', rviz_config] if os.path.exists(rviz_config) else []

    return LaunchDescription([
        DeclareLaunchArgument('gui', default_value='true',
                              description='Show the joint slider window'),

        # Publishes /robot_description and the TF frame of every link
        Node(package='robot_state_publisher', executable='robot_state_publisher',
             parameters=[{'robot_description': robot_description}], output='screen'),

        # No simulation here, so something must publish wheel angles: sliders or zeros
        Node(package='joint_state_publisher_gui', executable='joint_state_publisher_gui',
             condition=IfCondition(LaunchConfiguration('gui'))),
        Node(package='joint_state_publisher', executable='joint_state_publisher',
             condition=UnlessCondition(LaunchConfiguration('gui'))),

        Node(package='rviz2', executable='rviz2', arguments=rviz_args, output='screen'),
    ])