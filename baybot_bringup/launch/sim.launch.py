"""sim.launch.py - start the assessment_bay world and BayBot.

Starts, in order:
  1. Gazebo with the professor's assessment_bay world and the three objects
  2. robot_state_publisher (robot description + TF of every link)
  3. the robot, spawned on the start pad facing the bay
  4. the ros2_control controllers (wheels and gripper), once the robot exists
  5. the ROS <-> Gazebo bridge (clock and sensors)
  6. RViz

    ros2 launch baybot_bringup sim.launch.py
    ros2 launch baybot_bringup sim.launch.py rviz:=false
    ros2 launch baybot_bringup sim.launch.py spawn_objects:=false      # empty arena (SLAM)
    ros2 launch baybot_bringup sim.launch.py layout:=random seed:=42   # other layouts
    ros2 launch baybot_bringup sim.launch.py render_engine:=ogre2      # native Ubuntu only

Drive it from a second terminal:
    ros2 run baybot_tools teleop
"""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription, RegisterEventHandler
from launch.conditions import IfCondition
from launch.event_handlers import OnProcessExit
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import Command, LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue

# The start pad in the assessment_bay world: (0, -2.6), facing the bay (+y = 90 degrees)
START_X, START_Y, START_YAW = '0.0', '-2.6', '1.5708'


def generate_launch_description():
    """Build the list of everything to start."""
    desc_pkg = get_package_share_directory('baybot_description')
    bringup_pkg = get_package_share_directory('baybot_bringup')
    world_pkg = get_package_share_directory('assessment_bay')

    xacro_file = os.path.join(desc_pkg, 'urdf', 'baybot.urdf.xacro')
    bridge_config = os.path.join(bringup_pkg, 'config', 'bridge.yaml')
    rviz_config = os.path.join(bringup_pkg, 'rviz', 'sim.rviz')

    robot_description = ParameterValue(Command(['xacro ', xacro_file]), value_type=str)

    # 1. The professor's world. Our launch arguments are passed straight through.
    world = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            os.path.join(world_pkg, 'launch', 'assessment_bay.launch.py')),
        launch_arguments={
            'render_engine': LaunchConfiguration('render_engine'),
            'spawn_objects': LaunchConfiguration('spawn_objects'),
            'layout': LaunchConfiguration('layout'),
            'seed': LaunchConfiguration('seed'),
            'headless': LaunchConfiguration('headless'),
        }.items(),
    )

    # 2. Robot description and TF
    robot_state_publisher = Node(
        package='robot_state_publisher', executable='robot_state_publisher',
        parameters=[{'robot_description': robot_description, 'use_sim_time': True}],
        output='screen',
    )

    # 3. Spawn on the start pad. z = 0.05 drops it from just above the floor.
    spawn = Node(
        package='ros_gz_sim', executable='create',
        arguments=['-topic', 'robot_description', '-name', 'baybot',
                   '-x', START_X, '-y', START_Y, '-z', '0.05', '-Y', START_YAW],
        output='screen',
    )

    # 4. Controllers. The controller_manager lives inside Gazebo (gz_ros2_control
    #    plugin in the URDF), so the spawners can only run once the robot exists.
    joint_state_broadcaster = Node(
        package='controller_manager', executable='spawner',
        arguments=['joint_state_broadcaster'], output='screen',
    )
    diff_drive_controller = Node(
        package='controller_manager', executable='spawner',
        arguments=['diff_drive_controller', '--controller-ros-args',
                   # rename the controller's topics to the usual /cmd_vel and /odom
                   '-r /diff_drive_controller/cmd_vel:=/cmd_vel '
                   '-r /diff_drive_controller/odom:=/odom'],
        output='screen',
    )
    # Caging gripper: four position-controlled joints (gripper.xacro)
    gripper_controller = Node(
        package='controller_manager', executable='spawner',
        arguments=['gripper_controller'], output='screen',
    )
    start_controllers = RegisterEventHandler(
        OnProcessExit(target_action=spawn,
                      on_exit=[joint_state_broadcaster, diff_drive_controller, gripper_controller]))

    # 5. Bridge: copies the topics listed in config/bridge.yaml from Gazebo to ROS
    bridge = Node(
        package='ros_gz_bridge', executable='parameter_bridge',
        parameters=[{'config_file': bridge_config, 'use_sim_time': True}],
        output='screen',
    )

    # 6. RViz, with the saved layout if there is one
    rviz_args = ['-d', rviz_config] if os.path.exists(rviz_config) else []
    rviz = Node(
        package='rviz2', executable='rviz2', arguments=rviz_args,
        parameters=[{'use_sim_time': True}],
        condition=IfCondition(LaunchConfiguration('rviz')),
    )

    return LaunchDescription([
        DeclareLaunchArgument('rviz', default_value='true', description='Start RViz'),
        DeclareLaunchArgument('render_engine', default_value='ogre',
                              description='ogre (safe in virtual machines) or ogre2'),
        DeclareLaunchArgument('spawn_objects', default_value='true',
                              description='false = empty arena, for SLAM mapping'),
        DeclareLaunchArgument('layout', default_value='fixed', description='fixed or random'),
        DeclareLaunchArgument('seed', default_value='-1', description='seed for layout:=random'),
        DeclareLaunchArgument('headless', default_value='false',
                              description='true = no Gazebo window'),
        world,
        robot_state_publisher,
        spawn,
        start_controllers,
        bridge,
        rviz,
    ])
