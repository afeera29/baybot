"""setup.py - tells colcon how to install the baybot_tools Python package."""
from setuptools import setup

PACKAGE = 'baybot_tools'

setup(
    name=PACKAGE,
    version='0.1.0',
    packages=[PACKAGE],
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + PACKAGE]),
        ('share/' + PACKAGE, ['package.xml']),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='Afeera Firdoose',
    maintainer_email='afeerafirdoose29@gmail.com',
    description='Teleop, LiDAR monitor, colour detection, gripper, mission and dashboard for BayBot',
    license='MIT',
    tests_require=['pytest'],
    entry_points={
        # `ros2 run baybot_tools <name>` runs the function after the colon
        'console_scripts': [
            'teleop = baybot_tools.teleop:main',
            'scan_monitor = baybot_tools.scan_monitor:main',
            'colour_detector = baybot_tools.colour_detector:main',
            'align_assist = baybot_tools.align_assist:main',
            'mission = baybot_tools.mission:main',
            'dashboard = baybot_tools.dashboard:main',
        ],
    },
)
