cmake_minimum_required(VERSION 3.8)
project(baybot_bringup)

find_package(ament_cmake REQUIRED)

# Nothing to compile: install the launch, config and rviz folders
install(DIRECTORY launch config rviz
  DESTINATION share/${PROJECT_NAME}
)

ament_package()