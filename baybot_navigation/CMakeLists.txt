cmake_minimum_required(VERSION 3.8)
project(baybot_navigation)

find_package(ament_cmake REQUIRED)

# Nothing to compile: install config, launch, maps and rviz
install(DIRECTORY config launch maps rviz
  DESTINATION share/${PROJECT_NAME}
)

ament_package()