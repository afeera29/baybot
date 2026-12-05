cmake_minimum_required(VERSION 3.8)
project(baybot_description)

find_package(ament_cmake REQUIRED)

# Nothing to compile. Copy these folders into install/share/baybot_description
# so launch files and $(find baybot_description) can find them.
install(DIRECTORY urdf launch config rviz
  DESTINATION share/${PROJECT_NAME}
)

ament_package()