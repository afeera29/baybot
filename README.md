# BayBot – autonomous object delivery (PDE4430 Mobile Robotics)
 
BayBot is a differential-drive robot that finds a **large sphere**, a **small sphere** and a **cylinder** in the `assessment_bay` world and delivers all three into the loading bay, **fully autonomously, from one command**.
 
It uses only its own sensors (LiDAR and camera). It never reads object positions from Gazebo, and it moves objects only by **contact** (pushing and caging, never attaching).
 
**Demo video:** https://youtu.be/VLT-pBAf2NM 
| | |
|---|---|
| Platform | ROS 2 Jazzy, Gazebo Harmonic, Ubuntu 24.04 |
| Result (provided layout) | All 3 objects delivered autonomously in about 12 minutes |
| Tests | 34 unit tests (`colcon test`) |
 
---
 
## 1. Robot design (approach)
 
The design is built around the hardest object, the **0.6 m large sphere**, which rolls away from anything flat.
 
| Version | Idea | What happened |
|---|---|---|
| 1 | Flat push plate | The sphere slid off the side |
| 2 | V-shaped plough | It centred the sphere, but the ball escaped when the robot turned or slowed |
| 3 | V-plough + caging gripper (final) | The object is surrounded on all sides and stays in place while turning |
 
**Final robot:**
- **Chassis** fits inside 0.5 × 0.5 m at spawn. Diff drive: wheel radius 0.06 m, separation 0.35 m.
- **Caging gripper:** two arms (0.47 m) with fingers (0.46 m), hinged at the tips of the V.
  - **Stowed**, they fold flat along the sides, so the robot fits the start square.
  - **Wide pose** for the large sphere; **narrow pose** for the small sphere and the cylinder.
  - The gripper only **surrounds** the object (caging). The object still moves by contact alone.
- **LiDAR** at 0.45 m on a mast, for mapping and localisation.
- **Camera** on a 0.9 m pole, tilted 26° down, to see objects over the plough.
 
## 2. How it works
 
1. **Localise:** AMCL locates the robot on a SLAM map of the arena, built once with SLAM Toolbox.
2. **Survey:** the robot visits lookout points and turns a full circle. Colour detectors (HSV thresholds in OpenCV) find each object in the camera image.
3. **Measure:** each detection is turned into a floor position using the camera height and tilt:
   `distance = (0.9 − object_height) / tan(pitch + atan((row − 240) / f))`. Readings are averaged.
4. **Plan:** for each object, the **carry planner** finds a grab direction and a route on the SLAM map. Every straight leg and every turn is checked against the real outline of the robot, arms, fingers and object, so nothing hits a pillar or a wall. If an object is too boxed in to cage, it first plans plain pushes to free it.
5. **Grab:** Nav2 drives behind the object. The robot lines up with the camera, opens the gripper and closes it **while still moving** (a ball rolls away if the robot stops).
6. **Deliver:** it carries the object caged to its own lane in front of the bay, releases it, and pushes it slowly and straight into the bay. Each object has its own lane so it doesn't knock the others out.
 
## 3. Architecture: nodes, topics and messages
 
| Node | Subscribes | Publishes / uses |
|---|---|---|
| `colour_detector` ×4 (`large_sphere`, `small_sphere`, `cylinder`, `bay_strip`) | `/camera/image_raw` (Image) | `/<name>/target` (Point: x = offset, y = row, z = size; z = 0 means not seen), `~/debug_image` |
| `scan_monitor` | `/scan` (LaserScan) | `/scan_monitor/sectors` (Float32MultiArray: front/left/right/back distances) |
| `align_assist` | `/bay_strip/target`, `/odom` | `/cmd_vel`; service `~/enable` (SetBool) |
| `mission` | `/<name>/target`, `/odom`, `/map` | `/cmd_vel` (TwistStamped), `/gripper_controller/commands` (Float64MultiArray), `/mission/status` (String, JSON); Nav2 action `navigate_to_pose` |
| `dashboard` | `/camera/image_raw`, `/<name>/target`, `/mission/status`, `/odom`, `/scan_monitor/sectors`, `/map` | OpenCV window: camera with detections, object status, robot info, mini-map |
| `teleop` | `/align_assist/active` | `/cmd_vel`, `/gripper_controller/commands` |
 
**ros2_control** (`gz_ros2_control`):
- `diff_drive_controller` turns `/cmd_vel` into wheel speeds and publishes `/odom`.
- `gripper_controller` (`JointGroupPositionController`) moves the 4 gripper joints.
- `joint_state_broadcaster` publishes the joint angles.
 
`ros_gz_bridge` connects `/clock`, `/scan` and the camera between Gazebo and ROS 2.
 
**Reused packages and why:**
- **SLAM Toolbox** (mapping), **AMCL** (localisation on the saved map) and **Nav2** (path planning and obstacle avoidance) are the standard, well-tested ROS 2 tools for these jobs, so I didn't rewrite them.
- **ros2_control** gives realistic wheel and joint control that would transfer to a real robot.
- **OpenCV / cv_bridge** are used for image processing.
 
My own work is the robot model, perception and camera geometry, the gripper, the carry planner, the mission logic and the tools.
 
## 4. Repository structure
 
```
baybot/
├── baybot_description/   URDF (xacro): chassis, wheels, V-plough, gripper, LiDAR, camera; ros2_control config
├── baybot_bringup/       launch files (sim, perception, autonomy), bridge config, mission plans (YAML)
├── baybot_navigation/    saved SLAM map, SLAM Toolbox / AMCL / Nav2 settings and launch files
└── baybot_tools/         Python nodes: detectors, scan monitor, align assist, teleop, mission, dashboard,
                          carry planner, geometry helpers, unit tests
```
 
## 5. Build and run
 
```bash
# inside ~/baybot_ws/src, next to the assessment_bay package
cd ~/baybot_ws
colcon build --symlink-install
source install/setup.bash
```
 
**Fully autonomous run (one command):**
```bash
ros2 launch baybot_bringup autonomy.launch.py
```
This starts Gazebo, the robot, navigation, perception, the dashboard and the mission in order.
 
Options:
- `rviz:=true` shows the map and paths in RViz.
- `headless:=true` runs without the Gazebo window.
- `only:=large_sphere` delivers one object only.
- `layout:=random seed:=1` uses a random object layout (see Limitations).
 
**Manual driving and gripper (teleop):**
```bash
ros2 launch baybot_bringup sim.launch.py
ros2 run baybot_tools teleop
```
Keys:
- `w a s d` drive; `space` stops; `1 2 3` choose the speed mode.
- `o` / `p` open the gripper wide / narrow; `c` closes it; `r` releases; `t` stows.
- `g` starts assisted alignment with the bay strip (first run `ros2 launch baybot_bringup perception.launch.py` in another terminal).
 
**Tests:**
```bash
colcon test --packages-select baybot_tools && colcon test-result --verbose
```
 
## 6. Results
 
| Layout | Result |
|---|---|
| Provided layout | All 3 objects delivered autonomously, about 12 min (see video) |
| Random layouts (extension) | 1–2 of 3 objects per test run |
 
**Limitations and future work:** on random layouts, objects that spawn tight against a wall, especially in the narrow gap behind the bay, can't be reached from behind by a pushing robot. The planner detects this and skips the object safely instead of crashing. Future work: a hook to pull objects away from walls, and better recovery if localisation drifts after contact.
 
## 7. Development process (git)
 
The project was built in steps, with a commit for each logical change:
1. Robot model
2. Teleoperation and sensors
3. Perception
4. Assisted alignment
5. Full autonomy
6. Any-layout planning
 
Each strand was developed on its own branch and merged into `main` when it worked:
- `feature/perception`
- `feature/align-assist`
- `feature/autonomy`
- `feature/general-layout`
 
 
