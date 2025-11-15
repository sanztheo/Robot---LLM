"""
Robot configuration module containing MuJoCo XML model and constants.

This module defines the complete robot arm with gripper, workspace, and
simulation parameters for vision-guided grasping tasks.
"""

# MuJoCo XML model definition
ROBOT_XML = """
<mujoco>
  <option gravity="0 0 -9.8" timestep="0.002"/>

  <compiler angle="radian"/>

  <asset>
    <texture name="grid" type="2d" builtin="checker" width="512" height="512" rgb1=".1 .2 .3" rgb2=".2 .3 .4"/>
    <material name="grid" texture="grid" texrepeat="1 1" texuniform="true" reflectance=".2"/>
    <material name="red" rgba="1 0 0 1"/>
    <material name="blue" rgba="0 0.5 1 1"/>
    <material name="green" rgba="0 1 0.5 1"/>
    <material name="orange" rgba="1 0.5 0 1"/>
    <material name="gray" rgba="0.5 0.5 0.5 1"/>
  </asset>

  <worldbody>
    <light name="light1" pos="0 0 3" dir="0 0 -1"/>
    <light name="light2" pos="1 1 2" dir="-1 -1 -1"/>

    <!-- Cameras -->
    <camera name="eye_in_hand" pos="0 0 0.4" xyaxes="1 0 0 0 1 0" mode="fixed"/>
    <camera name="external" pos="1.5 -1.5 1.5" xyaxes="1 1 0 -0.5 0.5 1"/>

    <!-- Ground -->
    <geom name="floor" type="plane" size="2 2 0.1" material="grid"/>

    <!-- Target cube -->
    <body name="cube" pos="0.3 0.1 0.05">
      <freejoint/>
      <geom name="cube_geom" type="box" size="0.05 0.05 0.05" material="red" mass="0.5" friction="1 0.005 0.0001"/>
      <site name="cube_center" pos="0 0 0" size="0.01"/>
    </body>

    <!-- Robot arm with gripper -->
    <body name="robot_base" pos="0 0 0.05">
      <geom name="base" type="cylinder" size="0.08 0.05" material="gray"/>

      <body name="link1" pos="0 0 0.05">
        <joint name="joint1" type="hinge" axis="0 0 1" range="-3.14 3.14" damping="1.0"/>
        <geom name="link1_geom" type="cylinder" size="0.04 0.15" material="blue" pos="0 0 0.15"/>

        <body name="link2" pos="0 0 0.3">
          <joint name="joint2" type="hinge" axis="0 1 0" range="-1.57 1.57" damping="1.0"/>
          <geom name="link2_geom" type="box" size="0.03 0.03 0.15" material="green" pos="0 0 0.15"/>

          <body name="link3" pos="0 0 0.3">
            <joint name="joint3" type="hinge" axis="0 1 0" range="-1.57 1.57" damping="0.8"/>
            <geom name="link3_geom" type="box" size="0.025 0.025 0.12" material="orange" pos="0 0 0.12"/>

            <body name="wrist" pos="0 0 0.24">
              <joint name="wrist_joint" type="hinge" axis="0 0 1" range="-3.14 3.14" damping="0.5"/>
              <geom name="wrist_geom" type="cylinder" size="0.02 0.03" material="gray"/>

              <body name="gripper_base" pos="0 0 0.03">
                <geom name="gripper_palm" type="box" size="0.03 0.02 0.02" material="gray"/>
                <site name="gripper_center" pos="0 0 0.04" size="0.01"/>

                <!-- Eye-in-hand camera -->
                <camera name="gripper_camera" pos="0 0 0.1" xyaxes="1 0 0 0 1 0" fovy="60"/>

                <body name="left_finger" pos="0 0.025 0.02">
                  <joint name="left_finger_joint" type="slide" axis="0 1 0" range="0 0.05" damping="0.5"/>
                  <geom name="left_finger_geom" type="box" size="0.008 0.015 0.04" material="blue" pos="0 0 0.04"/>
                  <geom name="left_fingertip" type="box" size="0.01 0.01 0.015" material="blue" pos="0 0 0.08" friction="2 0.05 0.01"/>
                </body>

                <body name="right_finger" pos="0 -0.025 0.02">
                  <joint name="right_finger_joint" type="slide" axis="0 1 0" range="-0.05 0" damping="0.5"/>
                  <geom name="right_finger_geom" type="box" size="0.008 0.015 0.04" material="blue" pos="0 0 0.04"/>
                  <geom name="right_fingertip" type="box" size="0.01 0.01 0.015" material="blue" pos="0 0 0.08" friction="2 0.05 0.01"/>
                </body>
              </body>
            </body>
          </body>
        </body>
      </body>
    </body>
  </worldbody>

  <actuator>
    <position name="actuator1" joint="joint1" kp="50" ctrlrange="-3.14 3.14"/>
    <position name="actuator2" joint="joint2" kp="50" ctrlrange="-1.57 1.57"/>
    <position name="actuator3" joint="joint3" kp="50" ctrlrange="-1.57 1.57"/>
    <position name="actuator4" joint="wrist_joint" kp="30" ctrlrange="-3.14 3.14"/>
    <position name="left_gripper" joint="left_finger_joint" kp="100" ctrlrange="0 0.05"/>
    <position name="right_gripper" joint="right_finger_joint" kp="100" ctrlrange="-0.05 0"/>
  </actuator>

  <sensor>
    <framepos name="gripper_pos" objtype="site" objname="gripper_center"/>
    <framepos name="cube_pos" objtype="site" objname="cube_center"/>
  </sensor>
</mujoco>
"""

# Robot kinematic parameters
class RobotKinematics:
    """Robot arm kinematic parameters."""
    LINK1_LENGTH = 0.3
    LINK2_LENGTH = 0.3
    LINK3_LENGTH = 0.27
    BASE_HEIGHT = 0.1

    # Joint limits (radians)
    JOINT1_RANGE = (-3.14, 3.14)
    JOINT2_RANGE = (-1.57, 1.57)
    JOINT3_RANGE = (-1.57, 1.57)
    WRIST_RANGE = (-3.14, 3.14)

    # Gripper parameters
    GRIPPER_OPEN = [0.04, -0.04]
    GRIPPER_CLOSED = [0.005, -0.005]
    GRIPPER_RANGE_LEFT = (0, 0.05)
    GRIPPER_RANGE_RIGHT = (-0.05, 0)


# Simulation settings
class SimulationConfig:
    """Simulation configuration parameters."""
    MAX_STEPS = 3000
    TIMESTEP = 0.002
    VISION_UPDATE_INTERVAL = 50  # Update vision every N steps
    STATUS_UPDATE_INTERVAL = 200  # Print status every N steps
    SLEEP_TIME = 0.001  # Seconds between simulation steps

    # Camera settings
    CAMERA_WIDTH = 224
    CAMERA_HEIGHT = 224
    DEFAULT_CAMERA = "external"

    # Initial robot configuration
    INITIAL_JOINT_POSITIONS = [0.5, 0.3, -0.5, 0.0]
    INITIAL_CUBE_POSITION = [0.3, 0.1, 0.05]
    INITIAL_CUBE_ORIENTATION = [1, 0, 0, 0]


# Grasping task parameters
class GraspingConfig:
    """Grasping behavior configuration."""
    # Distance thresholds (meters)
    APPROACH_THRESHOLD = 0.18
    GRASP_THRESHOLD = 0.12

    # Phase timing (steps)
    INIT_DURATION = 20
    DESCEND_DURATION = 50
    GRASP_DURATION = 80
    LIFT_DURATION = 100
    RETREAT_DURATION = 150

    # Position offsets (meters)
    APPROACH_HEIGHT = 0.15
    GRASP_HEIGHT = 0.08
    LIFT_HEIGHT = 0.35

    # Home position
    HOME_POSITION = [0.2, 0.2, 0.5]


# Sensor names
class SensorNames:
    """MuJoCo sensor identifiers."""
    GRIPPER_POSITION = "gripper_pos"
    CUBE_POSITION = "cube_pos"


# Camera names
class CameraNames:
    """MuJoCo camera identifiers."""
    EXTERNAL = "external"
    GRIPPER_CAMERA = "gripper_camera"
    EYE_IN_HAND = "eye_in_hand"
