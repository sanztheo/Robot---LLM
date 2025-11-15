"""
Grasping controller module implementing inverse kinematics and state machine.

This module contains the main control logic for vision-guided robotic grasping,
including inverse kinematics computation and state-based action planning.
"""

import numpy as np
import mujoco
from typing import Tuple, Dict, Any

from config.robot_config import (
    RobotKinematics,
    GraspingConfig,
    SensorNames,
    CameraNames
)
from models.vla_model import VisionModel


class GraspingController:
    """
    Vision-Language-Action (VLA) grasping controller.

    Implements state machine for pick-and-place tasks with vision-guided control.
    States: INIT → APPROACH → DESCEND → GRASP → LIFT → RETREAT → COMPLETE
    """

    def __init__(self, model: mujoco.MjModel, data: mujoco.MjData, vision_model: VisionModel):
        """
        Initialize grasping controller.

        Args:
            model: MuJoCo model instance
            data: MuJoCo data instance
            vision_model: Vision model for scene understanding
        """
        self.model = model
        self.data = data
        self.vision_model = vision_model

        # State machine
        self.state = "INIT"
        self.phase_timer = 0

        # Sensor IDs
        self.gripper_sensor_id = mujoco.mj_name2id(
            model,
            mujoco.mjtObj.mjOBJ_SENSOR,
            SensorNames.GRIPPER_POSITION
        )
        self.cube_sensor_id = mujoco.mj_name2id(
            model,
            mujoco.mjtObj.mjOBJ_SENSOR,
            SensorNames.CUBE_POSITION
        )

        # Scene cache
        self.current_scene: Dict[str, Any] = {}

        # Create renderer for vision
        from config.robot_config import SimulationConfig
        self.renderer = mujoco.Renderer(
            model,
            height=SimulationConfig.CAMERA_HEIGHT,
            width=SimulationConfig.CAMERA_WIDTH
        )

    def get_camera_image(self, camera_name: str = CameraNames.EXTERNAL) -> np.ndarray:
        """
        Capture RGB image from specified camera.

        Args:
            camera_name: Name of camera to use

        Returns:
            RGB image array (H, W, 3)
        """
        mujoco.mj_forward(self.model, self.data)
        self.renderer.update_scene(self.data, camera=camera_name)
        rgb = self.renderer.render()
        return rgb

    def get_sensor_data(self) -> Dict[str, Any]:
        """
        Get current sensor readings.

        Returns:
            Dictionary containing gripper position, cube position, and distance
        """
        gripper_pos = self.data.sensordata[
            self.gripper_sensor_id:self.gripper_sensor_id + 3
        ].copy()
        cube_pos = self.data.sensordata[
            self.cube_sensor_id:self.cube_sensor_id + 3
        ].copy()
        distance = np.linalg.norm(gripper_pos - cube_pos)

        return {
            'cube_position': cube_pos,
            'gripper_position': gripper_pos,
            'distance': distance,
            'cube_detected': True
        }

    def update_vision(self) -> None:
        """Update vision-based scene understanding."""
        image = self.get_camera_image(CameraNames.EXTERNAL)
        sensor_data = self.get_sensor_data()
        self.current_scene = self.vision_model.analyze_scene(image, sensor_data)

        if 'vision_description' in self.current_scene:
            print(f"👁️ Vision: {self.current_scene['vision_description']}")

    def inverse_kinematics(self, target_pos: np.ndarray) -> np.ndarray:
        """
        Compute inverse kinematics for target end-effector position.

        Uses geometric IK solution for 3-DOF arm with base rotation.

        Args:
            target_pos: Target position [x, y, z] in meters

        Returns:
            Joint angles [joint1, joint2, joint3, wrist] in radians
        """
        x, y, z = target_pos

        # Base rotation
        joint1 = np.arctan2(y, x)

        # Distance calculations
        r = np.sqrt(x**2 + y**2)
        z_offset = z - RobotKinematics.BASE_HEIGHT

        # Arm link lengths
        L1 = RobotKinematics.LINK1_LENGTH
        L2 = RobotKinematics.LINK2_LENGTH
        L3 = RobotKinematics.LINK3_LENGTH

        # Target distance (with workspace limits)
        d = np.sqrt(r**2 + z_offset**2)
        d = np.clip(d, abs(L1 - L2 - L3) + 0.05, L1 + L2 + L3 - 0.05)

        # Elbow angle (law of cosines)
        cos_angle = (d**2 - L1**2 - L2**2) / (2 * L1 * L2)
        cos_angle = np.clip(cos_angle, -1, 1)
        joint3 = np.pi - np.arccos(cos_angle)

        # Shoulder angle
        alpha = np.arctan2(z_offset, r)
        beta = np.arccos(np.clip((L1**2 + d**2 - L2**2) / (2 * L1 * d), -1, 1))
        joint2 = alpha + beta - np.pi / 2

        return np.array([joint1, joint2, joint3, 0.0])

    def compute_action(self) -> np.ndarray:
        """
        Compute robot action using VLA state machine.

        Returns:
            Control action [joint1, joint2, joint3, wrist, left_gripper, right_gripper]
        """
        from config.robot_config import SimulationConfig

        # Update vision periodically
        if self.phase_timer % SimulationConfig.VISION_UPDATE_INTERVAL == 0:
            self.update_vision()

        # Get current sensor data
        sensor_data = self.get_sensor_data()
        cube_pos = sensor_data['cube_position']
        distance = sensor_data['distance']

        # Default gripper: open
        gripper_action = RobotKinematics.GRIPPER_OPEN

        # State machine execution
        if self.state == "INIT":
            target_joints = self._handle_init_state()
        elif self.state == "APPROACH":
            target_joints = self._handle_approach_state(cube_pos, distance)
        elif self.state == "DESCEND":
            target_joints = self._handle_descend_state(cube_pos, distance)
        elif self.state == "GRASP":
            target_joints, gripper_action = self._handle_grasp_state(cube_pos)
        elif self.state == "LIFT":
            target_joints, gripper_action = self._handle_lift_state(cube_pos)
        elif self.state == "RETREAT":
            target_joints, gripper_action = self._handle_retreat_state()
        else:  # COMPLETE
            target_joints = self.data.qpos[:4].copy()
            gripper_action = RobotKinematics.GRIPPER_CLOSED

        self.phase_timer += 1

        # Combine joint and gripper actions
        action = np.concatenate([target_joints, gripper_action])
        return action

    def _handle_init_state(self) -> np.ndarray:
        """Handle INIT state: analyze scene and prepare."""
        if self.phase_timer == 0:
            print("🔍 INIT: Analyzing scene...")

        if self.phase_timer > GraspingConfig.INIT_DURATION:
            self.state = "APPROACH"
            print("🎯 Action: Move to cube location")
            self.phase_timer = 0

        return self.data.qpos[:4].copy()

    def _handle_approach_state(self, cube_pos: np.ndarray, distance: float) -> np.ndarray:
        """Handle APPROACH state: move above target."""
        approach_pos = cube_pos + np.array([0, 0, GraspingConfig.APPROACH_HEIGHT])
        target_joints = self.inverse_kinematics(approach_pos)

        if distance < GraspingConfig.APPROACH_THRESHOLD:
            self.state = "DESCEND"
            print("⬇️ Action: Descend to grasping height")
            self.phase_timer = 0

        return target_joints

    def _handle_descend_state(self, cube_pos: np.ndarray, distance: float) -> np.ndarray:
        """Handle DESCEND state: lower to grasp height."""
        grasp_pos = cube_pos + np.array([0, 0, GraspingConfig.GRASP_HEIGHT])
        target_joints = self.inverse_kinematics(grasp_pos)

        if distance < GraspingConfig.GRASP_THRESHOLD and self.phase_timer > GraspingConfig.DESCEND_DURATION:
            self.state = "GRASP"
            print("✊ Action: Close gripper")
            self.phase_timer = 0

        return target_joints

    def _handle_grasp_state(self, cube_pos: np.ndarray) -> Tuple[np.ndarray, list]:
        """Handle GRASP state: close gripper around object."""
        grasp_pos = cube_pos + np.array([0, 0, GraspingConfig.GRASP_HEIGHT])
        target_joints = self.inverse_kinematics(grasp_pos)
        gripper_action = RobotKinematics.GRIPPER_CLOSED

        if self.phase_timer > GraspingConfig.GRASP_DURATION:
            self.state = "LIFT"
            print("⬆️ Action: Lift cube")
            self.phase_timer = 0

        return target_joints, gripper_action

    def _handle_lift_state(self, cube_pos: np.ndarray) -> Tuple[np.ndarray, list]:
        """Handle LIFT state: raise grasped object."""
        lift_pos = cube_pos + np.array([0, 0, GraspingConfig.LIFT_HEIGHT])
        target_joints = self.inverse_kinematics(lift_pos)
        gripper_action = RobotKinematics.GRIPPER_CLOSED

        if self.phase_timer > GraspingConfig.LIFT_DURATION:
            self.state = "RETREAT"
            print("🔄 Action: Move to safe location")
            self.phase_timer = 0

        return target_joints, gripper_action

    def _handle_retreat_state(self) -> Tuple[np.ndarray, list]:
        """Handle RETREAT state: move to home position."""
        home_pos = np.array(GraspingConfig.HOME_POSITION)
        target_joints = self.inverse_kinematics(home_pos)
        gripper_action = RobotKinematics.GRIPPER_CLOSED

        if self.phase_timer > GraspingConfig.RETREAT_DURATION:
            self.state = "COMPLETE"
            print("✅ Task Complete!")

        return target_joints, gripper_action

    def is_complete(self) -> bool:
        """Check if grasping task is complete."""
        return self.state == "COMPLETE"

    def get_state(self) -> str:
        """Get current state of the controller."""
        return self.state
