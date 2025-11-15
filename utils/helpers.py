"""
Utility functions for robotic grasping system.

This module provides helper functions for initialization, monitoring,
and common operations used across the grasping system.
"""

import mujoco
import numpy as np
from typing import Tuple

from config.robot_config import SimulationConfig


def initialize_robot_state(data: mujoco.MjData) -> None:
    """
    Initialize robot to default configuration.

    Args:
        data: MuJoCo data instance to modify
    """
    # Cube freejoint (Joint 0): qpos[0:7] = 3 pos + 4 quat
    data.qpos[0:3] = SimulationConfig.INITIAL_CUBE_POSITION  # Position (x, y, z)
    data.qpos[3:7] = SimulationConfig.INITIAL_CUBE_ORIENTATION  # Orientation (quaternion)

    # Robot joints: Joint 1-4 are at qpos[7:11]
    data.qpos[7] = SimulationConfig.INITIAL_JOINT_POSITIONS[0]   # Joint 1
    data.qpos[8] = SimulationConfig.INITIAL_JOINT_POSITIONS[1]   # Joint 2
    data.qpos[9] = SimulationConfig.INITIAL_JOINT_POSITIONS[2]   # Joint 3
    data.qpos[10] = SimulationConfig.INITIAL_JOINT_POSITIONS[3]  # Joint 4 (wrist)


def print_banner() -> None:
    """Print application startup banner."""
    print("=" * 80)
    print("🤖 ADVANCED ROBOTIC GRASPING WITH VISION-LANGUAGE-ACTION MODEL")
    print("=" * 80)
    print("\n📦 Framework: MuJoCo + HuggingFace Transformers")
    print("🧠 Model: SmolVLM-Instruct (Vision-Language Model)")
    print("🎯 Task: Vision-guided grasping and manipulation")
    print("\n" + "=" * 80)


def print_controls() -> None:
    """Print simulation control instructions."""
    print("\n🎮 Controls:")
    print("   - Mouse: Rotate/Zoom/Pan camera")
    print("   - Space: Pause/Resume")
    print("   - Ctrl+R: Reset")
    print("\n🚀 Starting VLA-guided grasping sequence...")
    print("=" * 80 + "\n")


def print_status(step_count: int, state: str, cube_z: float) -> None:
    """
    Print simulation status update.

    Args:
        step_count: Current simulation step
        state: Current controller state
        cube_z: Current Z position of cube
    """
    print(f"⏱️ Step {step_count}: State={state}, Cube Z={cube_z:.3f}m")


def print_completion_status(state: str, step_count: int) -> None:
    """
    Print final completion status.

    Args:
        state: Final controller state
        step_count: Total simulation steps
    """
    print("\n" + "=" * 80)
    if state == "COMPLETE":
        print("✅ MISSION ACCOMPLISHED!")
        print("🏆 Robot successfully grasped and lifted the cube using VLA policy!")
    else:
        print(f"⚠️ Task ended at state: {state}")
    print(f"📊 Total steps: {step_count}")
    print("=" * 80 + "\n")


def get_workspace_limits() -> Tuple[np.ndarray, np.ndarray]:
    """
    Get robot workspace limits.

    Returns:
        Tuple of (min_position, max_position) arrays [x, y, z]
    """
    from config.robot_config import RobotKinematics

    total_reach = (
        RobotKinematics.LINK1_LENGTH +
        RobotKinematics.LINK2_LENGTH +
        RobotKinematics.LINK3_LENGTH
    )

    min_position = np.array([-total_reach, -total_reach, 0.0])
    max_position = np.array([total_reach, total_reach, total_reach])

    return min_position, max_position


def validate_target_position(target_pos: np.ndarray) -> bool:
    """
    Validate if target position is within robot workspace.

    Args:
        target_pos: Target position [x, y, z]

    Returns:
        True if position is reachable, False otherwise
    """
    min_pos, max_pos = get_workspace_limits()
    return np.all(target_pos >= min_pos) and np.all(target_pos <= max_pos)


def clamp_joint_angles(joint_angles: np.ndarray) -> np.ndarray:
    """
    Clamp joint angles to valid ranges.

    Args:
        joint_angles: Array of joint angles [j1, j2, j3, wrist]

    Returns:
        Clamped joint angles within valid ranges
    """
    from config.robot_config import RobotKinematics

    clamped = joint_angles.copy()
    clamped[0] = np.clip(clamped[0], *RobotKinematics.JOINT1_RANGE)
    clamped[1] = np.clip(clamped[1], *RobotKinematics.JOINT2_RANGE)
    clamped[2] = np.clip(clamped[2], *RobotKinematics.JOINT3_RANGE)
    clamped[3] = np.clip(clamped[3], *RobotKinematics.WRIST_RANGE)

    return clamped


def compute_end_effector_position(model: mujoco.MjModel, data: mujoco.MjData) -> np.ndarray:
    """
    Compute current end-effector position from joint states.

    Args:
        model: MuJoCo model
        data: MuJoCo data

    Returns:
        End-effector position [x, y, z]
    """
    # Get gripper sensor reading
    from config.robot_config import SensorNames

    sensor_id = mujoco.mj_name2id(
        model,
        mujoco.mjtObj.mjOBJ_SENSOR,
        SensorNames.GRIPPER_POSITION
    )
    gripper_pos = data.sensordata[sensor_id:sensor_id + 3].copy()

    return gripper_pos
