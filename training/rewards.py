"""
Reward calculation module for robotic grasping reinforcement learning.

This module defines the reward function that guides the robot's learning process,
including various reward components for approaching, grasping, and lifting.
"""

import numpy as np
import mujoco
from typing import Tuple, Dict, Any


class RewardCalculator:
    """Calculate rewards for robotic grasping tasks."""

    def __init__(self):
        """Initialize reward calculator with reward weights."""
        # Reward weights
        self.weights = {
            'distance': -0.5,        # Penalty for distance to cube
            'distance_delta': 2.0,   # Reward for reducing distance
            'grasp_success': 100.0,  # Major reward for successful grasp
            'lift_success': 50.0,    # Reward for lifting cube
            'drop_penalty': -50.0,   # Penalty for dropping cube
            'time_penalty': -0.01,   # Small penalty per timestep
            'collision': -5.0,       # Penalty for hard collisions
            'smooth_motion': 0.1,    # Reward for smooth movements
            'gripper_aligned': 1.0,  # Reward for proper gripper alignment
            'height_bonus': 10.0,    # Bonus for cube height
        }

        # State tracking
        self.prev_distance = None
        self.prev_cube_height = None
        self.prev_joint_pos = None
        self.grasp_achieved = False
        self.lift_achieved = False
        self.cube_grasped_height = None

    def calculate_reward(self, model: mujoco.MjModel, data: mujoco.MjData) -> Tuple[float, bool, Dict]:
        """
        Calculate reward for current state.

        Args:
            model: MuJoCo model
            data: MuJoCo data

        Returns:
            (reward, done, info) tuple
        """
        reward = 0.0
        done = False
        info = {}

        # Get sensor data
        gripper_sensor_id = mujoco.mj_name2id(
            model, mujoco.mjtObj.mjOBJ_SENSOR, "gripper_pos"
        )
        cube_sensor_id = mujoco.mj_name2id(
            model, mujoco.mjtObj.mjOBJ_SENSOR, "cube_pos"
        )

        gripper_pos = data.sensordata[gripper_sensor_id:gripper_sensor_id + 3].copy()
        cube_pos = data.sensordata[cube_sensor_id:cube_sensor_id + 3].copy()

        # Calculate current metrics
        distance = np.linalg.norm(gripper_pos[:2] - cube_pos[:2])  # XY distance
        height_diff = abs(gripper_pos[2] - cube_pos[2])
        cube_height = cube_pos[2]

        # 1. Distance reward/penalty
        reward += self.weights['distance'] * distance

        # 2. Distance improvement reward
        if self.prev_distance is not None:
            distance_delta = self.prev_distance - distance
            if distance_delta > 0:  # Moving closer
                reward += self.weights['distance_delta'] * distance_delta
                info['approaching'] = True

        # 3. Gripper alignment reward (gripper should be above cube)
        if distance < 0.15 and gripper_pos[2] > cube_pos[2]:
            alignment_quality = max(0, 1.0 - height_diff / 0.2)
            reward += self.weights['gripper_aligned'] * alignment_quality
            info['aligned'] = True

        # 4. Check gripper state
        left_gripper_pos = data.qpos[4]
        right_gripper_pos = data.qpos[5]
        gripper_closed = left_gripper_pos < 0.02 and abs(right_gripper_pos) < 0.02

        # 5. Grasp detection and reward
        grasp_conditions = (
            distance < 0.08 and
            height_diff < 0.05 and
            gripper_closed and
            cube_height > 0.08  # Cube lifted slightly
        )

        if grasp_conditions and not self.grasp_achieved:
            reward += self.weights['grasp_success']
            self.grasp_achieved = True
            self.cube_grasped_height = cube_height
            info['grasp_success'] = True
            print("  🎯 GRASP ACHIEVED!")

        # 6. Lift reward
        if self.grasp_achieved:
            if cube_height > 0.25:  # Successful lift height
                if not self.lift_achieved:
                    reward += self.weights['lift_success']
                    self.lift_achieved = True
                    info['lift_success'] = True
                    info['success'] = True  # Task complete
                    done = True
                    print("  🏆 LIFT SUCCESS! Task Complete!")
            else:
                # Height progress reward
                if self.cube_grasped_height is not None:
                    height_progress = cube_height - self.cube_grasped_height
                    if height_progress > 0:
                        reward += self.weights['height_bonus'] * height_progress

        # 7. Drop penalty
        if self.grasp_achieved and self.prev_cube_height is not None:
            if cube_height < self.prev_cube_height - 0.05:  # Cube dropped
                reward += self.weights['drop_penalty']
                info['dropped'] = True
                done = True
                print("  ❌ Cube dropped!")

        # 8. Collision penalty (check for excessive forces)
        contact_forces = np.abs(data.cfrc_ext).max()
        if contact_forces > 100:  # Threshold for hard collision
            reward += self.weights['collision']
            info['collision'] = True

        # 9. Smooth motion reward (penalize jerky movements)
        if self.prev_joint_pos is not None:
            joint_vel = np.abs(data.qpos[:4] - self.prev_joint_pos).sum()
            if joint_vel < 0.1:  # Smooth motion
                reward += self.weights['smooth_motion']

        # 10. Time penalty
        reward += self.weights['time_penalty']

        # 11. Boundary checks
        if abs(cube_pos[0]) > 1.5 or abs(cube_pos[1]) > 1.5 or cube_pos[2] < 0:
            info['out_of_bounds'] = True
            done = True
            reward += -20.0

        # Update state tracking
        self.prev_distance = distance
        self.prev_cube_height = cube_height
        self.prev_joint_pos = data.qpos[:4].copy()

        # Compile info
        info.update({
            'distance': distance,
            'cube_height': cube_height,
            'gripper_closed': gripper_closed,
            'grasp_achieved': self.grasp_achieved,
            'lift_achieved': self.lift_achieved,
            'reward': reward
        })

        return reward, done, info

    def reset(self):
        """Reset reward calculator for new episode."""
        self.prev_distance = None
        self.prev_cube_height = None
        self.prev_joint_pos = None
        self.grasp_achieved = False
        self.lift_achieved = False
        self.cube_grasped_height = None


class ShapedRewardCalculator(RewardCalculator):
    """
    Advanced reward calculator with curriculum learning and shaped rewards.
    """

    def __init__(self, curriculum_stage: int = 0):
        """
        Initialize shaped reward calculator.

        Args:
            curriculum_stage: Current curriculum stage (0-3)
                0: Learn to approach
                1: Learn to grasp
                2: Learn to lift
                3: Full task
        """
        super().__init__()
        self.curriculum_stage = curriculum_stage

        # Adjust weights based on curriculum
        self._adjust_weights_for_curriculum()

    def _adjust_weights_for_curriculum(self):
        """Adjust reward weights based on curriculum stage."""
        if self.curriculum_stage == 0:  # Approach only
            self.weights['distance'] = -1.0
            self.weights['distance_delta'] = 5.0
            self.weights['grasp_success'] = 10.0
            self.weights['lift_success'] = 0.0

        elif self.curriculum_stage == 1:  # Grasp focus
            self.weights['distance'] = -0.5
            self.weights['distance_delta'] = 2.0
            self.weights['grasp_success'] = 50.0
            self.weights['lift_success'] = 10.0
            self.weights['gripper_aligned'] = 2.0

        elif self.curriculum_stage == 2:  # Lift focus
            self.weights['distance'] = -0.3
            self.weights['grasp_success'] = 30.0
            self.weights['lift_success'] = 100.0
            self.weights['height_bonus'] = 20.0

        else:  # Full task (stage 3)
            # Use default weights
            pass

    def calculate_shaped_reward(self, model: mujoco.MjModel, data: mujoco.MjData) -> Tuple[float, bool, Dict]:
        """
        Calculate shaped reward with additional guidance signals.

        Returns:
            (reward, done, info) tuple
        """
        # Get base reward
        reward, done, info = self.calculate_reward(model, data)

        # Add curriculum-specific bonuses
        if self.curriculum_stage == 0:
            # Bonus for being at right height for approach
            gripper_height = info.get('gripper_pos', [0, 0, 0])[2]
            if 0.15 < gripper_height < 0.25:
                reward += 0.5

        elif self.curriculum_stage == 1:
            # Bonus for correct gripper opening when close
            if info['distance'] < 0.1 and not info['gripper_closed']:
                reward += 1.0

        elif self.curriculum_stage == 2:
            # Bonus for maintaining grasp while lifting
            if info['grasp_achieved'] and not info.get('dropped', False):
                reward += 2.0

        return reward, done, info

    def advance_curriculum(self, success_rate: float, threshold: float = 0.7):
        """
        Advance to next curriculum stage if success rate exceeds threshold.

        Args:
            success_rate: Current success rate
            threshold: Success rate threshold to advance

        Returns:
            Whether curriculum was advanced
        """
        if success_rate >= threshold and self.curriculum_stage < 3:
            self.curriculum_stage += 1
            self._adjust_weights_for_curriculum()
            print(f"📚 Curriculum advanced to stage {self.curriculum_stage}")
            return True
        return False


class SparseRewardCalculator(RewardCalculator):
    """
    Sparse reward calculator for harder learning (only success/failure).
    """

    def calculate_reward(self, model: mujoco.MjModel, data: mujoco.MjData) -> Tuple[float, bool, Dict]:
        """
        Calculate sparse reward (only for task completion).

        Returns:
            (reward, done, info) tuple
        """
        # Get sensor data
        gripper_sensor_id = mujoco.mj_name2id(
            model, mujoco.mjtObj.mjOBJ_SENSOR, "gripper_pos"
        )
        cube_sensor_id = mujoco.mj_name2id(
            model, mujoco.mjtObj.mjOBJ_SENSOR, "cube_pos"
        )

        gripper_pos = data.sensordata[gripper_sensor_id:gripper_sensor_id + 3].copy()
        cube_pos = data.sensordata[cube_sensor_id:cube_sensor_id + 3].copy()

        # Check success condition
        cube_height = cube_pos[2]
        distance = np.linalg.norm(gripper_pos[:2] - cube_pos[:2])

        left_gripper_pos = data.qpos[4]
        right_gripper_pos = data.qpos[5]
        gripper_closed = left_gripper_pos < 0.02 and abs(right_gripper_pos) < 0.02

        # Success: cube lifted to target height
        success = (
            cube_height > 0.25 and
            distance < 0.1 and
            gripper_closed
        )

        if success:
            reward = 1.0
            done = True
            info = {'success': True}
        else:
            reward = 0.0
            done = False
            info = {'success': False}

        # Add basic info
        info.update({
            'cube_height': cube_height,
            'distance': distance,
            'gripper_closed': gripper_closed
        })

        return reward, done, info