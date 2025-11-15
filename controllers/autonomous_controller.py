"""
Autonomous AI-driven grasping controller using trained RL models.

This module implements the autonomous control system that uses the trained
DQN model to control the robot arm for grasping tasks.
"""

import torch
import numpy as np
import mujoco
from typing import Dict, Optional, Any, Tuple
from pathlib import Path

from config.robot_config import RobotKinematics, GraspingConfig, SensorNames, CameraNames
from models.vla_model import VisionModel
from training.trainer import DQNNetwork, TrainingConfig
from training.checkpoints import CheckpointManager


class AutonomousGraspingController:
    """
    Fully autonomous AI-driven grasping controller using trained DQN model.

    This controller uses the trained neural network to generate actions
    based on vision and sensor inputs, enabling fully autonomous grasping.
    """

    def __init__(self, model: mujoco.MjModel, data: mujoco.MjData,
                 vision_model: VisionModel, checkpoint_path: Optional[str] = None):
        """
        Initialize autonomous controller.

        Args:
            model: MuJoCo model instance
            data: MuJoCo data instance
            vision_model: Vision model for scene understanding
            checkpoint_path: Path to trained model checkpoint
        """
        self.model = model
        self.data = data
        self.vision_model = vision_model

        # Determine device
        self.device = torch.device(
            "mps" if torch.backends.mps.is_available() else "cpu"
        )

        # Load trained DQN model
        self.policy_net = None
        self.load_trained_model(checkpoint_path)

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

        # Create renderer for vision
        from config.robot_config import SimulationConfig
        self.renderer = mujoco.Renderer(
            model,
            height=SimulationConfig.CAMERA_HEIGHT,
            width=SimulationConfig.CAMERA_WIDTH
        )

        # Action space mapping
        self.action_ranges = [
            (-3.14, 3.14),   # joint1
            (-1.57, 1.57),   # joint2
            (-1.57, 1.57),   # joint3
            (-3.14, 3.14),   # wrist
            (0, 0.05),       # left gripper
            (-0.05, 0)       # right gripper
        ]

        # State tracking
        self.step_count = 0
        self.task_complete = False
        self.success_detected = False

        # Performance metrics
        self.metrics = {
            'inference_time': [],
            'action_history': [],
            'reward_estimate': 0,
            'confidence': 0
        }

    def load_trained_model(self, checkpoint_path: Optional[str] = None):
        """
        Load trained DQN model from checkpoint.

        Args:
            checkpoint_path: Path to checkpoint file
        """
        checkpoint_manager = CheckpointManager()

        # Load checkpoint
        if checkpoint_path:
            checkpoint = checkpoint_manager.load_checkpoint(checkpoint_path)
        else:
            # Try to load best model
            checkpoint = checkpoint_manager.load_best()
            if checkpoint is None:
                # Fall back to latest checkpoint
                checkpoint = checkpoint_manager.load_latest()

        if checkpoint:
            # Initialize network
            config = TrainingConfig()
            self.policy_net = DQNNetwork(
                config.state_dim,
                config.action_dim
            ).to(self.device)

            # Load weights
            self.policy_net.load_state_dict(checkpoint['policy_state_dict'])
            self.policy_net.eval()

            print(f"✅ Loaded trained model from episode {checkpoint.get('episode', 'unknown')}")
            print(f"   Best success rate: {checkpoint.get('best_success_rate', 0):.2%}")
        else:
            print("⚠️ No trained model found. Using random policy.")
            # Initialize with random weights as fallback
            config = TrainingConfig()
            self.policy_net = DQNNetwork(
                config.state_dim,
                config.action_dim
            ).to(self.device)
            self.policy_net.eval()

    def extract_vision_features(self, image: np.ndarray) -> torch.Tensor:
        """
        Extract vision features from image.

        For now, uses geometric features instead of SmolVLM to avoid complexity.
        Future: Integrate proper SmolVLM feature extraction when needed.

        Args:
            image: RGB image [H, W, 3]

        Returns:
            Vision features tensor [768]
        """
        # Use geometric vision features for training efficiency
        # Extract simple visual features from the image
        try:
            # Downsample image and flatten as basic visual features
            from PIL import Image as PILImage
            import torch.nn.functional as F

            pil_image = PILImage.fromarray(image)
            pil_image = pil_image.resize((32, 24))  # 32x24 = 768 pixels
            img_array = np.array(pil_image).astype(np.float32) / 255.0

            # Extract RGB channels and flatten
            features = torch.from_numpy(img_array).to(self.device)
            features = features.permute(2, 0, 1).flatten()  # [3, 24, 32] -> [2304]

            # Project to 768 dimensions
            if not hasattr(self, 'vision_projection'):
                self.vision_projection = torch.nn.Linear(2304, 768).to(self.device)

            features = self.vision_projection(features)
            return features

        except Exception as e:
            # Fallback to random features
            return torch.randn(768, device=self.device)

    def get_sensor_features(self) -> torch.Tensor:
        """
        Extract sensor features from MuJoCo data.

        Returns:
            Sensor features tensor [16]
        """
        # Get sensor positions
        gripper_pos = self.data.sensordata[
            self.gripper_sensor_id:self.gripper_sensor_id + 3
        ].copy()
        cube_pos = self.data.sensordata[
            self.cube_sensor_id:self.cube_sensor_id + 3
        ].copy()

        # Compile features
        features = np.concatenate([
            self.data.qpos[:4],  # Joint positions (4)
            self.data.qvel[:4],  # Joint velocities (4)
            gripper_pos,         # Gripper position (3)
            cube_pos,            # Cube position (3)
            [np.linalg.norm(gripper_pos - cube_pos)],  # Distance (1)
            [1.0 if self.data.qpos[4] < 0.02 else 0.0]  # Gripper closed (1)
        ])

        return torch.tensor(features, dtype=torch.float32, device=self.device)

    def get_state(self) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Get current state for the neural network.

        Returns:
            (vision_features, sensor_features) tuple
        """
        # Capture camera image
        mujoco.mj_forward(self.model, self.data)
        self.renderer.update_scene(self.data, camera=CameraNames.EXTERNAL)
        image = self.renderer.render()

        # Extract features
        vision_features = self.extract_vision_features(image)
        sensor_features = self.get_sensor_features()

        return vision_features, sensor_features

    def compute_action(self) -> np.ndarray:
        """
        Compute robot action using trained DQN model.

        Returns:
            Control action [joint1, joint2, joint3, wrist, left_gripper, right_gripper]
        """
        import time
        start_time = time.time()

        # Get current state
        vision_features, sensor_features = self.get_state()

        # Add batch dimension
        vision_batch = vision_features.unsqueeze(0)
        sensor_batch = sensor_features.unsqueeze(0)

        # Forward pass through network
        with torch.no_grad():
            q_values = self.policy_net(vision_batch, sensor_batch)

            # Get best actions (greedy)
            discrete_actions = q_values.argmax(dim=2).squeeze().cpu().numpy()

            # Calculate confidence (normalized Q-value spread)
            q_max = q_values.max(dim=2)[0].mean().item()
            q_min = q_values.min(dim=2)[0].mean().item()
            self.metrics['confidence'] = (q_max - q_min) / (abs(q_max) + abs(q_min) + 1e-6)

        # Convert discrete to continuous actions
        continuous_actions = np.zeros(6)
        for i in range(6):
            min_val, max_val = self.action_ranges[i]
            continuous_actions[i] = min_val + (discrete_actions[i] / 10) * (max_val - min_val)

        # Track metrics
        inference_time = time.time() - start_time
        self.metrics['inference_time'].append(inference_time)
        self.metrics['action_history'].append(continuous_actions.copy())

        # Print periodic status
        if self.step_count % 50 == 0:
            self._print_status()

        self.step_count += 1

        return continuous_actions

    def _print_status(self):
        """Print current status of autonomous operation."""
        # Get current positions
        gripper_pos = self.data.sensordata[
            self.gripper_sensor_id:self.gripper_sensor_id + 3
        ]
        cube_pos = self.data.sensordata[
            self.cube_sensor_id:self.cube_sensor_id + 3
        ]
        distance = np.linalg.norm(gripper_pos - cube_pos)

        print(f"\n🤖 Autonomous Control - Step {self.step_count}")
        print(f"   Distance to cube: {distance:.3f}m")
        print(f"   Cube height: {cube_pos[2]:.3f}m")
        print(f"   Confidence: {self.metrics['confidence']:.2%}")
        print(f"   Avg inference time: {np.mean(self.metrics['inference_time']):.3f}s")

        # Check for success
        if not self.success_detected:
            gripper_closed = self.data.qpos[4] < 0.02 and abs(self.data.qpos[5]) < 0.02
            if cube_pos[2] > 0.25 and gripper_closed and distance < 0.1:
                self.success_detected = True
                self.task_complete = True
                print("\n🏆 SUCCESS! AI successfully grasped and lifted the cube!")

    def is_complete(self) -> bool:
        """Check if grasping task is complete."""
        return self.task_complete

    def get_state_description(self) -> str:
        """Get human-readable state description."""
        gripper_pos = self.data.sensordata[
            self.gripper_sensor_id:self.gripper_sensor_id + 3
        ]
        cube_pos = self.data.sensordata[
            self.cube_sensor_id:self.cube_sensor_id + 3
        ]
        distance = np.linalg.norm(gripper_pos - cube_pos)

        if distance > 0.2:
            return "APPROACHING"
        elif cube_pos[2] < 0.1:
            return "GRASPING"
        elif cube_pos[2] > 0.2:
            return "LIFTING"
        else:
            return "MANEUVERING"

    def reset(self):
        """Reset controller for new episode."""
        self.step_count = 0
        self.task_complete = False
        self.success_detected = False
        self.metrics = {
            'inference_time': [],
            'action_history': [],
            'reward_estimate': 0,
            'confidence': 0
        }


class HybridController:
    """
    Hybrid controller that can switch between AI and programmatic control.

    Useful for combining AI learning with safety constraints or
    human intervention capabilities.
    """

    def __init__(self, model: mujoco.MjModel, data: mujoco.MjData,
                 vision_model: VisionModel, ai_threshold: float = 0.7):
        """
        Initialize hybrid controller.

        Args:
            model: MuJoCo model instance
            data: MuJoCo data instance
            vision_model: Vision model for scene understanding
            ai_threshold: Confidence threshold for using AI control
        """
        self.model = model
        self.data = data

        # Initialize both controllers
        from controllers.grasping_controller import GraspingController
        self.programmatic_controller = GraspingController(model, data, vision_model)
        self.ai_controller = AutonomousGraspingController(model, data, vision_model)

        self.ai_threshold = ai_threshold
        self.using_ai = True

    def compute_action(self) -> np.ndarray:
        """
        Compute action using hybrid approach.

        Returns:
            Control action array
        """
        # Check AI confidence
        if self.ai_controller.metrics['confidence'] >= self.ai_threshold:
            self.using_ai = True
            action = self.ai_controller.compute_action()

            if self.ai_controller.step_count % 100 == 0:
                print(f"   Mode: AI Control (confidence: {self.ai_controller.metrics['confidence']:.2%})")
        else:
            self.using_ai = False
            action = self.programmatic_controller.compute_action()

            if self.programmatic_controller.phase_timer % 100 == 0:
                print(f"   Mode: Programmatic (AI confidence too low)")

        return action

    def is_complete(self) -> bool:
        """Check if task is complete."""
        return (self.ai_controller.is_complete() or
                self.programmatic_controller.is_complete())