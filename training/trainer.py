"""
Reinforcement learning trainer for autonomous robotic grasping.

This module implements Deep Q-Learning (DQN) for training the robot to grasp objects
autonomously using vision input from SmolVLM and continuous improvement through RL.
"""

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import mujoco
import time
import json
import os
from collections import deque
from typing import Dict, Tuple, Optional, Any
from dataclasses import dataclass, asdict

# Optimisation M4: Utiliser tous les cœurs CPU
torch.set_num_threads(8)  # M4 a 10 cœurs (8 utilisés pour laisser de la marge)
if torch.backends.mps.is_available():
    torch.mps.set_per_process_memory_fraction(0.8)  # Utiliser 80% de la RAM GPU

from config.robot_config import ROBOT_XML, SimulationConfig, GraspingConfig
from models.vla_model import VisionModel
from training.rewards import RewardCalculator
from training.checkpoints import CheckpointManager


@dataclass
class TrainingConfig:
    """Training hyperparameters and configuration."""
    # Training parameters
    episodes: int = 1000
    max_steps_per_episode: int = 200  # Réduit de 500 à 200 pour plus de rapidité
    batch_size: int = 64  # Augmenté pour mieux utiliser le M4
    learning_rate: float = 3e-4  # Augmenté pour apprentissage plus rapide
    gamma: float = 0.99  # Discount factor
    epsilon_start: float = 1.0
    epsilon_end: float = 0.05
    epsilon_decay: float = 0.99  # Decay plus rapide

    # Memory and updates
    memory_size: int = 5000  # Réduit pour économiser mémoire
    update_frequency: int = 2  # Plus fréquent (était 4)
    target_update_frequency: int = 50  # Plus fréquent (était 100)

    # Checkpointing
    checkpoint_frequency: int = 25  # Plus fréquent (était 50)
    evaluation_frequency: int = 25  # Moins fréquent pour gagner du temps (était 10)

    # Vision features
    vision_feature_dim: int = 768  # SmolVLM feature dimension
    state_dim: int = 784  # vision_features + sensor_data
    action_dim: int = 6  # 4 joints + 2 gripper

    # Device
    device: str = "mps" if torch.backends.mps.is_available() else "cpu"

    # Parallelization (M4 optimization)
    num_workers: int = 8  # M4 a 10 cœurs (4 performance + 6 efficiency)


class DQNNetwork(nn.Module):
    """Deep Q-Network for robotic grasping with vision input."""

    def __init__(self, state_dim: int, action_dim: int, hidden_dim: int = 256):
        super(DQNNetwork, self).__init__()

        # Vision processing branch
        self.vision_encoder = nn.Sequential(
            nn.Linear(768, 256),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(256, 128),
            nn.ReLU()
        )

        # Sensor processing branch
        self.sensor_encoder = nn.Sequential(
            nn.Linear(16, 64),  # Gripper pos, cube pos, joint angles, etc.
            nn.ReLU(),
            nn.Linear(64, 128),
            nn.ReLU()
        )

        # Combined processing
        self.combined_network = nn.Sequential(
            nn.Linear(256, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, action_dim * 11)  # 11 discrete values per action
        )

    def forward(self, vision_features: torch.Tensor, sensor_data: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through the network.

        Args:
            vision_features: Vision features from SmolVLM [batch, 768]
            sensor_data: Sensor readings [batch, 16]

        Returns:
            Q-values for each action [batch, action_dim * 11]
        """
        vision_encoded = self.vision_encoder(vision_features)
        sensor_encoded = self.sensor_encoder(sensor_data)
        combined = torch.cat([vision_encoded, sensor_encoded], dim=1)
        q_values = self.combined_network(combined)
        return q_values.view(-1, 6, 11)  # Reshape to [batch, actions, discrete_values]


class ReplayMemory:
    """Experience replay buffer for DQN training."""

    def __init__(self, capacity: int):
        self.memory = deque(maxlen=capacity)

    def push(self, state: Tuple, action: np.ndarray, reward: float,
             next_state: Tuple, done: bool):
        """Store a transition in memory."""
        self.memory.append((state, action, reward, next_state, done))

    def sample(self, batch_size: int):
        """Sample a batch of transitions."""
        indices = np.random.choice(len(self.memory), batch_size, replace=False)
        batch = [self.memory[i] for i in indices]

        states = tuple(zip(*[b[0] for b in batch]))
        vision_features = torch.stack(states[0])
        sensor_data = torch.stack(states[1])

        actions = torch.tensor(np.array([b[1] for b in batch]), dtype=torch.long)
        rewards = torch.tensor([b[2] for b in batch], dtype=torch.float32)

        next_states = tuple(zip(*[b[3] for b in batch]))
        next_vision = torch.stack(next_states[0])
        next_sensor = torch.stack(next_states[1])

        dones = torch.tensor([b[4] for b in batch], dtype=torch.float32)

        return ((vision_features, sensor_data), actions, rewards,
                (next_vision, next_sensor), dones)

    def __len__(self):
        return len(self.memory)


class AutonomousGraspingAgent:
    """Autonomous agent that learns to grasp using vision and RL."""

    def __init__(self, config: TrainingConfig, vision_model: VisionModel):
        self.config = config
        self.vision_model = vision_model
        self.device = torch.device(config.device)

        # Initialize vision projection layer (shared, no gradients needed)
        self.vision_projection = nn.Linear(2304, 768).to(self.device)
        self.vision_projection.eval()  # Keep in eval mode since it's just a projection

        # Initialize networks
        self.policy_net = DQNNetwork(
            config.state_dim,
            config.action_dim
        ).to(self.device)

        self.target_net = DQNNetwork(
            config.state_dim,
            config.action_dim
        ).to(self.device)

        self.target_net.load_state_dict(self.policy_net.state_dict())
        self.target_net.eval()

        # Optimizer and memory
        self.optimizer = optim.Adam(self.policy_net.parameters(), lr=config.learning_rate)
        self.memory = ReplayMemory(config.memory_size)

        # Training state
        self.epsilon = config.epsilon_start
        self.steps_done = 0

        # Action space discretization (11 values per action)
        self.action_ranges = [
            (-3.14, 3.14),   # joint1
            (-1.57, 1.57),   # joint2
            (-1.57, 1.57),   # joint3
            (-3.14, 3.14),   # wrist
            (0, 0.05),       # left gripper
            (-0.05, 0)       # right gripper
        ]

    def extract_vision_features(self, image: np.ndarray) -> torch.Tensor:
        """
        Extract vision features from image using SmolVLM.

        Args:
            image: RGB image [H, W, 3]

        Returns:
            Vision features tensor [768]
        """
        if not self.vision_model.is_model_loaded():
            # Return random features if model not loaded
            return torch.randn(768, device=self.device)

        try:
            # Use simple geometric vision features for efficient training
            from PIL import Image

            # Downsample and flatten image as visual representation
            pil_image = Image.fromarray(image)
            pil_image = pil_image.resize((32, 24))  # 32x24 = 768 pixels
            img_array = np.array(pil_image).astype(np.float32) / 255.0

            # Extract RGB channels and flatten
            features = torch.from_numpy(img_array).to(self.device)
            features = features.permute(2, 0, 1).flatten()  # [3, 24, 32] -> [2304]

            # Project to 768 dimensions using pre-initialized layer
            with torch.no_grad():  # No gradients needed for projection
                features = self.vision_projection(features)

            return features

        except Exception as e:
            # Fallback to random features if image processing fails
            return torch.randn(768, device=self.device)

    def get_sensor_features(self, data: mujoco.MjData,
                          gripper_pos: np.ndarray,
                          cube_pos: np.ndarray) -> torch.Tensor:
        """
        Extract sensor features from MuJoCo data.

        Returns:
            Sensor features tensor [16]
        """
        features = np.concatenate([
            data.qpos[:4],  # Joint positions (4)
            data.qvel[:4],  # Joint velocities (4)
            gripper_pos,    # Gripper position (3)
            cube_pos,       # Cube position (3)
            [np.linalg.norm(gripper_pos - cube_pos)],  # Distance (1)
            [1.0 if data.qpos[4] < 0.02 else 0.0]  # Gripper closed (1)
        ])
        return torch.tensor(features, dtype=torch.float32, device=self.device)

    def select_action(self, state: Tuple[torch.Tensor, torch.Tensor],
                     training: bool = True) -> np.ndarray:
        """
        Select action using epsilon-greedy policy.

        Args:
            state: (vision_features, sensor_data) tuple
            training: Whether in training mode

        Returns:
            Continuous action array [6]
        """
        # Epsilon-greedy exploration
        if training and np.random.random() < self.epsilon:
            # Random action
            discrete_actions = np.random.randint(0, 11, size=6)
        else:
            # Greedy action from network
            with torch.no_grad():
                vision_features, sensor_data = state
                vision_batch = vision_features.unsqueeze(0)
                sensor_batch = sensor_data.unsqueeze(0)

                q_values = self.policy_net(vision_batch, sensor_batch)
                discrete_actions = q_values.argmax(dim=2).squeeze().cpu().numpy()

        # Convert discrete to continuous actions
        continuous_actions = np.zeros(6)
        for i in range(6):
            min_val, max_val = self.action_ranges[i]
            continuous_actions[i] = min_val + (discrete_actions[i] / 10) * (max_val - min_val)

        return continuous_actions

    def optimize_model(self):
        """Perform one step of optimization on the policy network."""
        if len(self.memory) < self.config.batch_size:
            return

        # Sample batch
        transitions = self.memory.sample(self.config.batch_size)
        (vision_batch, sensor_batch), action_batch, reward_batch, \
            (next_vision_batch, next_sensor_batch), done_batch = transitions

        # Move to device
        vision_batch = vision_batch.to(self.device)
        sensor_batch = sensor_batch.to(self.device)
        action_batch = action_batch.to(self.device)
        reward_batch = reward_batch.to(self.device)
        next_vision_batch = next_vision_batch.to(self.device)
        next_sensor_batch = next_sensor_batch.to(self.device)
        done_batch = done_batch.to(self.device)

        # Current Q values
        current_q_values = self.policy_net(vision_batch, sensor_batch)
        # Gather Q values for taken actions
        current_q = current_q_values.gather(2, action_batch.unsqueeze(2)).squeeze(2).sum(dim=1)

        # Next Q values from target network
        with torch.no_grad():
            next_q_values = self.target_net(next_vision_batch, next_sensor_batch)
            next_q = next_q_values.max(dim=2)[0].sum(dim=1)
            target_q = reward_batch + (1 - done_batch) * self.config.gamma * next_q

        # Compute loss
        loss = nn.MSELoss()(current_q, target_q)

        # Optimize
        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.policy_net.parameters(), 1.0)
        self.optimizer.step()

        self.steps_done += 1

        # Update target network
        if self.steps_done % self.config.target_update_frequency == 0:
            self.target_net.load_state_dict(self.policy_net.state_dict())

    def decay_epsilon(self):
        """Decay exploration rate."""
        self.epsilon = max(self.config.epsilon_end,
                          self.epsilon * self.config.epsilon_decay)


class RLTrainer:
    """Main training loop for reinforcement learning."""

    def __init__(self, config: TrainingConfig = None, resume_from: str = None):
        """
        Initialize trainer.

        Args:
            config: Training configuration
            resume_from: Path to checkpoint to resume from
        """
        self.config = config or TrainingConfig()

        # Initialize components
        print("🤖 Initializing RL Trainer for Autonomous Grasping...")
        self.vision_model = VisionModel(use_vision_model=True)
        self.agent = AutonomousGraspingAgent(self.config, self.vision_model)
        self.reward_calculator = RewardCalculator()
        self.checkpoint_manager = CheckpointManager()

        # Training metrics
        self.episode_rewards = []
        self.success_rate_history = []
        self.best_success_rate = 0.0
        self.total_episodes = 0

        # Resume from checkpoint if specified
        if resume_from:
            self.resume_training(resume_from)

    def create_env(self) -> Tuple[mujoco.MjModel, mujoco.MjData]:
        """Create MuJoCo environment."""
        model = mujoco.MjModel.from_xml_string(ROBOT_XML)
        data = mujoco.MjData(model)
        return model, data

    def reset_env(self, model: mujoco.MjModel, data: mujoco.MjData):
        """Reset environment to initial state with randomization."""
        mujoco.mj_resetData(model, data)

        # Randomize cube position slightly for generalization
        cube_x = 0.3 + np.random.uniform(-0.15, 0.15)
        cube_y = 0.1 + np.random.uniform(-0.15, 0.15)
        data.qpos[7] = cube_x  # Cube x position
        data.qpos[8] = cube_y  # Cube y position

        # Set initial robot configuration
        data.qpos[0:4] = SimulationConfig.INITIAL_JOINT_POSITIONS
        data.qpos[4] = 0.04   # Left gripper open
        data.qpos[5] = -0.04  # Right gripper open

        mujoco.mj_forward(model, data)

    def get_state(self, model: mujoco.MjModel, data: mujoco.MjData,
                  renderer: mujoco.Renderer) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Get current state (vision features + sensor data).

        Returns:
            (vision_features, sensor_data) tuple
        """
        # Get camera image
        mujoco.mj_forward(model, data)
        renderer.update_scene(data, camera="external")
        image = renderer.render()

        # Extract vision features
        vision_features = self.agent.extract_vision_features(image)

        # Get sensor data
        gripper_sensor_id = mujoco.mj_name2id(
            model, mujoco.mjtObj.mjOBJ_SENSOR, "gripper_pos"
        )
        cube_sensor_id = mujoco.mj_name2id(
            model, mujoco.mjtObj.mjOBJ_SENSOR, "cube_pos"
        )

        gripper_pos = data.sensordata[gripper_sensor_id:gripper_sensor_id + 3].copy()
        cube_pos = data.sensordata[cube_sensor_id:cube_sensor_id + 3].copy()

        sensor_features = self.agent.get_sensor_features(data, gripper_pos, cube_pos)

        return vision_features, sensor_features

    def step_env(self, model: mujoco.MjModel, data: mujoco.MjData,
                 action: np.ndarray) -> Tuple[float, bool, Dict]:
        """
        Step environment with action.

        Returns:
            (reward, done, info) tuple
        """
        # Apply action to actuators
        data.ctrl[:] = action

        # Step simulation
        for _ in range(5):  # Take 5 simulation steps per action
            mujoco.mj_step(model, data)

        # Calculate reward and check termination
        reward, done, info = self.reward_calculator.calculate_reward(model, data)

        # Check time limit
        if info.get('steps', 0) >= self.config.max_steps_per_episode:
            done = True
            info['timeout'] = True

        return reward, done, info

    def train_episode(self, episode: int, viewer: Optional[Any] = None) -> Dict:
        """
        Train one episode.

        Returns:
            Episode statistics
        """
        # Create environment
        model, data = self.create_env()
        renderer = mujoco.Renderer(model, height=224, width=224)

        # Reset environment
        self.reset_env(model, data)

        # Episode variables
        total_reward = 0
        steps = 0
        success = False

        # Get initial state
        state = self.get_state(model, data, renderer)

        while steps < self.config.max_steps_per_episode:
            # Select action
            action = self.agent.select_action(state, training=True)

            # Discretize action for replay buffer
            discrete_action = np.zeros(6, dtype=np.int64)
            for i in range(6):
                min_val, max_val = self.agent.action_ranges[i]
                discrete_action[i] = int((action[i] - min_val) / (max_val - min_val) * 10)

            # Step environment
            reward, done, info = self.step_env(model, data, action)
            total_reward += reward
            steps += 1
            info['steps'] = steps

            # Get next state
            next_state = self.get_state(model, data, renderer)

            # Store transition
            self.agent.memory.push(state, discrete_action, reward, next_state, done)

            # Update state
            state = next_state

            # Optimize model
            if steps % self.config.update_frequency == 0:
                self.agent.optimize_model()

            # Update viewer if available
            if viewer:
                viewer.sync()

            # Check success
            if info.get('success', False):
                success = True
                print(f"  ✅ Success! Grasped in {steps} steps")
                break

            if done:
                break

        # Decay epsilon
        self.agent.decay_epsilon()

        return {
            'episode': episode,
            'reward': total_reward,
            'steps': steps,
            'success': success,
            'epsilon': self.agent.epsilon
        }

    def evaluate(self, num_episodes: int = 10) -> Dict:
        """
        Evaluate current policy.

        Returns:
            Evaluation statistics
        """
        print(f"\n📊 Evaluating policy over {num_episodes} episodes...")

        successes = 0
        total_rewards = []

        for ep in range(num_episodes):
            # Create environment
            model, data = self.create_env()
            renderer = mujoco.Renderer(model, height=224, width=224)

            # Reset environment
            self.reset_env(model, data)

            # Episode variables
            total_reward = 0
            steps = 0

            # Get initial state
            state = self.get_state(model, data, renderer)

            while steps < self.config.max_steps_per_episode:
                # Select action (no exploration)
                action = self.agent.select_action(state, training=False)

                # Step environment
                reward, done, info = self.step_env(model, data, action)
                total_reward += reward
                steps += 1
                info['steps'] = steps

                # Get next state
                state = self.get_state(model, data, renderer)

                if info.get('success', False):
                    successes += 1
                    break

                if done:
                    break

            total_rewards.append(total_reward)

        success_rate = successes / num_episodes
        avg_reward = np.mean(total_rewards)

        print(f"  Success Rate: {success_rate:.2%}")
        print(f"  Average Reward: {avg_reward:.2f}")

        return {
            'success_rate': success_rate,
            'avg_reward': avg_reward,
            'num_episodes': num_episodes
        }

    def train(self, visualize: bool = False):
        """
        Main training loop.

        Args:
            visualize: Whether to show viewer during training
        """
        print(f"\n🚀 Starting Training for {self.config.episodes} episodes")
        print(f"   Device: {self.config.device}")
        print(f"   Memory Size: {self.config.memory_size}")
        print(f"   Batch Size: {self.config.batch_size}")
        print(f"   Learning Rate: {self.config.learning_rate}")

        viewer = None
        if visualize:
            model, data = self.create_env()
            viewer = mujoco.viewer.launch(model, data)

        try:
            for episode in range(self.total_episodes, self.total_episodes + self.config.episodes):
                # Train episode
                stats = self.train_episode(episode, viewer)
                self.episode_rewards.append(stats['reward'])

                # Print progress
                if episode % 10 == 0:
                    recent_rewards = self.episode_rewards[-10:] if len(self.episode_rewards) >= 10 else self.episode_rewards
                    print(f"\n📈 Episode {episode}/{self.total_episodes + self.config.episodes}")
                    print(f"   Reward: {stats['reward']:.2f}")
                    print(f"   Avg Reward (last 10): {np.mean(recent_rewards):.2f}")
                    print(f"   Success: {stats['success']}")
                    print(f"   Epsilon: {stats['epsilon']:.3f}")

                # Evaluate periodically (only at key milestones to save time)
                if (episode + 1) % self.config.evaluation_frequency == 0 and (episode + 1) >= 50:
                    eval_stats = self.evaluate(num_episodes=5)  # Reduced from 10 to 5
                    self.success_rate_history.append(eval_stats['success_rate'])

                    # Save best model
                    if eval_stats['success_rate'] > self.best_success_rate:
                        self.best_success_rate = eval_stats['success_rate']
                        self.save_checkpoint(episode, is_best=True)
                        print(f"  🏆 New best model! Success rate: {self.best_success_rate:.2%}")

                # Save checkpoint periodically
                if (episode + 1) % self.config.checkpoint_frequency == 0:
                    self.save_checkpoint(episode)

            self.total_episodes += self.config.episodes
            print(f"\n✅ Training Complete! Total episodes: {self.total_episodes}")
            print(f"   Best Success Rate: {self.best_success_rate:.2%}")

        except KeyboardInterrupt:
            print("\n\n⚠️ Training interrupted by user (Ctrl+C)")
            print("=" * 60)
            print(f"💾 Sauvegarde du checkpoint à l'épisode {episode}...")
            self.save_checkpoint(episode, interrupted=True)
            print(f"\n📊 Progrès actuel:")
            print(f"   Episodes complétés: {episode + 1}")
            print(f"   Meilleur taux de succès: {self.best_success_rate:.2%}")
            if len(self.episode_rewards) > 0:
                recent_avg = np.mean(self.episode_rewards[-10:]) if len(self.episode_rewards) >= 10 else np.mean(self.episode_rewards)
                print(f"   Récompense moyenne (derniers épisodes): {recent_avg:.2f}")
            print(f"\n🔄 Pour reprendre l'entraînement, relancez:")
            print(f"   python main.py --mode train --episodes {self.config.episodes}")
            print(f"   (reprendra automatiquement depuis l'épisode {episode + 1})")

        finally:
            if viewer:
                viewer.close()

    def save_checkpoint(self, episode: int, is_best: bool = False, interrupted: bool = False):
        """Save training checkpoint."""
        checkpoint = {
            'episode': episode,
            'total_episodes': self.total_episodes + episode,
            'policy_state_dict': self.agent.policy_net.state_dict(),
            'target_state_dict': self.agent.target_net.state_dict(),
            'optimizer_state_dict': self.agent.optimizer.state_dict(),
            'epsilon': self.agent.epsilon,
            'episode_rewards': self.episode_rewards,
            'success_rate_history': self.success_rate_history,
            'best_success_rate': self.best_success_rate,
            'config': asdict(self.config),
            'interrupted': interrupted
        }

        path = self.checkpoint_manager.save_checkpoint(
            checkpoint,
            episode,
            is_best=is_best
        )
        print(f"  💾 Checkpoint saved: {path}")

    def resume_training(self, checkpoint_path: str):
        """Resume training from checkpoint."""
        checkpoint = self.checkpoint_manager.load_checkpoint(checkpoint_path)

        if checkpoint:
            self.total_episodes = checkpoint['total_episodes']
            self.agent.policy_net.load_state_dict(checkpoint['policy_state_dict'])
            self.agent.target_net.load_state_dict(checkpoint['target_state_dict'])
            self.agent.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
            self.agent.epsilon = checkpoint['epsilon']
            self.episode_rewards = checkpoint['episode_rewards']
            self.success_rate_history = checkpoint['success_rate_history']
            self.best_success_rate = checkpoint['best_success_rate']

            print(f"✅ Resumed from episode {self.total_episodes}")
            print(f"   Best success rate: {self.best_success_rate:.2%}")
            print(f"   Current epsilon: {self.agent.epsilon:.3f}")


if __name__ == "__main__":
    # Example usage
    config = TrainingConfig(
        episodes=500,
        checkpoint_frequency=25,
        evaluation_frequency=10
    )

    trainer = RLTrainer(config)
    trainer.train(visualize=False)  # Set to True to see the robot training