"""
Training module for autonomous robotic grasping.

This module contains reinforcement learning components for training
the robot to grasp objects autonomously.
"""

from .trainer import RLTrainer, TrainingConfig, AutonomousGraspingAgent
from .rewards import RewardCalculator, ShapedRewardCalculator, SparseRewardCalculator
from .checkpoints import CheckpointManager, ModelExporter

__all__ = [
    'RLTrainer',
    'TrainingConfig',
    'AutonomousGraspingAgent',
    'RewardCalculator',
    'ShapedRewardCalculator',
    'SparseRewardCalculator',
    'CheckpointManager',
    'ModelExporter'
]