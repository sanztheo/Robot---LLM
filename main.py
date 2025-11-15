"""
Main entry point for autonomous AI-driven robotic grasping system.

This module provides three modes:
1. Train: Train the AI agent using reinforcement learning
2. Inference: Run the trained AI model autonomously
3. Demo: Show the original programmatic controller

Usage:
    python main.py --mode train [--episodes 500] [--visualize]
    python main.py --mode inference [--checkpoint path/to/model.pth]
    python main.py --mode demo
"""

import argparse
import mujoco
import mujoco.viewer
import time
import sys
from pathlib import Path

from config.robot_config import ROBOT_XML, SimulationConfig
from models.vla_model import VisionModel
from controllers.grasping_controller import GraspingController
from controllers.autonomous_controller import AutonomousGraspingController, HybridController
from training.trainer import RLTrainer, TrainingConfig
from training.checkpoints import CheckpointManager
from utils.helpers import (
    initialize_robot_state,
    print_banner,
    print_controls,
    print_status,
    print_completion_status
)


def train_mode(args):
    """Run training mode for RL agent."""
    print("\n🎓 TRAINING MODE - Teaching AI to Grasp Autonomously")
    print("=" * 60)

    # Configure training
    config = TrainingConfig(
        episodes=args.episodes,
        checkpoint_frequency=max(10, args.episodes // 20),
        evaluation_frequency=max(5, args.episodes // 20)
    )

    # AUTO-RESUME: Détecte et reprend automatiquement depuis le dernier checkpoint
    checkpoint_manager = CheckpointManager()

    if args.resume:
        # L'utilisateur a spécifié un checkpoint
        print(f"📂 Resuming training from: {args.resume}")
        trainer = RLTrainer(config, resume_from=args.resume)
    else:
        # Chercher automatiquement le dernier checkpoint
        latest_checkpoint = checkpoint_manager.load_latest()
        if latest_checkpoint:
            episode_num = latest_checkpoint.get('episode', 0)
            print(f"🔄 AUTO-RESUME détecté!")
            print(f"   Dernier checkpoint: Episode {episode_num}")
            print(f"   Meilleur taux de succès: {latest_checkpoint.get('best_success_rate', 0):.2%}")
            print(f"   Reprend l'entraînement...")
            trainer = RLTrainer(config, resume_from=checkpoint_manager.checkpoint_dir / f"checkpoint_episode_{episode_num}.pth")
        else:
            print("🆕 Nouveau entraînement (aucun checkpoint trouvé)")
            trainer = RLTrainer(config)

    # Start training
    trainer.train(visualize=args.visualize)

    # Show final summary
    checkpoint_manager = CheckpointManager()
    summary = checkpoint_manager.get_training_summary()

    print("\n" + "=" * 60)
    print("📊 TRAINING SUMMARY")
    print("=" * 60)
    print(f"Total Episodes Trained: {summary['total_episodes']}")
    print(f"Best Success Rate: {summary['best_success_rate']:.2%}")
    print(f"Best Episode: {summary['best_episode']}")
    print(f"Checkpoints Saved: {summary['num_checkpoints']}")
    print(f"\n✅ Training complete! Run inference mode to see the trained AI in action:")
    print(f"   python main.py --mode inference")


def inference_mode(args):
    """Run inference mode with trained AI model."""
    print("\n🤖 INFERENCE MODE - Autonomous AI Grasping")
    print("=" * 60)

    # Load MuJoCo model
    model = mujoco.MjModel.from_xml_string(ROBOT_XML)
    data = mujoco.MjData(model)

    # Initialize vision model
    vision_model = VisionModel(use_vision_model=True)

    # Initialize autonomous controller
    if args.hybrid:
        print("🔄 Using Hybrid Controller (AI + Programmatic fallback)")
        controller = HybridController(model, data, vision_model)
    else:
        print("🧠 Using Pure AI Controller")
        controller = AutonomousGraspingController(
            model, data, vision_model,
            checkpoint_path=args.checkpoint
        )

    # Set initial robot configuration
    initialize_robot_state(data)
    mujoco.mj_forward(model, data)

    print("\n📺 Opening simulation viewer...")
    print("   The AI will autonomously control the robot to grasp the cube")
    print("   Close the viewer window to exit\n")

    # Run simulation with active controller
    print("✅ AI model loaded! Starting autonomous control...")

    # Use viewer.launch with a custom control callback
    import time

    # Track execution state
    class ControlState:
        def __init__(self):
            self.step_count = 0
            self.max_steps = 2000
            self.start_time = time.time()

    state = ControlState()

    def control_callback(m, d):
        """Active control callback that runs every frame."""
        # Compute action from AI controller
        action = controller.compute_action()
        d.ctrl[:] = action

        state.step_count += 1

        # Print progress every 100 steps
        if state.step_count % 100 == 0:
            elapsed = time.time() - state.start_time
            if hasattr(controller, 'get_distance_to_cube'):
                print(f"Step {state.step_count} | Time: {elapsed:.1f}s | Cube distance: {controller.get_distance_to_cube():.3f}m")
            else:
                print(f"Step {state.step_count} | Time: {elapsed:.1f}s")

        # Check completion
        if hasattr(controller, 'is_complete') and controller.is_complete():
            print(f"\n✅ AI completed task in {state.step_count} steps!")
        elif state.step_count >= state.max_steps:
            print(f"\n⏱️ Max steps reached ({state.max_steps})")

    # Launch viewer with our control callback
    try:
        with mujoco.viewer.launch_passive(model, data) as viewer:
            while viewer.is_running():
                control_callback(model, data)
                mujoco.mj_step(model, data)
                viewer.sync()
                time.sleep(0.002)

                if (hasattr(controller, 'is_complete') and controller.is_complete()) or state.step_count >= state.max_steps:
                    time.sleep(2)
                    break
    except RuntimeError:
        # Fallback: headless simulation
        print("⚠️ Viewer requires mjpython on macOS, running headless simulation...")
        while state.step_count < state.max_steps:
            control_callback(model, data)
            mujoco.mj_step(model, data)
            time.sleep(0.002)

            if hasattr(controller, 'is_complete') and controller.is_complete():
                break

    print("\n✅ Simulation ended.")


def demo_mode(args):
    """Run demo mode with original programmatic controller."""
    print("\n🎮 DEMO MODE - Programmatic Controller")
    print("=" * 60)
    print("This shows the original hard-coded grasping behavior")

    # Load MuJoCo model
    model = mujoco.MjModel.from_xml_string(ROBOT_XML)
    data = mujoco.MjData(model)

    # Initialize vision model (geometric only for demo)
    vision_model = VisionModel(use_vision_model=False)

    # Initialize programmatic controller
    controller = GraspingController(model, data, vision_model)

    # Set initial robot configuration
    initialize_robot_state(data)
    mujoco.mj_forward(model, data)

    print_controls()

    # Run simulation with active control loop
    print("\n📺 Opening simulation viewer...")
    print("✅ Starting programmatic controller...")

    # Use viewer.launch with a custom control callback
    import time

    # Track execution state
    class ControlState:
        def __init__(self):
            self.step_count = 0
            self.max_steps = 2000
            self.start_time = time.time()

    state = ControlState()

    def control_callback(m, d):
        """Active control callback that runs every frame."""
        # Compute action from controller
        action = controller.compute_action()
        d.ctrl[:] = action

        state.step_count += 1

        # Print progress every 100 steps
        if state.step_count % 100 == 0:
            elapsed = time.time() - state.start_time
            if hasattr(controller, 'get_distance_to_cube'):
                print(f"Step {state.step_count} | Time: {elapsed:.1f}s | Cube distance: {controller.get_distance_to_cube():.3f}m")
            else:
                print(f"Step {state.step_count} | Time: {elapsed:.1f}s")

        # Check completion
        if controller.is_complete():
            print(f"\n✅ Task completed in {state.step_count} steps!")
        elif state.step_count >= state.max_steps:
            print(f"\n⏱️ Max steps reached ({state.max_steps})")

    # Launch viewer with our control callback
    try:
        with mujoco.viewer.launch_passive(model, data) as viewer:
            while viewer.is_running():
                control_callback(model, data)
                mujoco.mj_step(model, data)
                viewer.sync()
                time.sleep(0.002)

                if controller.is_complete() or state.step_count >= state.max_steps:
                    time.sleep(2)
                    break
    except RuntimeError:
        # Fallback: headless simulation
        print("⚠️ Viewer requires mjpython on macOS, running headless simulation...")
        while state.step_count < state.max_steps:
            control_callback(model, data)
            mujoco.mj_step(model, data)
            time.sleep(0.002)

            if controller.is_complete():
                break

    print("\n✅ Demo complete!")


def evaluate_mode(args):
    """Evaluate a trained model."""
    print("\n📊 EVALUATION MODE - Testing Trained Model")
    print("=" * 60)

    from training.trainer import RLTrainer, TrainingConfig

    # Load trainer with checkpoint
    config = TrainingConfig()
    trainer = RLTrainer(config, resume_from=args.checkpoint)

    # Run evaluation
    eval_stats = trainer.evaluate(num_episodes=args.eval_episodes)

    print("\n" + "=" * 60)
    print("📈 EVALUATION RESULTS")
    print("=" * 60)
    print(f"Episodes Evaluated: {eval_stats['num_episodes']}")
    print(f"Success Rate: {eval_stats['success_rate']:.2%}")
    print(f"Average Reward: {eval_stats['avg_reward']:.2f}")


def list_checkpoints():
    """List all available checkpoints."""
    print("\n📁 AVAILABLE CHECKPOINTS")
    print("=" * 60)

    checkpoint_manager = CheckpointManager()
    checkpoints = checkpoint_manager.list_checkpoints()

    if not checkpoints:
        print("No checkpoints found. Train a model first with:")
        print("  python main.py --mode train")
        return

    for i, ckpt in enumerate(checkpoints):
        print(f"\n{i+1}. {ckpt['file']}")
        print(f"   Path: {ckpt['path']}")
        print(f"   Size: {ckpt['size']:.2f} MB")
        print(f"   Modified: {ckpt['modified']}")
        if ckpt.get('is_best'):
            print(f"   🏆 BEST MODEL - Success Rate: {ckpt.get('success_rate', 0):.2%}")

    summary = checkpoint_manager.get_training_summary()
    print(f"\nTotal Episodes Trained: {summary['total_episodes']}")
    print(f"Best Success Rate: {summary['best_success_rate']:.2%}")


def main():
    """Main entry point with argument parsing."""
    parser = argparse.ArgumentParser(
        description='Autonomous AI-Driven Robotic Grasping System'
    )

    parser.add_argument(
        '--mode',
        choices=['train', 'inference', 'demo', 'evaluate'],
        default='inference',
        help='Operation mode (default: inference)'
    )

    # Training arguments
    parser.add_argument(
        '--episodes',
        type=int,
        default=100,
        help='Number of training episodes (default: 100)'
    )
    parser.add_argument(
        '--visualize',
        action='store_true',
        help='Show visualization during training'
    )
    parser.add_argument(
        '--resume',
        type=str,
        default=None,
        help='Resume training from checkpoint'
    )

    # Inference arguments
    parser.add_argument(
        '--checkpoint',
        type=str,
        default=None,
        help='Path to model checkpoint for inference'
    )
    parser.add_argument(
        '--hybrid',
        action='store_true',
        help='Use hybrid controller (AI + programmatic)'
    )

    # Evaluation arguments
    parser.add_argument(
        '--eval-episodes',
        type=int,
        default=20,
        help='Number of episodes for evaluation (default: 20)'
    )

    # Utility arguments
    parser.add_argument(
        '--list-checkpoints',
        action='store_true',
        help='List all available checkpoints'
    )

    args = parser.parse_args()

    # Print startup banner
    print_banner()

    # Handle utility commands
    if args.list_checkpoints:
        list_checkpoints()
        return

    # Run selected mode
    if args.mode == 'train':
        train_mode(args)
    elif args.mode == 'inference':
        inference_mode(args)
    elif args.mode == 'demo':
        demo_mode(args)
    elif args.mode == 'evaluate':
        evaluate_mode(args)
    else:
        print(f"Unknown mode: {args.mode}")
        parser.print_help()


if __name__ == "__main__":
    main()