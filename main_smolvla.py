#!/usr/bin/env python3
"""
SmolVLA-based Robotic Grasping System
Using LeRobot's SmolVLA policy for autonomous manipulation
"""

import argparse
import mujoco
import numpy as np
import torch
from pathlib import Path
from transformers import AutoTokenizer

# LeRobot imports
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
from lerobot.policies.smolvla.configuration_smolvla import SmolVLAConfig

# Import our existing robot XML
from config.robot_config import ROBOT_XML


def initialize_robot_state(data: mujoco.MjData):
    """Initialize robot to a safe starting position."""
    # Set joint positions
    data.qpos[0] = 0.0      # joint1
    data.qpos[1] = -0.5     # joint2
    data.qpos[2] = 0.3      # joint3
    data.qpos[3] = 0.0      # wrist
    data.qpos[4] = 0.04     # left gripper (open)
    data.qpos[5] = -0.04    # right gripper (open)

    # Cube position
    data.qpos[6:9] = [0.5, 0.0, 0.05]  # x, y, z
    data.qpos[9:13] = [1, 0, 0, 0]     # quaternion


class SmolVLAController:
    """Controller using SmolVLA policy for autonomous grasping."""

    def __init__(self, model: mujoco.MjModel, data: mujoco.MjData,
                 pretrained_path: str = "lerobot/smolvla_base"):
        self.model = model
        self.data = data
        self.device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

        print(f"🤖 Loading SmolVLA policy from: {pretrained_path}")
        print(f"📱 Using device: {self.device}")

        # Load SmolVLA policy
        try:
            self.policy = SmolVLAPolicy.from_pretrained(pretrained_path)
            self.policy = self.policy.to(self.device)
            self.policy.eval()
            print("✅ SmolVLA policy loaded successfully!")
        except Exception as e:
            print(f"❌ Error loading SmolVLA: {e}")
            print("📝 Using default configuration...")
            config = SmolVLAConfig()
            self.policy = SmolVLAPolicy(config)
            self.policy = self.policy.to(self.device)
            self.policy.eval()

        # Camera rendering
        self.renderer = mujoco.Renderer(model, height=480, width=640)

        # Task instruction and tokenizer
        self.instruction = "Grasp the red cube and lift it up"
        try:
            self.tokenizer = AutoTokenizer.from_pretrained("HuggingFaceTB/SmolVLM2-500M-Video-Instruct")
        except:
            # Fallback to a general tokenizer if SmolVLM tokenizer not available
            self.tokenizer = AutoTokenizer.from_pretrained("gpt2")

    def get_observation(self):
        """Get current observation (camera + sensors)."""
        # Render camera view
        self.renderer.update_scene(self.data, camera="external")
        image = self.renderer.render()

        # Get sensor data
        gripper_sensor_id = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_SENSOR, "gripper_pos"
        )
        cube_sensor_id = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_SENSOR, "cube_pos"
        )

        gripper_pos = self.data.sensordata[gripper_sensor_id:gripper_sensor_id + 3]
        cube_pos = self.data.sensordata[cube_sensor_id:cube_sensor_id + 3]

        # Joint positions
        joint_pos = self.data.qpos[:6].copy()

        # Prepare observation for SmolVLA (expects camera1/2/3 keys)
        image_tensor = torch.from_numpy(image).permute(2, 0, 1).float().unsqueeze(0).to(self.device)  # [1, 3, H, W]

        # Tokenize instruction
        tokens = self.tokenizer(self.instruction, return_tensors="pt", padding=True, truncation=True)
        language_tokens = tokens["input_ids"].to(self.device)  # [1, seq_len]
        attention_mask = tokens["attention_mask"].bool().to(self.device)  # [1, seq_len] - convert to bool

        obs = {
            "observation.images.camera1": image_tensor,  # Use camera1 as expected by SmolVLA
            "observation.state": torch.from_numpy(joint_pos).float().unsqueeze(0).to(self.device),  # [1, 6]
            "observation.language.tokens": language_tokens,  # Tokenized instruction
            "observation.language.attention_mask": attention_mask,  # Attention mask for tokens (bool type)
        }

        return obs

    def compute_action(self):
        """Compute action using SmolVLA policy."""
        # Get observation
        obs = self.get_observation()

        # Get action from policy
        with torch.no_grad():
            try:
                action = self.policy.select_action(obs)

                # Extract action values
                if isinstance(action, dict) and "action" in action:
                    action_array = action["action"].cpu().numpy().flatten()
                elif isinstance(action, torch.Tensor):
                    action_array = action.cpu().numpy().flatten()
                else:
                    action_array = np.array(action).flatten()

                # Ensure correct action dimension (6 DOF)
                if len(action_array) < 6:
                    action_array = np.pad(action_array, (0, 6 - len(action_array)))
                elif len(action_array) > 6:
                    action_array = action_array[:6]

                return action_array

            except Exception as e:
                print(f"⚠️ Action computation error: {e}")
                # Fallback: no movement
                return np.zeros(6)

    def is_complete(self):
        """Check if task is complete (cube lifted)."""
        cube_sensor_id = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_SENSOR, "cube_pos"
        )
        cube_pos = self.data.sensordata[cube_sensor_id:cube_sensor_id + 3]

        # Task complete if cube lifted > 25cm
        return cube_pos[2] > 0.25


def demo_mode(args):
    """Run SmolVLA demo mode."""
    print("\n🤖 SmolVLA DEMO MODE")
    print("=" * 60)
    print("🧠 Using SmolVLA - Vision-Language-Action Model for Robotics")
    print("=" * 60)

    # Load MuJoCo model
    model = mujoco.MjModel.from_xml_string(ROBOT_XML)
    data = mujoco.MjData(model)

    # Initialize robot state
    initialize_robot_state(data)
    mujoco.mj_forward(model, data)

    # Initialize SmolVLA controller
    controller = SmolVLAController(model, data)

    print("\n📺 Starting SmolVLA autonomous control...")

    # Use manual control loop
    import time
    step_count = 0
    max_steps = 2000

    # Callback function
    def control_callback(m, d):
        nonlocal step_count

        # Compute action from SmolVLA
        action = controller.compute_action()
        d.ctrl[:] = action

        step_count += 1

        # Print progress
        if step_count % 100 == 0:
            elapsed = time.time() - control_callback.start_time
            print(f"Step {step_count} | Time: {elapsed:.1f}s")

        # Check completion
        if controller.is_complete():
            print(f"\n✅ Task completed in {step_count} steps!")
            return True
        elif step_count >= max_steps:
            print(f"\n⏱️ Max steps reached ({max_steps})")
            return True

        return False

    control_callback.start_time = time.time()

    # Run simulation with active control loop
    try:
        with mujoco.viewer.launch_passive(model, data) as viewer:
            while viewer.is_running():
                step_start = time.time()

                if control_callback(model, data):
                    time.sleep(2)
                    break

                mujoco.mj_step(model, data)
                viewer.sync()

                # Synchronisation temps réel pour mouvement fluide
                time_until_next_step = model.opt.timestep - (time.time() - step_start)
                if time_until_next_step > 0:
                    time.sleep(time_until_next_step)
    except (RuntimeError, AttributeError):
        # Fallback: headless simulation
        print("⚠️ Viewer requires mjpython on macOS, running headless...")
        while step_count < max_steps:
            step_start = time.time()

            if control_callback(model, data):
                break

            mujoco.mj_step(model, data)

            # Synchronisation temps réel
            time_until_next_step = model.opt.timestep - (time.time() - step_start)
            if time_until_next_step > 0:
                time.sleep(time_until_next_step)

    print("\n✅ Demo complete!")


def train_mode(args):
    """Train SmolVLA on custom data."""
    print("\n⚠️ SmolVLA training requires LeRobot framework")
    print("📚 Use: lerobot-train --policy.type=smolvla --dataset.repo_id=your_dataset")
    print("\nFor this demo, SmolVLA is used in inference mode only.")


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(description="SmolVLA Robotic Grasping")
    parser.add_argument("--mode", type=str, default="demo",
                       choices=["demo", "train"],
                       help="Mode: demo or train")
    parser.add_argument("--model", type=str, default="lerobot/smolvla_base",
                       help="SmolVLA model path")

    args = parser.parse_args()

    print("""
================================================================================
🤖 SmolVLA ROBOTIC GRASPING SYSTEM
================================================================================

📦 Framework: MuJoCo + LeRobot
🧠 Model: SmolVLA (Vision-Language-Action Model)
🎯 Task: Vision-guided autonomous grasping

================================================================================
    """)

    if args.mode == "demo":
        demo_mode(args)
    elif args.mode == "train":
        train_mode(args)


if __name__ == "__main__":
    main()
