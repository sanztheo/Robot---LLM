#!/usr/bin/env python3
"""
🤖 SmolVLA Robot Control - Interface Simple avec Contrôles
Système de manipulation robotique avec modèle Vision-Language-Action
"""

import argparse
import mujoco
import mujoco.viewer
import numpy as np
import torch
import time
from transformers import AutoTokenizer

# LeRobot imports
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
from lerobot.policies.smolvla.configuration_smolvla import SmolVLAConfig
from config.robot_config import ROBOT_XML


class SmolVLARobot:
    """Contrôleur robotique avec SmolVLA et interface interactive."""

    def __init__(self, model_path="lerobot/smolvla_base"):
        # MuJoCo setup
        self.model = mujoco.MjModel.from_xml_string(ROBOT_XML)
        self.data = mujoco.MjData(self.model)

        # Device
        self.device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

        # SmolVLA policy
        print(f"🤖 Chargement SmolVLA depuis: {model_path}")
        print(f"📱 Device: {self.device}")

        try:
            self.policy = SmolVLAPolicy.from_pretrained(model_path)
            self.policy = self.policy.to(self.device)
            self.policy.eval()
            print("✅ SmolVLA chargé avec succès!")
        except Exception as e:
            print(f"⚠️ Utilisation config par défaut: {e}")
            config = SmolVLAConfig()
            self.policy = SmolVLAPolicy(config)
            self.policy = self.policy.to(self.device)
            self.policy.eval()

        # Tokenizer pour instructions
        try:
            self.tokenizer = AutoTokenizer.from_pretrained("HuggingFaceTB/SmolVLM2-500M-Video-Instruct")
        except:
            self.tokenizer = AutoTokenizer.from_pretrained("gpt2")

        # Renderer pour caméra
        self.renderer = mujoco.Renderer(self.model, height=480, width=640)

        # Task
        self.instruction = "Grasp the red cube and lift it up"

        # État
        self.running = False
        self.step_count = 0

        # Initialiser position
        self.reset_robot()

    def reset_robot(self):
        """Réinitialise le robot à une position de départ."""
        self.data.qpos[0] = 0.0      # joint1
        self.data.qpos[1] = -0.5     # joint2
        self.data.qpos[2] = 0.3      # joint3
        self.data.qpos[3] = 0.0      # wrist
        self.data.qpos[4] = 0.04     # left gripper (open)
        self.data.qpos[5] = -0.04    # right gripper (open)

        # Cube
        self.data.qpos[6:9] = [0.5, 0.0, 0.05]  # x, y, z
        self.data.qpos[9:13] = [1, 0, 0, 0]     # quaternion

        mujoco.mj_forward(self.model, self.data)
        self.step_count = 0
        print("🔄 Robot réinitialisé")

    def get_observation(self):
        """Obtient l'observation actuelle pour SmolVLA."""
        # Image caméra
        self.renderer.update_scene(self.data, camera="external")
        image = self.renderer.render()
        image_tensor = torch.from_numpy(image).permute(2, 0, 1).float().unsqueeze(0).to(self.device)

        # État des joints
        joint_pos = self.data.qpos[:6].copy()

        # Tokenize instruction
        tokens = self.tokenizer(self.instruction, return_tensors="pt", padding=True, truncation=True)
        language_tokens = tokens["input_ids"].to(self.device)
        attention_mask = tokens["attention_mask"].bool().to(self.device)

        return {
            "observation.images.camera1": image_tensor,
            "observation.state": torch.from_numpy(joint_pos).float().unsqueeze(0).to(self.device),
            "observation.language.tokens": language_tokens,
            "observation.language.attention_mask": attention_mask,
        }

    def get_action(self):
        """Obtient l'action de SmolVLA."""
        obs = self.get_observation()

        with torch.no_grad():
            try:
                action = self.policy.select_action(obs)

                if isinstance(action, dict) and "action" in action:
                    action_array = action["action"].cpu().numpy().flatten()
                elif isinstance(action, torch.Tensor):
                    action_array = action.cpu().numpy().flatten()
                else:
                    action_array = np.array(action).flatten()

                # Assurer 6 DOF
                if len(action_array) < 6:
                    action_array = np.pad(action_array, (0, 6 - len(action_array)))
                elif len(action_array) > 6:
                    action_array = action_array[:6]

                return action_array
            except Exception as e:
                print(f"⚠️ Erreur action: {e}")
                return np.zeros(6)

    def is_task_complete(self):
        """Vérifie si le cube est levé."""
        cube_sensor_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SENSOR, "cube_pos")
        cube_pos = self.data.sensordata[cube_sensor_id:cube_sensor_id + 3]
        return cube_pos[2] > 0.25

    def step(self):
        """Un pas de simulation."""
        if self.running:
            action = self.get_action()
            self.data.ctrl[:] = action
            mujoco.mj_step(self.model, self.data)
            self.step_count += 1

            if self.step_count % 100 == 0:
                print(f"Step {self.step_count}")

            if self.is_task_complete():
                print(f"✅ Tâche réussie en {self.step_count} steps!")
                self.running = False

    def run_interactive(self):
        """Lance la simulation avec interface interactive."""
        print("\n" + "="*60)
        print("🎮 CONTRÔLES INTERACTIFS")
        print("="*60)
        print("ESPACE : Run/Pause la simulation")
        print("R      : Reset le robot")
        print("ESC    : Quitter")
        print("="*60 + "\n")

        def key_callback(keycode):
            if keycode == 32:  # SPACE
                self.running = not self.running
                print(f"{'▶️ RUN' if self.running else '⏸️ PAUSE'}")
            elif keycode == 82 or keycode == 114:  # R ou r
                self.reset_robot()

        with mujoco.viewer.launch_passive(self.model, self.data, key_callback=key_callback) as viewer:
            while viewer.is_running():
                step_start = time.time()

                self.step()
                viewer.sync()

                # Synchronisation temps réel pour mouvement fluide
                time_until_next_step = self.model.opt.timestep - (time.time() - step_start)
                if time_until_next_step > 0:
                    time.sleep(time_until_next_step)


def main():
    parser = argparse.ArgumentParser(description="SmolVLA Robot Control")
    parser.add_argument("--model", type=str, default="lerobot/smolvla_base",
                       help="Chemin du modèle SmolVLA")
    args = parser.parse_args()

    print("""
╔══════════════════════════════════════════════════════════════╗
║              🤖 SMOLVLA ROBOT CONTROL                        ║
╚══════════════════════════════════════════════════════════════╝

📦 Framework: MuJoCo + LeRobot
🧠 Modèle: SmolVLA (Vision-Language-Action)
🎯 Tâche: Saisir et lever le cube rouge
    """)

    robot = SmolVLARobot(model_path=args.model)
    robot.run_interactive()


if __name__ == "__main__":
    main()
