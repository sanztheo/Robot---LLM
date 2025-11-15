#!/usr/bin/env python3
"""
🤖 SmolVLA Robot Control - Apprentissage Continu
Système de manipulation robotique avec apprentissage en ligne
"""

import argparse
import mujoco
import mujoco.viewer
import numpy as np
import torch
import time
from pathlib import Path
from collections import deque
from transformers import AutoTokenizer
import json

# LeRobot imports
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
from lerobot.policies.smolvla.configuration_smolvla import SmolVLAConfig
from config.robot_config import ROBOT_XML


class OnlineLearner:
    """Apprentissage en ligne avec SmolVLA."""

    def __init__(self, model_path="lerobot/smolvla_base", checkpoint_dir="checkpoints"):
        # MuJoCo setup
        self.model = mujoco.MjModel.from_xml_string(ROBOT_XML)
        self.data = mujoco.MjData(self.model)

        # Device
        self.device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

        # Checkpoint management
        self.checkpoint_dir = Path(checkpoint_dir)
        self.checkpoint_dir.mkdir(exist_ok=True)

        # Load latest checkpoint or base model
        latest_checkpoint = self._get_latest_checkpoint()
        if latest_checkpoint:
            print(f"📂 Reprise depuis: {latest_checkpoint}")
            model_path = str(latest_checkpoint)
        else:
            print(f"🆕 Nouveau départ depuis: {model_path}")

        # SmolVLA policy
        print(f"📱 Device: {self.device}")
        try:
            self.policy = SmolVLAPolicy.from_pretrained(model_path)
            self.policy = self.policy.to(self.device)
            print("✅ SmolVLA chargé avec succès!")
        except Exception as e:
            print(f"⚠️ Utilisation config par défaut: {e}")
            config = SmolVLAConfig()
            self.policy = SmolVLAPolicy(config)
            self.policy = self.policy.to(self.device)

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
        self.total_steps = self._load_total_steps()
        self.episode_count = 0

        # Experience replay buffer
        self.buffer = deque(maxlen=1000)
        self.current_episode = []

        # Hyperparams apprentissage
        self.learning_rate = 1e-5
        self.train_every_n_steps = 100
        self.save_every_n_steps = 500
        self.batch_size = 32

        # Optimizer
        self.optimizer = torch.optim.Adam(self.policy.parameters(), lr=self.learning_rate)

        # Statistiques
        self.success_count = 0
        self.last_save_time = time.time()

        # Initialiser position
        self.reset_robot()

    def _get_latest_checkpoint(self):
        """Trouve le checkpoint le plus récent."""
        checkpoints = list(self.checkpoint_dir.glob("checkpoint_*.pt"))
        if not checkpoints:
            return None
        # Trier par numéro de step
        checkpoints.sort(key=lambda x: int(x.stem.split("_")[1]))
        return checkpoints[-1]

    def _load_total_steps(self):
        """Charge le compteur total de steps."""
        stats_file = self.checkpoint_dir / "stats.json"
        if stats_file.exists():
            with open(stats_file, "r") as f:
                stats = json.load(f)
                return stats.get("total_steps", 0)
        return 0

    def _save_stats(self):
        """Sauvegarde les statistiques."""
        stats_file = self.checkpoint_dir / "stats.json"
        stats = {
            "total_steps": self.total_steps,
            "success_count": self.success_count,
            "episode_count": self.episode_count,
        }
        with open(stats_file, "w") as f:
            json.dump(stats, f, indent=2)

    def reset_robot(self):
        """Réinitialise le robot à une position de départ."""
        self.data.qpos[0] = 0.0      # joint1
        self.data.qpos[1] = -0.5     # joint2
        self.data.qpos[2] = 0.3      # joint3
        self.data.qpos[3] = 0.0      # wrist
        self.data.qpos[4] = 0.04     # left gripper (open)
        self.data.qpos[5] = -0.04    # right gripper (open)

        # Cube avec position aléatoire pour variation
        x_offset = np.random.uniform(-0.1, 0.1)
        y_offset = np.random.uniform(-0.1, 0.1)
        self.data.qpos[6:9] = [0.5 + x_offset, 0.0 + y_offset, 0.05]  # x, y, z
        self.data.qpos[9:13] = [1, 0, 0, 0]     # quaternion

        mujoco.mj_forward(self.model, self.data)
        self.step_count = 0

        # Sauvegarder épisode précédent dans buffer
        if self.current_episode:
            self.buffer.extend(self.current_episode)
            self.current_episode = []

        self.episode_count += 1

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

    def get_action(self, obs, training=False):
        """Obtient l'action de SmolVLA."""
        if training:
            action = self.policy.select_action(obs)
        else:
            with torch.no_grad():
                action = self.policy.select_action(obs)

        try:
            if isinstance(action, dict) and "action" in action:
                action_tensor = action["action"]
                action_array = action_tensor.cpu().numpy().flatten() if isinstance(action_tensor, torch.Tensor) else np.array(action_tensor).flatten()
            elif isinstance(action, torch.Tensor):
                action_array = action.cpu().numpy().flatten()
            else:
                action_array = np.array(action).flatten()

            # Assurer 6 DOF
            if len(action_array) < 6:
                action_array = np.pad(action_array, (0, 6 - len(action_array)))
            elif len(action_array) > 6:
                action_array = action_array[:6]

            return action_array, action_tensor if training else None
        except Exception as e:
            print(f"⚠️ Erreur action: {e}")
            return np.zeros(6), None

    def compute_reward(self):
        """Calcule la récompense basée sur la hauteur du cube."""
        cube_sensor_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SENSOR, "cube_pos")
        cube_pos = self.data.sensordata[cube_sensor_id:cube_sensor_id + 3]

        # Récompense progressive pour la hauteur
        height = cube_pos[2]
        if height > 0.25:
            return 10.0  # Succès!
        elif height > 0.15:
            return 5.0   # Proche
        elif height > 0.10:
            return 2.0   # Début de levée
        else:
            return -0.1  # Pas encore levé

    def is_task_complete(self):
        """Vérifie si le cube est levé."""
        cube_sensor_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SENSOR, "cube_pos")
        cube_pos = self.data.sensordata[cube_sensor_id:cube_sensor_id + 3]
        return cube_pos[2] > 0.25

    def train_on_batch(self):
        """Entraîne le modèle sur un batch d'expériences."""
        if len(self.buffer) < self.batch_size:
            return None

        # Sample batch
        indices = np.random.choice(len(self.buffer), self.batch_size, replace=False)
        batch = [self.buffer[i] for i in indices]

        self.policy.train()
        total_loss = 0.0

        for obs, action_target, reward in batch:
            # Forward pass
            action_pred = self.policy.select_action(obs)

            # Loss: MSE entre action prédite et action cible, pondéré par reward
            if isinstance(action_pred, dict) and "action" in action_pred:
                action_pred_tensor = action_pred["action"]
            else:
                action_pred_tensor = action_pred

            loss = torch.nn.functional.mse_loss(action_pred_tensor, action_target)

            # Pondération par reward (les bonnes actions comptent plus)
            if reward > 0:
                loss = loss * (1.0 + reward / 10.0)

            # Backward
            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()

            total_loss += loss.item()

        self.policy.eval()
        avg_loss = total_loss / self.batch_size
        return avg_loss

    def save_checkpoint(self):
        """Sauvegarde un checkpoint du modèle."""
        checkpoint_path = self.checkpoint_dir / f"checkpoint_{self.total_steps}.pt"

        # Sauvegarder seulement les poids (pas toute la classe)
        self.policy.save_pretrained(str(self.checkpoint_dir / f"checkpoint_{self.total_steps}"))

        # Sauvegarder stats
        self._save_stats()

        print(f"💾 Checkpoint sauvegardé: {checkpoint_path.name} (Steps: {self.total_steps}, Succès: {self.success_count})")
        self.last_save_time = time.time()

    def step(self):
        """Un pas de simulation avec apprentissage."""
        if self.running:
            obs = self.get_observation()
            action, action_tensor = self.get_action(obs, training=True)

            # Appliquer action
            self.data.ctrl[:] = action
            mujoco.mj_step(self.model, self.data)

            # Calculer reward
            reward = self.compute_reward()

            # Stocker transition pour apprentissage
            if action_tensor is not None:
                self.current_episode.append((obs, action_tensor, reward))

            self.step_count += 1
            self.total_steps += 1

            # Affichage périodique
            if self.total_steps % 100 == 0:
                success_rate = (self.success_count / self.episode_count * 100) if self.episode_count > 0 else 0
                print(f"📊 Steps: {self.total_steps} | Épisodes: {self.episode_count} | Succès: {success_rate:.1f}% | Buffer: {len(self.buffer)}")

            # Entraînement périodique
            if self.total_steps % self.train_every_n_steps == 0 and len(self.buffer) >= self.batch_size:
                loss = self.train_on_batch()
                if loss is not None:
                    print(f"🧠 Entraînement... Loss: {loss:.4f}")

            # Sauvegarde périodique
            if self.total_steps % self.save_every_n_steps == 0:
                self.save_checkpoint()

            # Vérifier succès
            if self.is_task_complete():
                self.success_count += 1
                print(f"✅ Tâche réussie en {self.step_count} steps! (Total succès: {self.success_count})")
                self.reset_robot()

            # Auto-reset si trop long
            if self.step_count > 500:
                print("⏰ Temps écoulé, reset...")
                self.reset_robot()

    def run_interactive(self):
        """Lance la simulation avec interface interactive."""
        print("\n" + "="*60)
        print("🎮 CONTRÔLES - APPRENTISSAGE CONTINU")
        print("="*60)
        print("ESPACE : Run/Pause la simulation")
        print("R      : Reset le robot")
        print("S      : Sauvegarder maintenant")
        print("ESC    : Quitter (sauvegarde auto)")
        print("="*60)
        print(f"📊 Reprise: {self.total_steps} steps, {self.success_count} succès")
        print("="*60 + "\n")

        def key_callback(keycode):
            if keycode == 32:  # SPACE
                self.running = not self.running
                print(f"{'▶️ RUN' if self.running else '⏸️ PAUSE'}")
            elif keycode == 82 or keycode == 114:  # R ou r
                self.reset_robot()
                print("🔄 Robot réinitialisé")
            elif keycode == 83 or keycode == 115:  # S ou s
                self.save_checkpoint()

        try:
            with mujoco.viewer.launch_passive(self.model, self.data, key_callback=key_callback) as viewer:
                while viewer.is_running():
                    step_start = time.time()

                    self.step()
                    viewer.sync()

                    # Synchronisation temps réel pour mouvement fluide
                    time_until_next_step = self.model.opt.timestep - (time.time() - step_start)
                    if time_until_next_step > 0:
                        time.sleep(time_until_next_step)
        finally:
            # Sauvegarde finale en quittant
            print("\n💾 Sauvegarde finale avant de quitter...")
            self.save_checkpoint()
            print("👋 Au revoir! Tes progrès sont sauvegardés.")


def main():
    parser = argparse.ArgumentParser(description="SmolVLA Online Learning")
    parser.add_argument("--checkpoint-dir", type=str, default="checkpoints",
                       help="Dossier des checkpoints")
    args = parser.parse_args()

    print("""
╔══════════════════════════════════════════════════════════════╗
║         🤖 SMOLVLA - APPRENTISSAGE CONTINU                   ║
╚══════════════════════════════════════════════════════════════╝

📚 Apprentissage en Ligne Activé
✅ Plus tu laisses tourner, plus le robot s'améliore!
💾 Sauvegarde automatique toutes les 500 steps
🔄 Reprise automatique au redémarrage

🎯 Tâche: Saisir et lever le cube rouge
    """)

    learner = OnlineLearner(checkpoint_dir=args.checkpoint_dir)
    learner.run_interactive()


if __name__ == "__main__":
    main()
