#!/usr/bin/env python3
"""
🎮 Collecte de Démonstrations - Téléopération
Contrôle le robot manuellement pour créer des données d'entraînement
"""

import argparse
import mujoco
import mujoco.viewer
import numpy as np
import h5py
import time
from pathlib import Path
from datetime import datetime

from config.robot_config import ROBOT_XML


class TeleopRecorder:
    """Enregistre les démonstrations en téléopération."""

    def __init__(self, output_dir="demos"):
        self.model = mujoco.MjModel.from_xml_string(ROBOT_XML)
        self.data = mujoco.MjData(self.model)

        # Créer dossier de sortie
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(exist_ok=True)

        # Données de l'épisode
        self.recording = False
        self.episode_data = {
            "observations": [],
            "actions": [],
            "rewards": [],
        }

        # Renderer pour caméra
        self.renderer = mujoco.Renderer(self.model, height=480, width=640)

        # Initialiser robot
        self.reset_robot()

        print("\n" + "="*60)
        print("🎮 MODE TÉLÉOPÉRATION - Collecte de Démonstrations")
        print("="*60)
        print("\n📝 CONTRÔLES:")
        print("  • Touches Q/W/E/R/T/Y : Contrôler les 6 joints")
        print("  • A/S/D/F/G/H       : Direction inverse")
        print("  • ESPACE            : Démarrer/Arrêter enregistrement")
        print("  • ENTER             : Sauvegarder épisode")
        print("  • R                 : Reset robot")
        print("  • ESC               : Quitter")
        print("="*60 + "\n")

    def reset_robot(self):
        """Réinitialise le robot."""
        self.data.qpos[0] = 0.0
        self.data.qpos[1] = -0.5
        self.data.qpos[2] = 0.3
        self.data.qpos[3] = 0.0
        self.data.qpos[4] = 0.04
        self.data.qpos[5] = -0.04

        # Cube
        self.data.qpos[6:9] = [0.5, 0.0, 0.05]
        self.data.qpos[9:13] = [1, 0, 0, 0]

        mujoco.mj_forward(self.model, self.data)

    def get_observation(self):
        """Obtient l'observation actuelle."""
        # Image caméra
        self.renderer.update_scene(self.data, camera="external")
        image = self.renderer.render()

        # État des joints
        joint_pos = self.data.qpos[:6].copy()

        # Position du cube (pour calcul de reward)
        cube_sensor_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SENSOR, "cube_pos")
        cube_pos = self.data.sensordata[cube_sensor_id:cube_sensor_id + 3]

        return {
            "image": image,
            "joint_pos": joint_pos,
            "cube_pos": cube_pos,
        }

    def compute_reward(self, obs):
        """Calcule la récompense (cube levé = +1)."""
        return 1.0 if obs["cube_pos"][2] > 0.25 else 0.0

    def save_episode(self):
        """Sauvegarde l'épisode enregistré."""
        if len(self.episode_data["observations"]) == 0:
            print("⚠️ Aucune donnée à sauvegarder")
            return

        # Nom du fichier
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = self.output_dir / f"demo_{timestamp}.hdf5"

        # Sauvegarder en HDF5
        with h5py.File(filename, "w") as f:
            # Images
            images = np.array([obs["image"] for obs in self.episode_data["observations"]])
            f.create_dataset("observations/images", data=images, compression="gzip")

            # Joints
            joints = np.array([obs["joint_pos"] for obs in self.episode_data["observations"]])
            f.create_dataset("observations/joint_pos", data=joints)

            # Actions
            actions = np.array(self.episode_data["actions"])
            f.create_dataset("actions", data=actions)

            # Rewards
            rewards = np.array(self.episode_data["rewards"])
            f.create_dataset("rewards", data=rewards)

            # Métadonnées
            f.attrs["num_steps"] = len(self.episode_data["observations"])
            f.attrs["task"] = "grasp_cube"

        print(f"✅ Épisode sauvegardé: {filename}")
        print(f"   Steps: {len(self.episode_data['observations'])}")
        print(f"   Reward total: {sum(self.episode_data['rewards']):.2f}")

        # Reset pour nouvel épisode
        self.episode_data = {
            "observations": [],
            "actions": [],
            "rewards": [],
        }

    def run(self):
        """Lance la téléopération."""
        # Action courante
        action = np.zeros(6)
        joint_speed = 0.01

        def key_callback(keycode):
            nonlocal action

            # Enregistrement
            if keycode == 32:  # SPACE
                self.recording = not self.recording
                print(f"{'🔴 ENREGISTREMENT' if self.recording else '⏸️ PAUSE'}")

            elif keycode == 13:  # ENTER
                self.save_episode()
                self.reset_robot()

            elif keycode == 82 or keycode == 114:  # R
                self.reset_robot()
                print("🔄 Robot réinitialisé")

            # Contrôles des joints
            elif keycode == 81 or keycode == 113:  # Q
                action[0] = joint_speed
            elif keycode == 65:  # A
                action[0] = -joint_speed
            elif keycode == 87 or keycode == 119:  # W
                action[1] = joint_speed
            elif keycode == 83 or keycode == 115:  # S
                action[1] = -joint_speed
            elif keycode == 69 or keycode == 101:  # E
                action[2] = joint_speed
            elif keycode == 68 or keycode == 100:  # D
                action[2] = -joint_speed
            elif keycode == 82 or keycode == 114:  # R (déjà géré)
                pass
            elif keycode == 70 or keycode == 102:  # F
                action[3] = -joint_speed
            elif keycode == 84 or keycode == 116:  # T
                action[4] = joint_speed
            elif keycode == 71 or keycode == 103:  # G
                action[4] = -joint_speed
            elif keycode == 89 or keycode == 121:  # Y
                action[5] = joint_speed
            elif keycode == 72 or keycode == 104:  # H
                action[5] = -joint_speed

        with mujoco.viewer.launch_passive(self.model, self.data, key_callback=key_callback) as viewer:
            while viewer.is_running():
                step_start = time.time()

                # Obtenir observation
                obs = self.get_observation()

                # Si enregistrement actif
                if self.recording:
                    self.episode_data["observations"].append(obs)
                    self.episode_data["actions"].append(action.copy())
                    self.episode_data["rewards"].append(self.compute_reward(obs))

                # Appliquer action
                self.data.ctrl[:] = action
                mujoco.mj_step(self.model, self.data)

                # Reset action (pas de maintien)
                action = np.zeros(6)

                viewer.sync()

                # Synchronisation temps réel pour mouvement fluide
                time_until_next_step = self.model.opt.timestep - (time.time() - step_start)
                if time_until_next_step > 0:
                    time.sleep(time_until_next_step)


def main():
    parser = argparse.ArgumentParser(description="Collecte de démonstrations")
    parser.add_argument("--output", type=str, default="demos",
                       help="Dossier de sortie")
    args = parser.parse_args()

    print("""
╔══════════════════════════════════════════════════════════════╗
║         🎮 COLLECTE DE DÉMONSTRATIONS                        ║
╚══════════════════════════════════════════════════════════════╝

🎯 Objectif: Montrer au robot comment saisir le cube

📝 Instructions:
1. Utilise les touches pour bouger le robot
2. Appuie sur ESPACE pour commencer à enregistrer
3. Guide le robot pour saisir et lever le cube
4. Appuie sur ENTER pour sauvegarder
5. Répète 10-20 fois pour avoir assez de données

💡 Astuce: Varie un peu les trajectoires pour que le robot
          apprenne à généraliser!
    """)

    recorder = TeleopRecorder(output_dir=args.output)
    recorder.run()


if __name__ == "__main__":
    main()
