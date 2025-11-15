#!/usr/bin/env python3
"""
📚 Entraînement SmolVLA - Script Simple
Entraîne SmolVLA sur des données de manipulation robotique
"""

import argparse
import torch
from pathlib import Path


def train_smolvla(dataset_id, output_dir, steps=10000, batch_size=32):
    """
    Entraîne SmolVLA sur un dataset.

    Args:
        dataset_id: ID du dataset HuggingFace (ex: "lerobot/pusht")
        output_dir: Dossier de sortie pour le modèle
        steps: Nombre de steps d'entraînement
        batch_size: Taille du batch
    """
    print(f"""
╔══════════════════════════════════════════════════════════════╗
║              📚 ENTRAÎNEMENT SMOLVLA                         ║
╚══════════════════════════════════════════════════════════════╝

📊 Dataset: {dataset_id}
📁 Output: {output_dir}
🔢 Steps: {steps}
📦 Batch size: {batch_size}
📱 Device: {'MPS' if torch.backends.mps.is_available() else 'CPU'}
    """)

    # Commande LeRobot pour entraîner
    import subprocess

    cmd = [
        "lerobot-train",
        f"--policy.type=smolvla",
        f"--dataset.repo_id={dataset_id}",
        f"--batch_size={batch_size}",
        f"--steps={steps}",
        f"--output_dir={output_dir}",
        "--wandb.enable=false",  # Désactiver wandb pour simplifier
    ]

    print("🚀 Lancement de l'entraînement...")
    print(f"📝 Commande: {' '.join(cmd)}\n")

    try:
        subprocess.run(cmd, check=True)
        print(f"\n✅ Entraînement terminé! Modèle sauvegardé dans: {output_dir}")
    except subprocess.CalledProcessError as e:
        print(f"\n❌ Erreur lors de l'entraînement: {e}")
        print("\n💡 ALTERNATIVE: Utiliser le modèle pré-entraîné")
        print("   Le modèle 'lerobot/smolvla_base' est déjà disponible et fonctionnel!")


def main():
    parser = argparse.ArgumentParser(description="Entraînement SmolVLA")

    parser.add_argument(
        "--dataset",
        type=str,
        default="lerobot/pusht",
        help="Dataset HuggingFace (ex: lerobot/pusht, lerobot/aloha_sim_insertion)"
    )

    parser.add_argument(
        "--output",
        type=str,
        default="outputs/smolvla_trained",
        help="Dossier de sortie"
    )

    parser.add_argument(
        "--steps",
        type=int,
        default=10000,
        help="Nombre de steps d'entraînement"
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=32,
        help="Taille du batch"
    )

    parser.add_argument(
        "--info",
        action="store_true",
        help="Afficher les informations sur SmolVLA"
    )

    args = parser.parse_args()

    if args.info:
        print("""
╔══════════════════════════════════════════════════════════════╗
║              ℹ️  INFORMATIONS SMOLVLA                        ║
╚══════════════════════════════════════════════════════════════╝

🧠 Qu'est-ce que SmolVLA?
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

SmolVLA est un modèle Vision-Language-Action de 450M paramètres qui:
  • 👀 Voit: Traite des images de caméras multiples
  • 💬 Comprend: Interprète des instructions en langage naturel
  • 🤖 Agit: Génère des actions robotiques précises

🎯 Comment ça marche?
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

1. OBSERVATION:
   Caméra → Images 640x480
   Robot → Positions des joints (6 DOF)
   Humain → Instruction ("Saisir le cube rouge")

2. TRAITEMENT:
   VLM (Vision-Language Model) encode tout en features

3. ACTION:
   Expert génère les commandes moteur (6 valeurs pour les joints)

📚 Modèles disponibles:
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

  • lerobot/smolvla_base (pré-entraîné, prêt à l'emploi)
  • Ou entraîne ton propre modèle avec ce script!

🎓 Datasets d'entraînement:
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

  • lerobot/pusht (manipulation 2D)
  • lerobot/aloha_sim_insertion (insertion de pièces)
  • lerobot/metaworld_mt50 (50 tâches Meta-World)

💡 Utilisation:
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

  # Utiliser le modèle pré-entraîné (RECOMMANDÉ):
  python smolvla_robot.py

  # Entraîner sur tes propres données:
  python train_smolvla.py --dataset lerobot/pusht --steps 10000

╚══════════════════════════════════════════════════════════════╝
        """)
        return

    # Créer le dossier de sortie
    Path(args.output).mkdir(parents=True, exist_ok=True)

    # Lancer l'entraînement
    train_smolvla(
        dataset_id=args.dataset,
        output_dir=args.output,
        steps=args.steps,
        batch_size=args.batch_size
    )


if __name__ == "__main__":
    main()
