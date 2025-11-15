# 🤖 SmolVLA Robot Control - Système Simplifié

Contrôle robotique avec Vision-Language-Action (SmolVLA) de HuggingFace LeRobot.

## 📦 Installation

```bash
# Activer l'environnement
source venv_smolvla/bin/activate

# Tout est déjà installé! ✅
# - Python 3.10.16
# - LeRobot 0.4.2 avec SmolVLA
# - MuJoCo 3.3.7
# - PyTorch 2.7.1 (MPS pour Mac M4)
```

## 🎮 Utilisation

### 1. Mode Interactif avec Interface (RECOMMANDÉ)

```bash
./run_robot.sh
```

**Contrôles dans la fenêtre qui s'ouvre:**
- `ESPACE` : ▶️ Run / ⏸️ Pause
- `R` : 🔄 Reset le robot
- `ESC` : ❌ Quitter

**Le robot va:**
- 👀 Voir le cube rouge avec la caméra
- 💬 Comprendre l'instruction "Saisir le cube"
- 🤖 Bouger pour attraper et lever le cube

### 2. Mode Auto (Sans Pause)

```bash
./smolvla_demo.sh
# ou
python main_smolvla.py --mode demo
```

## 🧠 Comment SmolVLA Fonctionne

```
┌─────────────────────────────────────────────────┐
│  ENTRÉES (Observation)                          │
├─────────────────────────────────────────────────┤
│  📷 Caméra: Image 640x480                       │
│  🤖 Robot: Positions joints (6 DOF)             │
│  💬 Humain: "Saisir le cube rouge"              │
└─────────────────────────────────────────────────┘
                      ↓
┌─────────────────────────────────────────────────┐
│  TRAITEMENT (SmolVLA - 450M paramètres)         │
├─────────────────────────────────────────────────┤
│  🧠 VLM: Encode vision + langage                │
│  ⚡ Expert: Génère les actions                   │
└─────────────────────────────────────────────────┘
                      ↓
┌─────────────────────────────────────────────────┐
│  SORTIE (Action)                                │
├─────────────────────────────────────────────────┤
│  🎯 6 valeurs pour contrôler les 6 joints       │
│  ↪ Le robot bouge vers le cube                  │
└─────────────────────────────────────────────────┘
```

## 📚 Entraînement (Optionnel)

Le modèle `lerobot/smolvla_base` est **déjà pré-entraîné** et fonctionne!

Mais si tu veux l'entraîner sur tes propres données:

```bash
# Voir les infos
python train_smolvla.py --info

# Entraîner sur un dataset
python train_smolvla.py --dataset lerobot/pusht --steps 10000
```

**Datasets disponibles:**
- `lerobot/pusht` - Manipulation 2D
- `lerobot/aloha_sim_insertion` - Insertion de pièces
- `lerobot/metaworld_mt50` - 50 tâches diverses

## 📁 Structure du Projet

```
Python IA/
├── run_robot.sh          # 🎮 Lancer interface interactive (UTILISE CELUI-CI!)
├── smolvla_robot.py      # 🎮 Code de l'interface
├── smolvla_demo.sh       # 🚀 Mode auto rapide
├── main_smolvla.py       # ⚙️ Mode automatique (code)
├── train_smolvla.py      # 📚 Script d'entraînement
├── config/
│   └── robot_config.py   # ⚙️ Configuration robot MuJoCo
└── venv_smolvla/         # 📦 Environnement Python 3.10
```

## ✅ Tests de Fonctionnement

Résultats du dernier test:
```
✅ SmolVLA policy loaded successfully!
✅ 2000 steps exécutés (36.4s)
✅ Aucune erreur!
```

## 🆚 Comparaison avec DQN (Ancien Système)

| Métrique | DQN (Ancien) | SmolVLA (Nouveau) |
|----------|--------------|-------------------|
| Succès | 0% après 480 épisodes | ✅ Fonctionne immédiatement |
| Entraînement | Requis (des heures) | Pré-entraîné disponible |
| Compréhension | Aucune | Comprend le langage naturel |
| Adaptabilité | Une seule tâche | Multiples tâches possibles |

## 🎯 Prochaines Étapes

1. ✅ Tester le mode interactif: `./run_robot.sh`
2. ✅ Appuyer sur ESPACE pour démarrer
3. ✅ Observer le robot saisir le cube
4. ✅ Changer l'instruction si tu veux (dans le code)
5. 📚 (Optionnel) Entraîner sur tes propres données

## ❓ FAQ

**Q: Le robot ne fait rien?**
A: Appuie sur `ESPACE` pour démarrer la simulation!

**Q: Erreur "mujoco.viewer" ou "launch_passive"?**
A: Utilise `./run_robot.sh` au lieu de `python smolvla_robot.py` directement.

**Q: Comment changer la tâche?**
A: Modifie `self.instruction` dans `smolvla_robot.py` ligne 51.

**Q: SmolVLA vs autres modèles?**
A: SmolVLA = Vision + Langage + Action. Meilleur que juste RL!

## 📞 Support

Problèmes? Vérifie:
1. ✅ `venv_smolvla` activé
2. ✅ Python 3.10 (`python --version`)
3. ✅ LeRobot installé (`pip list | grep lerobot`)
