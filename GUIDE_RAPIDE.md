# 🤖 Guide Rapide - Robot IA qui Apprend à Saisir

## ✅ Installation Terminée !

Tout est installé et prêt. Vous avez :
- MuJoCo 3.3.7 (simulation physique)
- SmolVLM-256M (IA vision, 500MB)
- PyTorch + DQN (apprentissage par renforcement)

## 🚀 Comment Lancer

### 1. Entraîner l'IA (elle apprend à saisir le cube)

```bash
source venv/bin/activate
python main.py --mode train --episodes 100
```

L'IA va apprendre par essais-erreurs pendant 100 épisodes (~10-15 min).
Les progrès sont sauvegardés automatiquement tous les 10 épisodes.

### 2. Voir l'IA Entraînée en Action

```bash
python main.py --mode inference
```

L'IA charge le meilleur modèle et contrôle le robot automatiquement !

### 3. Mode Démo (sans IA, juste programmé)

```bash
python main.py --mode demo
```

## 📊 Voir les Checkpoints

```bash
python main.py --list-checkpoints
```

Affiche tous les modèles sauvegardés avec leurs statistiques.

## 🎮 Pendant la Simulation

- **Souris** : Tourner la caméra, zoomer
- **Espace** : Pause/Lecture
- **Ctrl+R** : Reset
- **Fermer** : Quitter

## 🧠 Comment ça Marche

1. **Vision** : Le robot "voit" avec une caméra RGB
2. **Décision** : Un réseau de neurones choisit les mouvements
3. **Action** : Les joints bougent pour saisir le cube
4. **Apprentissage** : Récompenses (+) ou pénalités (-) selon le résultat
5. **Amélioration** : Le réseau s'améliore à chaque épisode

## 📈 Progression de l'Entraînement

```
Episode 1   → Reward: -45  | Succès: 0%   (aucune idée)
Episode 25  → Reward: 5    | Succès: 20%  (commence à comprendre)
Episode 50  → Reward: 35   | Succès: 60%  (de mieux en mieux)
Episode 100 → Reward: 85   | Succès: 90%  (expert!)
```

## 🎯 Exemples d'Utilisation

**Entraînement rapide (50 épisodes)**
```bash
python main.py --mode train --episodes 50
```

**Entraînement long avec visualisation**
```bash
python main.py --mode train --episodes 500 --visualize
```

**Reprendre un entraînement**
```bash
python main.py --mode train --resume checkpoints/checkpoint_episode_100.pth --episodes 200
```

**Tester un checkpoint spécifique**
```bash
python main.py --mode inference --checkpoint checkpoints/best_model.pth
```

## 💾 Où sont les Sauvegardes ?

Les modèles entraînés sont dans `checkpoints/`:
- `best_model.pth` : Le meilleur modèle
- `checkpoint_episode_X.pth` : Modèles à différents stades

## ⚙️ Paramètres de l'IA

Les paramètres se trouvent dans `training/trainer.py`:

```python
episodes = 1000              # Nombre d'épisodes
learning_rate = 1e-4         # Vitesse d'apprentissage
epsilon_decay = 0.995        # Exploration vs Exploitation
batch_size = 32              # Taille des batches
```

## 🐛 Problèmes Courants

**Le robot ne bouge pas** : 
```bash
# Vérifiez qu'un modèle est chargé
python main.py --list-checkpoints
```

**L'entraînement est lent** :
```bash
# Sans visualisation c'est plus rapide
python main.py --mode train --episodes 100
```

**Pas assez d'espace disque** :
- SmolVLM-256M : 500MB (déjà téléchargé)
- Checkpoints : ~50MB chacun
- Supprimer les vieux: `rm checkpoints/checkpoint_episode_*.pth`

## 🎓 Prochain Niveau

Une fois que l'IA maîtrise bien :
- Ajoutez plusieurs cubes de couleurs différentes
- Changez la position du cube aléatoirement
- Ajoutez des obstacles
- Augmentez la complexité du robot

## 📞 Structure des Fichiers

```
Python IA/
├── main.py                    # Lancer ici
├── config/robot_config.py     # Paramètres du robot
├── models/vla_model.py        # IA vision
├── controllers/               # Contrôle du robot
├── training/                  # Entraînement RL
├── utils/                     # Outils
└── checkpoints/              # Modèles sauvegardés
```

---

**Bon apprentissage !** 🤖✨

Pour plus de détails : voir `README.md`
