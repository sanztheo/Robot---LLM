# 🚀 Optimisations pour MacBook M4

## ✅ Optimisations Appliquées

### 1. Configuration Entraînement Rapide
- **max_steps_per_episode**: 500 → 200 (60% plus rapide)
- **batch_size**: 32 → 64 (utilise mieux le GPU M4)
- **learning_rate**: 1e-4 → 3e-4 (apprentissage plus rapide)
- **epsilon_decay**: 0.995 → 0.99 (exploration plus rapide)
- **memory_size**: 10000 → 5000 (moins de RAM)
- **update_frequency**: 4 → 2 (apprentissage plus fréquent)

### 2. Évaluation Optimisée
- **evaluation_frequency**: 10 → 25 (évalue moins souvent)
- **num_eval_episodes**: 10 → 5 (évalue sur moins d'épisodes)
- **Évaluation après épisode 50** (pas avant pour gagner du temps)

### 3. Utilisation Maximale M4
- **CPU**: 8 threads PyTorch (sur 10 cœurs disponibles)
- **GPU**: 80% de la mémoire GPU utilisée
- **Checkpoints**: Tous les 25 épisodes (au lieu de 50)

## 🏃 Mode Entraînement Rapide

```bash
# Entraînement rapide (50 épisodes, ~5-7 minutes)
python main.py --mode train --episodes 50

# Entraînement standard (100 épisodes, ~12-15 minutes)
python main.py --mode train --episodes 100

# Entraînement complet (500 épisodes, ~60-90 minutes)
python main.py --mode train --episodes 500
```

## 📊 Vitesse Attendue

Avec M4:
- **Avant optimisation**: ~2-3 min/10 épisodes
- **Après optimisation**: ~1-1.5 min/10 épisodes
- **Gain**: ~40-50% plus rapide

### Par Épisode
- 1 épisode = ~5-8 secondes
- 50 épisodes = ~5-7 minutes
- 100 épisodes = ~10-15 minutes

## 🎯 Progression Attendue

Avec les nouveaux paramètres optimisés:

```
Episodes 1-10:   Random exploration     Reward: -100 à -50
Episodes 10-25:  Start learning         Reward: -50 à 0
Episodes 25-40:  Improving              Reward: 0 à 40
Episodes 40-60:  Getting good           Reward: 40 à 70
Episodes 60-100: Mastery                Reward: 70 à 90+
```

## 💡 Conseils pour Aller Plus Vite

### 1. Entraînement Sans Visualisation (Recommandé)
```bash
python main.py --mode train --episodes 100
# Plus rapide que --visualize
```

### 2. Utiliser Moins d'Épisodes pour Tester
```bash
# Test rapide (2-3 minutes)
python main.py --mode train --episodes 30
```

### 3. Reprendre un Entraînement
```bash
# Continue depuis le dernier checkpoint
python main.py --mode train --resume checkpoints/checkpoint_episode_50.pth --episodes 50
```

## 🔧 Ajustements Supplémentaires

Si vous voulez aller ENCORE plus vite:

### Dans `training/trainer.py`, ligne 31:
```python
max_steps_per_episode: int = 150  # Au lieu de 200
```

### Dans `training/trainer.py`, ligne 46:
```python
evaluation_frequency: int = 50  # Au lieu de 25 (évalue encore moins souvent)
```

## ⚡ Mode Ultra-Rapide

Pour un test très rapide (~3 minutes):

```python
# training/trainer.py
max_steps_per_episode: int = 100
batch_size: int = 128
learning_rate: float = 5e-4
evaluation_frequency: int = 100  # Désactive presque complètement
```

Puis:
```bash
python main.py --mode train --episodes 50
```

## 🎮 Surveiller l'Utilisation M4

```bash
# Dans un autre terminal
sudo powermetrics --samplers cpu_power,gpu_power -i 1000
```

Vous devriez voir:
- **CPU**: 40-60% d'utilisation totale
- **GPU**: 60-80% d'utilisation
- **Mémoire**: 2-4 GB RAM utilisée

## ✅ Résultats Attendus

Avec 100 épisodes optimisés sur M4:
- Temps total: ~12-15 minutes
- Taux de succès final: 80-95%
- Checkpoints sauvegardés: ~4 fichiers
- Meilleur modèle: `checkpoints/best_model.pth`

---

**Profitez de la puissance du M4 !** 🚀
