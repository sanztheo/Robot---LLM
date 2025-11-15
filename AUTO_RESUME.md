# 🔄 Système AUTO-RESUME - Reprise Automatique de l'Entraînement

## ✅ Comment ça marche

Le système détecte **automatiquement** le dernier checkpoint et reprend là où vous vous êtes arrêté !

## 🚀 Utilisation Simple

### 1ère fois (Nouveau modèle)
```bash
python main.py --mode train --episodes 100
```

**Résultat** : Démarre un nouvel entraînement depuis l'épisode 0

### Si vous interrompez (Ctrl+C à l'épisode 48)
```
⚠️ Training interrupted by user (Ctrl+C)
============================================================
💾 Sauvegarde du checkpoint à l'épisode 48...
   ✅ Checkpoint saved: checkpoints/checkpoint_episode_48.pth

📊 Progrès actuel:
   Episodes complétés: 49
   Meilleur taux de succès: 15.20%
   Récompense moyenne (derniers épisodes): -45.3

🔄 Pour reprendre l'entraînement, relancez:
   python main.py --mode train --episodes 100
   (reprendra automatiquement depuis l'épisode 49)
```

### Relancer après interruption
```bash
python main.py --mode train --episodes 100
```

**Résultat** : 
```
🔄 AUTO-RESUME détecté!
   Dernier checkpoint: Episode 48
   Meilleur taux de succès: 15.20%
   Reprend l'entraînement...

📈 Episode 49/148  ← Continue depuis l'épisode 49 !
```

## 🎯 Exemple Complet

### Session 1 : 100 épisodes programmés
```bash
python main.py --mode train --episodes 100
# Vous travaillez, arrive à l'épisode 48
# Ctrl+C pour arrêter
```

### Session 2 : Reprend automatiquement
```bash
python main.py --mode train --episodes 100
# Reprend depuis 48, fait 100 de plus (total: 148)
```

### Session 3 : Continue encore
```bash
python main.py --mode train --episodes 100
# Reprend depuis 148, fait 100 de plus (total: 248)
```

## 📊 Progression Totale

Le système garde trace du total :

```
1ère session : Episodes 0-48     (interrompu)
2ème session : Episodes 49-148   (complet)
3ème session : Episodes 149-248  (complet)
Total : 249 épisodes
```

## 💾 Checkpoints Sauvegardés

Les checkpoints sont automatiquement sauvegardés tous les 25 épisodes :

```
checkpoints/
├── checkpoint_episode_25.pth    (auto)
├── checkpoint_episode_48.pth    (interruption)
├── checkpoint_episode_50.pth    (auto)
├── checkpoint_episode_75.pth    (auto)
├── checkpoint_episode_100.pth   (auto)
└── best_model.pth              (meilleur modèle)
```

## 🎮 Options Avancées

### Reprendre depuis un checkpoint spécifique
```bash
python main.py --mode train --resume checkpoints/checkpoint_episode_50.pth --episodes 100
```

### Voir tous les checkpoints
```bash
python main.py --list-checkpoints
```

Résultat :
```
📁 AVAILABLE CHECKPOINTS
============================================================

1. checkpoint_episode_25.pth
   Path: checkpoints/checkpoint_episode_25.pth
   Size: 2.35 MB
   Modified: 2025-01-15 14:30:22

2. checkpoint_episode_48.pth
   Path: checkpoints/checkpoint_episode_48.pth
   Size: 2.35 MB
   Modified: 2025-01-15 14:45:10

3. best_model.pth
   Path: checkpoints/best_model.pth
   Size: 2.35 MB
   Modified: 2025-01-15 14:50:33
   🏆 BEST MODEL - Success Rate: 85.50%
```

## ⚙️ Configuration

Le système AUTO-RESUME est **activé par défaut**. Pour le désactiver :

```bash
# Forcer un nouveau départ (efface les anciens checkpoints)
rm -rf checkpoints/
python main.py --mode train --episodes 100
```

## 🔧 Personnalisation

Dans `training/trainer.py` :

```python
# Fréquence de sauvegarde (ligne 45)
checkpoint_frequency: int = 25  # Sauvegarde tous les 25 épisodes

# Désactiver AUTO-RESUME (dans main.py)
# Commentez les lignes 58-65 pour toujours démarrer de zéro
```

## 💡 Conseils

### Pour un long entraînement sur plusieurs jours
```bash
# Jour 1 : 100 épisodes
python main.py --mode train --episodes 100

# Jour 2 : 100 de plus (total 200)
python main.py --mode train --episodes 100

# Jour 3 : 200 de plus (total 400)
python main.py --mode train --episodes 200

# Résultat : 400 épisodes au total, modèle expert !
```

### Pour tester rapidement
```bash
# Test 1 : 20 épisodes
python main.py --mode train --episodes 20

# Test 2 : 20 de plus (total 40)
python main.py --mode train --episodes 20
```

## ✅ Avantages

1. **🔄 Automatique** : Pas besoin de spécifier --resume
2. **💾 Sécurisé** : Sauvegarde à chaque interruption
3. **📈 Progressif** : Construisez un modèle expert progressivement
4. **⚡ Flexible** : Entraînez par sessions courtes
5. **🎯 Efficace** : Utilisez votre Mac M4 quand vous voulez

## 🎊 Résultat Final

Après plusieurs sessions :
- **Total épisodes** : Cumulé sur toutes les sessions
- **Meilleur modèle** : Sauvegardé automatiquement
- **Progression** : Visible à chaque session
- **Prêt** : Modèle expert pour `--mode inference`

---

**Entraînez à votre rythme, le système s'occupe du reste !** 🚀
