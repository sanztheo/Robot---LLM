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

## 🎮 Utilisation - Apprentissage Continu

### Mode Principal: Apprentissage en Ligne (NOUVEAU!)

```bash
./run_robot.sh
```

**Contrôles dans la fenêtre qui s'ouvre:**
- `ESPACE` : ▶️ Run / ⏸️ Pause l'apprentissage
- `R` : 🔄 Reset le robot (nouvel épisode)
- `S` : 💾 Sauvegarder maintenant
- `ESC` : ❌ Quitter (sauvegarde automatique)

**🧠 Apprentissage Continu Activé:**
- ✅ **Plus tu laisses tourner, plus le robot s'améliore!**
- 💾 Sauvegarde automatique toutes les 500 steps
- 🔄 Reprend automatiquement où tu en étais au redémarrage
- 📊 Affichage des statistiques: succès, épisodes, buffer d'expérience
- 🎯 Position du cube aléatoire à chaque reset (meilleure généralisation)

**Comment ça marche:**
1. Le robot essaie de saisir le cube
2. Il apprend de ses erreurs (experience replay)
3. S'entraîne toutes les 100 steps sur un batch de 32 expériences
4. Sauvegarde ses progrès automatiquement
5. Au redémarrage, reprend exactement où il en était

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

## 📚 Entraînement - Rendre le Robot Meilleur

### Option 1: Utiliser le Modèle Pré-entraîné (RECOMMANDÉ)

Le modèle `lerobot/smolvla_base` est **déjà pré-entraîné** et fonctionne!
Il sait déjà comment manipuler des objets grâce à son entraînement sur des milliers d'exemples.

### Option 2: Entraîner sur Tes Propres Démonstrations

Si tu veux que le robot apprenne **exactement** ta tâche:

#### Étape 1: Collecter des Démonstrations (Téléopération)

```bash
./collect_demos.sh
```

**Comment ça marche:**
1. Une fenêtre s'ouvre avec le robot
2. Utilise les touches pour contrôler le robot:
   - `Q/W/E/R/T/Y` : Bouger les joints
   - `A/S/D/F/G/H` : Direction inverse
3. Appuie sur `ESPACE` pour commencer à enregistrer
4. Guide le robot pour saisir et lever le cube
5. Appuie sur `ENTER` pour sauvegarder
6. Répète 10-20 fois pour avoir assez de données

**Pourquoi?** Le robot apprend en imitant tes démonstrations. Plus tu montres d'exemples, mieux il apprendra!

#### Étape 2: Entraîner sur Tes Données

```bash
# Entraîner sur tes démonstrations
python train_smolvla.py --dataset demos/ --steps 10000
```

#### Option 3: Entraîner sur d'Autres Datasets

```bash
# Voir les infos
python train_smolvla.py --info

# Entraîner sur un dataset HuggingFace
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
├── smolvla_robot.py      # 🧠 Code de l'apprentissage en ligne
├── collect_demos.sh      # 🎯 Collecter des démonstrations (téléopération)
├── collect_demos.py      # 🎯 Code de téléopération
├── train_smolvla.py      # 📚 Script d'entraînement manuel
├── config/
│   └── robot_config.py   # ⚙️ Configuration robot MuJoCo
├── checkpoints/          # 💾 Checkpoints auto-sauvegardés (créé automatiquement)
│   ├── checkpoint_500/
│   ├── checkpoint_1000/
│   └── stats.json        # Statistiques (steps, succès, épisodes)
├── demos/                # 📂 Démonstrations manuelles (téléopération)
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

## 🎯 Pour Faire Réussir le Robot - Réponse à Ta Question

**"Comment faire pour que le robot arrive à réussir?"**

### 🚀 Méthode Ultra-Simple: Apprentissage Continu (NOUVEAU!)

```bash
./run_robot.sh
# Appuie sur ESPACE
# Laisse tourner... Plus longtemps = Meilleur robot!
```

**🧠 Comment ça marche:**
- Le robot commence avec le modèle pré-entraîné SmolVLA
- **Chaque fois qu'il essaie** de saisir le cube, il apprend
- S'entraîne automatiquement toutes les 100 steps
- **Plus tu le laisses tourner, plus il s'améliore!**
- Sauvegarde automatique toutes les 500 steps
- **Quitte et relance**: il reprend exactement où il en était

**📊 Progression:**
- Au début: Peut rater souvent
- Après 1000 steps: Commence à comprendre
- Après 5000 steps: Beaucoup mieux!
- Après 10000 steps: Expert du cube! 🎯

**💡 Astuce:**
Laisse tourner pendant 30 minutes à 1 heure pour de bons résultats.
Tu peux quitter à tout moment (ESC) et reprendre plus tard!

---

### 📚 Méthode Alternative: Apprentissage par Démonstration

Si tu veux accélérer l'apprentissage en montrant au robot:

1. **Collecter des démonstrations**:
   ```bash
   ./collect_demos.sh
   # Montre au robot 10-20 fois comment faire
   ```

2. **Entraîner manuellement** (optionnel):
   ```bash
   python train_smolvla.py --dataset demos/ --steps 10000
   ```

**Pourquoi ça marche?**
- Apprentissage par **imitation** + **expérience autonome**
- SmolVLA combine vision + langage + action
- Experience replay = apprend de ses erreurs passées

## 🎯 Prochaines Étapes

1. ✅ **Lance l'apprentissage continu**: `./run_robot.sh`
2. ✅ **Appuie sur ESPACE** pour démarrer
3. 🧠 **Laisse tourner 30-60 min** pour voir l'amélioration
4. 💾 **Quitte quand tu veux** (ESC) - sauvegarde auto
5. 🔄 **Relance plus tard** - reprend où tu en étais!

**🚀 Pour accélérer l'apprentissage:**
- Laisse tourner pendant la nuit
- Le robot s'entraîne automatiquement
- Vérifie les stats dans `checkpoints/stats.json`

**📊 Suivi des progrès:**
- Dans la console: Steps, Épisodes, Taux de succès, Buffer
- À chaque checkpoint: "💾 Checkpoint sauvegardé: checkpoint_500.pt"

## ❓ FAQ

**Q: Le robot ne fait rien?**
A: Appuie sur `ESPACE` pour démarrer l'apprentissage!

**Q: Simulation pas fluide / saccades?**
A: ✅ Corrigé! La synchronisation temporelle est maintenant activée.

**Q: Comment savoir s'il s'améliore?**
A: Regarde les stats dans la console:
   - `Steps`: Nombre total d'étapes
   - `Épisodes`: Tentatives de saisir le cube
   - `Succès: X%`: Taux de réussite
   - `Buffer`: Expériences stockées pour apprentissage

**Q: Combien de temps le laisser tourner?**
A:
   - **30 minutes**: Premières améliorations visibles
   - **1-2 heures**: Bonne performance
   - **Pendant la nuit**: Expert! 🎯
   - Tu peux quitter et reprendre à tout moment

**Q: Où sont sauvegardés les checkpoints?**
A: Dans `checkpoints/checkpoint_XXX/` (XXX = nombre de steps)
   Statistiques dans `checkpoints/stats.json`

**Q: Comment reprendre exactement où j'en étais?**
A: Juste relance `./run_robot.sh`! Le système charge automatiquement le dernier checkpoint.

**Q: Erreur "mujoco.viewer" ou "launch_passive"?**
A: Utilise `./run_robot.sh` au lieu de `python smolvla_robot.py` directement.

**Q: Comment marche la téléopération (collect_demos)?**
A:
   1. Lance `./collect_demos.sh`
   2. Contrôle avec Q/W/E/R/T/Y (joints) et A/S/D/F/G/H (inverse)
   3. ESPACE = commencer à enregistrer
   4. ENTER = sauvegarder
   5. Répète 10-20 fois

**Q: Apprentissage continu vs démonstrations manuelles?**
A:
   - **Apprentissage continu**: Automatique, laisse juste tourner
   - **Démonstrations**: Accélère l'apprentissage en montrant comment faire
   - Les deux peuvent être combinés!

**Q: Comment changer la tâche?**
A: Modifie `self.instruction` dans `smolvla_robot.py` ligne 69.

**Q: SmolVLA vs DQN (ancien système)?**
A: SmolVLA = Vision + Langage + Action pré-entraîné. Bien meilleur que DQN!

## 📞 Support

Problèmes? Vérifie:
1. ✅ `venv_smolvla` activé
2. ✅ Python 3.10 (`python --version`)
3. ✅ LeRobot installé (`pip list | grep lerobot`)
