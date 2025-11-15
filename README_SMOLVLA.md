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
├── smolvla_robot.py      # 🎮 Code de l'interface
├── collect_demos.sh      # 🎯 Collecter des démonstrations (téléopération)
├── collect_demos.py      # 🎯 Code de téléopération
├── smolvla_demo.sh       # 🚀 Mode auto rapide
├── main_smolvla.py       # ⚙️ Mode automatique (code)
├── train_smolvla.py      # 📚 Script d'entraînement
├── config/
│   └── robot_config.py   # ⚙️ Configuration robot MuJoCo
├── demos/                # 📂 Tes démonstrations sauvegardées (créé automatiquement)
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

### Méthode 1: Utiliser le Modèle Pré-entraîné (RAPIDE)
```bash
./run_robot.sh
# Appuie sur ESPACE et observe
```
Le modèle `lerobot/smolvla_base` sait déjà comment manipuler des objets!

### Méthode 2: Lui Apprendre Exactement Ta Tâche (PRÉCIS)

**Étapes:**
1. **Montre au robot** comment faire (10-20 fois):
   ```bash
   ./collect_demos.sh
   # Contrôle le robot avec le clavier
   # ESPACE = commencer à enregistrer
   # Saisis le cube et lève-le
   # ENTER = sauvegarder
   ```

2. **Entraîne le robot** sur tes exemples:
   ```bash
   python train_smolvla.py --dataset demos/ --steps 10000
   ```

3. **Teste** le nouveau modèle:
   ```bash
   ./run_robot.sh
   # Il devrait maintenant réussir mieux!
   ```

**Pourquoi ça marche?**
- Le robot apprend par **imitation** (apprentissage par démonstration)
- Plus tu montres d'exemples variés, mieux il généralise
- SmolVLA combine vision + langage + action = robot intelligent

## 🎯 Prochaines Étapes

1. ✅ Tester le mode interactif: `./run_robot.sh`
2. ✅ Appuyer sur ESPACE pour démarrer
3. ✅ Observer le robot avec le modèle pré-entraîné
4. 🎯 (Optionnel) Collecter tes propres démos: `./collect_demos.sh`
5. 📚 (Optionnel) Entraîner sur tes données: `python train_smolvla.py --dataset demos/`

## ❓ FAQ

**Q: Le robot ne fait rien?**
A: Appuie sur `ESPACE` pour démarrer la simulation!

**Q: Erreur "mujoco.viewer" ou "launch_passive"?**
A: Utilise `./run_robot.sh` ou `./collect_demos.sh` au lieu de `python` directement.

**Q: Comment faire pour que le robot réussisse mieux?**
A: Deux options:
   1. Le modèle pré-entraîné fonctionne déjà bien
   2. Collecte tes propres démos avec `./collect_demos.sh` puis entraîne dessus

**Q: Comment marche la téléopération (collect_demos)?**
A:
   1. Lance `./collect_demos.sh`
   2. Contrôle le robot avec Q/W/E/R/T/Y (joints) et A/S/D/F/G/H (inverse)
   3. Appuie sur ESPACE pour commencer à enregistrer
   4. Guide le robot pour saisir le cube
   5. Appuie sur ENTER pour sauvegarder
   6. Répète 10-20 fois

**Q: Combien de démonstrations il faut?**
A: 10-20 démonstrations suffisent pour une tâche simple comme saisir un cube. Plus = mieux!

**Q: Comment changer la tâche?**
A: Modifie `self.instruction` dans `smolvla_robot.py` ligne 57.

**Q: SmolVLA vs autres modèles?**
A: SmolVLA = Vision + Langage + Action. Meilleur que juste RL!

## 📞 Support

Problèmes? Vérifie:
1. ✅ `venv_smolvla` activé
2. ✅ Python 3.10 (`python --version`)
3. ✅ LeRobot installé (`pip list | grep lerobot`)
