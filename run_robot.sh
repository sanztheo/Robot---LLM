#!/bin/bash
# Script pour lancer SmolVLA Robot en mode interactif

cd "$(dirname "$0")"
source venv_smolvla/bin/activate

echo "🚀 Lancement SmolVLA Robot en mode interactif..."
venv_smolvla/bin/mjpython smolvla_robot.py
