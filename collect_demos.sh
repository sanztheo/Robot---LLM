#!/bin/bash
# Script pour collecter des démonstrations en téléopération

cd "$(dirname "$0")"
source venv_smolvla/bin/activate

echo "🎮 Lancement du mode téléopération..."
venv_smolvla/bin/mjpython collect_demos.py
