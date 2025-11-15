#!/bin/bash
# Script pour lancer SmolVLA demo

cd "$(dirname "$0")"
source venv_smolvla/bin/activate
python venv_smolvla/bin/mjpython main_smolvla.py --mode demo
