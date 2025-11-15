#!/bin/bash
# Script pour lancer la démo avec visualisation 3D

cd "$(dirname "$0")"
source venv/bin/activate
python venv/bin/mjpython main.py --mode demo
