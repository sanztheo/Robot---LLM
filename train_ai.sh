#!/bin/bash

# Quick start script for training the AI grasping agent

echo "🤖 Autonomous AI Grasping System - Training Script"
echo "=================================================="
echo

# Activate virtual environment
source venv/bin/activate

# Check arguments
if [ "$1" == "quick" ]; then
    echo "Running quick training (100 episodes)..."
    python main.py --mode train --episodes 100
elif [ "$1" == "full" ]; then
    echo "Running full training (500 episodes)..."
    python main.py --mode train --episodes 500
elif [ "$1" == "visual" ]; then
    echo "Running training with visualization..."
    python main.py --mode train --episodes 100 --visualize
elif [ "$1" == "run" ]; then
    echo "Running inference with trained model..."
    python main.py --mode inference
elif [ "$1" == "demo" ]; then
    echo "Running demo mode..."
    python main.py --mode demo
elif [ "$1" == "list" ]; then
    echo "Listing available checkpoints..."
    python main.py --list-checkpoints
else
    echo "Usage: ./train_ai.sh [quick|full|visual|run|demo|list]"
    echo
    echo "  quick  - Train for 100 episodes (fast)"
    echo "  full   - Train for 500 episodes (better results)"
    echo "  visual - Train with visualization (slower but fun to watch)"
    echo "  run    - Run the trained AI model"
    echo "  demo   - Run the original programmatic controller"
    echo "  list   - List all saved models"
    echo
    echo "Example: ./train_ai.sh quick"
fi