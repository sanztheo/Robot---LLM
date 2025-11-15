#!/bin/bash
# Wrapper pour mjpython avec gestion des espaces dans le chemin

SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"
PYTHON_BIN="$SCRIPT_DIR/venv/bin/python3"
MJPYTHON_SCRIPT="$SCRIPT_DIR/venv/bin/mjpython"

# Execute mjpython with the correct interpreter
exec "$PYTHON_BIN" "$MJPYTHON_SCRIPT" "$@"
