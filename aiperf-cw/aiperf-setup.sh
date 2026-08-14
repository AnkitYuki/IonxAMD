#!/bin/bash

# Path to ephemeral storage
AIPERF-CW_DIR="$HOME/cw-eval/aiperf-cw"
VENV_DIR="$AIPERF-CW_DIR/venv"

# Avoid rebuilding if already done (in case of manual service restarts)
if [ ! -d "$VENV_DIR" ]; then
    # Create the virtual environment
    python3 -m venv $VENV_DIR
    source $VENV_DIR/bin/activate
    pip install aiperf -q

    # Make the venv globally readable/executable by all users
    chmod -R 755 $VENV_DIR   
else
    source $VENV_DIR/bin/activate
fi

