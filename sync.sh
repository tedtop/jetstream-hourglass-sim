#!/bin/bash

# Configuration
REMOTE_USER="exouser"
REMOTE_HOST="149.165.172.204"
REMOTE_DIR="~"

# Parse arguments
MODE="push"
if [[ "$1" == "--pull" || "$1" == "pull" ]]; then
    MODE="pull"
fi

if [[ "$MODE" == "push" ]]; then
    echo "Syncing LOCAL -> REMOTE ($REMOTE_USER@$REMOTE_HOST:$REMOTE_DIR)..."
    
    # Sync setup and simulator directories
    # We exclude output_renders/ from push to avoid overwriting remote results with empty local ones
    # We exclude legacy/ to save bandwidth
    rsync -avz --progress \
        --exclude '.venv' \
        --exclude '__pycache__' \
        --exclude '.git' \
        --exclude '.DS_Store' \
        --exclude '*.pyc' \
        --exclude 'legacy' \
        --exclude 'output*' \
        ./ "$REMOTE_USER@$REMOTE_HOST:$REMOTE_DIR"
        
    echo "Push complete."

elif [[ "$MODE" == "pull" ]]; then
    echo "Syncing REMOTE -> LOCAL..."
    
    # Pull output directory from remote
    # We only care about results coming back
    rsync -avz --progress \
        "$REMOTE_USER@$REMOTE_HOST:$REMOTE_DIR/output/" ./output/
        
    echo "Pull complete. Check ./output/ for results."
fi
