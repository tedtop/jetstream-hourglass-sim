#!/bin/bash
set -e

echo "Updating system..."
sudo apt update
sudo apt install -y python3-pip python3-venv ffmpeg

echo "Creating virtual environment..."
python3 -m venv venv
source venv/bin/activate

echo "Installing Python dependencies..."
# Install JAX with CUDA 12 support
pip install --upgrade "jax[cuda12]" -f https://storage.googleapis.com/jax-releases/jax_cuda_releases.html

# Install other requirements
pip install -r requirements.txt

echo "Environment setup complete!"
echo "IMPORTANT: Run this command to activate the environment:"
echo "  source venv/bin/activate"
