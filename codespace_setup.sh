#!/bin/bash
# Runs once when the codespace is created: install the libraries and download my models.
# HF_TOKEN comes from my GitHub Codespaces secret (needed because the model repo on Hugging Face is private).
set -e
pip install --no-cache-dir torch==2.6.0 --index-url https://download.pytorch.org/whl/cpu
pip install --no-cache-dir -r requirements.txt
MODEL_REPO=nihirin29/boop-models python download_models.py
echo "Setup done."
