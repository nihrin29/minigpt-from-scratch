#!/bin/bash
# How the server starts Boop:
#   1. download the model files from Hugging Face (only the first time after a restart)
#   2. start the web server: gunicorn (a proper production server instead of Flask's test server),
#      1 worker so the models are in memory only once, 8 threads so several people can browse at the same time
set -e
python download_models.py
exec gunicorn --chdir app server:app --bind 0.0.0.0:7860 --workers 1 --threads 8 --timeout 300
