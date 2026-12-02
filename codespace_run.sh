#!/bin/bash
# Runs every time the codespace starts: start Boop in the background and make its link public.
# The codespace's disk is kept while it sleeps, so the SQLite database (accounts, chats) stays.
cd "$(dirname "$0")"
pkill -f "gunicorn" 2>/dev/null
BOOP_PRELOAD=1 nohup gunicorn --chdir app server:app --bind 0.0.0.0:5000 --workers 1 --threads 8 --timeout 300 \
  > boop.log 2>&1 &
# make port 5000 public, so anyone with the link can open Boop (without a GitHub login)
gh codespace ports visibility 5000:public -c "$CODESPACE_NAME" 2>/dev/null || echo "Set port 5000 to Public in the Ports tab."
echo "Boop is starting (models load in ~1 minute). Log: boop.log"
