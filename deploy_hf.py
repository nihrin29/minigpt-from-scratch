"""
Put Boop online on Hugging Face (run on my laptop after `huggingface-cli login`).

    python deploy_hf.py models <username>     upload the model files to a PRIVATE model repo <username>/boop-models
    python deploy_hf.py space  <username>     upload the code to the Space <username>/boop (it then builds itself)

Only the files the app needs are uploaded. Never uploaded: the database, the secret key, notes/, data/raw/.
"""

import os
import sys

from huggingface_hub import HfApi

ROOT = os.path.dirname(os.path.abspath(__file__))
MODEL_FILES = {  # local file -> path in the model repo
    "out/rag/ckpt.pt": "rag/ckpt.pt",
    "out/embed/ckpt.pt": "embed/ckpt.pt",
    "out/embed/library.pt": "embed/library.pt",
    "data/rag/passages.jsonl": "passages.jsonl",
    "out/general/ckpt.pt": "general/ckpt.pt",
    "out/pets/ckpt.pt": "pets/ckpt.pt",
}
CODE = ["Dockerfile", "requirements.txt", "start.sh", "download_models.py", "model.py", "tokenizer.py", "rag.py",
        "rag_chat.py", "embed.py", "app/**"]
NEVER = ["app/boop.db*", "app/secret.key", "app/static/uploads/**", "**/__pycache__/**"]

SPACE_README = """---
title: Boop
emoji: 🐾
colorFrom: green
colorTo: yellow
sdk: docker
app_port: 7860
pinned: false
---

Boop: a pet-care assistant for Bangladesh, built on MiniGPT, my own GPT trained from scratch.
"""


def main(what, user):
    api = HfApi()
    if what == "models":
        repo = f"{user}/boop-models"
        api.create_repo(repo, repo_type="model", private=True, exist_ok=True)
        for local, remote in MODEL_FILES.items():
            path = os.path.join(ROOT, local)
            if os.path.exists(path):
                print(f"uploading {local} ({os.path.getsize(path) / 1e6:.0f} MB) ...", flush=True)
                api.upload_file(path_or_fileobj=path, path_in_repo=remote, repo_id=repo)
        print("done:", f"https://huggingface.co/{repo}")
    else:
        repo = f"{user}/boop"
        first_time = not api.repo_exists(repo, repo_type="space")
        api.create_repo(repo, repo_type="space", space_sdk="docker", exist_ok=True)
        # settings the app reads on the server (not secret)
        api.add_space_variable(repo, "MODEL_REPO", f"{user}/boop-models")
        api.add_space_variable(repo, "DB_BACKUP_REPO", f"{user}/boop-data")
        if first_time:   # a random key that signs the login cookie (only once, so updates don't log everyone out)
            import secrets
            api.add_space_secret(repo, "SECRET_KEY", secrets.token_hex(32))
        api.upload_file(path_or_fileobj=SPACE_README.encode(), path_in_repo="README.md", repo_id=repo, repo_type="space")
        api.upload_folder(folder_path=ROOT, repo_id=repo, repo_type="space", allow_patterns=CODE, ignore_patterns=NEVER)
        print("done:", f"https://huggingface.co/spaces/{repo}", "->", f"https://{user}-boop.hf.space")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
