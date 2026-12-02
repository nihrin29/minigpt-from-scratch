"""
Runs when the server starts: downloads the model files from my private Hugging Face model repo.

The models are too big for GitHub (376 MB each, GitHub allows 100 MB), so they live on Hugging Face.
MODEL_REPO (e.g. "myname/boop-models") and HF_TOKEN are set as secrets in the Space settings.
"""

import os
import shutil

from huggingface_hub import hf_hub_download

ROOT = os.path.dirname(os.path.abspath(__file__))
FILES = [  # (path in the model repo, where the app expects it, needed?)
    ("rag/ckpt.pt", "out/rag/ckpt.pt", True),               # my GPT that writes the answers (RAG v4)
    ("embed/ckpt.pt", "out/embed/ckpt.pt", True),           # my GPT trained as an embedding model (meaning search)
    ("embed/library.pt", "out/embed/library.pt", True),     # the library sentences as meaning-numbers
    ("passages.jsonl", "data/rag/passages.jsonl", True),    # the library itself (fact sheet, Wikipedia, ...)
    ("general/ckpt.pt", "out/general/ckpt.pt", False),      # base model, only for the Compare page
    ("pets/ckpt.pt", "out/pets/ckpt.pt", False),            # pet fine-tune, only for the Compare page
]

repo, token = os.environ["MODEL_REPO"], os.environ.get("HF_TOKEN")
for remote, local, needed in FILES:
    dest = os.path.join(ROOT, local)
    if os.path.exists(dest):
        continue
    try:
        path = hf_hub_download(repo, remote, token=token)
        os.makedirs(os.path.dirname(dest), exist_ok=True)
        shutil.copy(path, dest)
        print("downloaded", remote)
    except Exception as err:
        if needed:
            raise
        print("skipped (optional)", remote, err)
