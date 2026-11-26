"""
Load a saved model and let it write text (inference).

    python sample.py out/shakespeare/ckpt.pt "ROMEO:"
    python sample.py out/tinystories/ckpt.pt "Once upon a time, a little dog"
"""

import sys

import torch

from model import GPTLanguageModel
from tokenizer import Tok

device = "cuda" if torch.cuda.is_available() else "cpu"
ckpt = torch.load(sys.argv[1], map_location=device)
prompt = sys.argv[2] if len(sys.argv) > 2 else ""
# Lets you type a line break as \n, e.g. "Question: Can dogs eat chocolate?\nAnswer:"
prompt = prompt.replace("\\n", "\n")

# Older saved models (the first Shakespeare test) stored just the character list.
tok = Tok(ckpt.get("meta") or {"type": "char", "chars": ckpt["chars"]})

model = GPTLanguageModel(**ckpt["config"]).to(device)
model.load_state_dict(ckpt["model"])
model.eval()

# [Notes 4.11] Generation: prompt -> numbers -> write new tokens -> text
ids = tok.encode(prompt)
if not ids:
    ids = [tok.eot_id if tok.eot_id is not None else 0]
context = torch.tensor([ids], dtype=torch.long, device=device)
temperature = float(sys.argv[3]) if len(sys.argv) > 3 else 0.8   # lower = more careful (0.2 for RAG answers)
out = model.generate(context, max_new_tokens=400, temperature=temperature, stop_id=tok.eot_id)[0].tolist()
print(tok.decode(out))
