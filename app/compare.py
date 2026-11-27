"""
Compare (Developer page): the same question to the earlier versions of my model,
to show why each training stage mattered:
  base      - pretrained only (out/general/ckpt.pt): continues text, never learned Q&A
  pets      - pet fine-tune (out/pets/ckpt.pt): learned the Q&A format, but makes up facts
  rag       - Boop (out/rag/ckpt.pt): reads the sources first (answered by assistant.py)

Each model file is ~400 MB and the laptop GPU has 2 GB, so a model is LOADED, asked, and UNLOADED
again before the next one. Nothing is saved: every click asks the models live.
"""

import os
import time

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS = {
    "base": {"title": "Base model", "sub": "Pretrained only", "path": os.path.join(ROOT, "out", "general", "ckpt.pt")},
    "pets": {"title": "Pet fine-tune", "sub": "Learned Q&A", "path": os.path.join(ROOT, "out", "pets", "ckpt.pt")},
    "rag": {"title": "Boop (RAG)", "sub": "Reads sources first", "path": os.path.join(ROOT, "out", "rag", "ckpt.pt")},
}


def ask(name, question):
    from model import GPTLanguageModel
    from tokenizer import Tok

    info = MODELS.get(name)
    if info is None or not os.path.exists(info["path"]):
        return {"answer": None, "note": "Model file not found on this laptop: " + (info["path"] if info else name)}
    start = time.time()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    ckpt = torch.load(info["path"], map_location=device)
    tok = Tok(ckpt["meta"])
    model = GPTLanguageModel(**ckpt["config"]).to(device).eval()
    model.load_state_dict(ckpt["model"])
    try:
        # The same "Question: ... Answer:" format the pet fine-tune was trained on (no sources)
        prompt = f"Question: {question}\nAnswer:"
        ids = torch.tensor([tok.encode(prompt)], dtype=torch.long, device=device)
        with torch.no_grad():
            out = model.generate(ids, max_new_tokens=60, temperature=0, stop_id=tok.eot_id)[0].tolist()
        answer = tok.decode(out[ids.shape[1]:]).replace("<|endoftext|>", "").strip()
        answer = answer.split("\nQuestion:")[0].split("\n\n")[0].strip() or "(no answer)"
        return {"answer": answer, "note": f"{info['title']}, greedy decoding", "seconds": round(time.time() - start, 2)}
    finally:
        del model, ckpt                                  # unload, so the next model fits in memory
        if device == "cuda":
            torch.cuda.empty_cache()
