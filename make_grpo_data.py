"""
Make the questions for GRPO (reinforcement learning) from the RAG training data.

    python make_grpo_data.py data/raw/rag_train.txt data/rag/grpo_prompts.jsonl

Each RAG example looks like:
    Context: [1] ... [2] ... [3] ...
    Question: ...
    Answer: <the correct sentence, or "I couldn't find this ...">

For GRPO we split it into
    prompt = everything up to "Answer:"   (what the model sees)
    gold   = the correct answer           (used only to GRADE the model's own answers)
The model never sees the gold answer during GRPO. It must find it itself, and gets a reward when it does.
"""

import json
import random
import sys

from rag import on_topic
from tokenizer import Tok

EOT = "<|endoftext|>"
MAX_PROMPT_TOKENS = 190      # leaves room for a ~60-token answer inside the 256-token window


def main(src, out, n_pet=5000, n_other=1000, n_eval=300):
    import torch
    tok = Tok(torch.load("out/rag/ckpt.pt", map_location="cpu")["meta"])
    pet, other = [], []
    for ex in open(src, encoding="utf-8").read().split(EOT):
        ex = ex.strip()
        if "\nAnswer: " not in ex or not ex.startswith("Context:"):
            continue
        prompt, gold = ex.rsplit("\nAnswer: ", 1)
        prompt += "\nAnswer:"
        if len(tok.encode(prompt)) > MAX_PROMPT_TOKENS:
            continue
        question = prompt.split("\nQuestion: ")[-1]
        (pet if on_topic(question) else other).append({"prompt": prompt, "gold": gold.strip()})

    rng = random.Random(1337)
    rng.shuffle(pet)
    rng.shuffle(other)
    rows = pet[:n_pet] + other[:n_other]          # mostly pet questions, plus some general reading (SQuAD)
    rng.shuffle(rows)
    with open(out, "w", encoding="utf-8") as f:
        for i, r in enumerate(rows):
            r["split"] = "eval" if i < n_eval else "train"   # held-out questions to measure progress
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    nf = sum(r["gold"].startswith("I couldn't find") for r in rows)
    print(f"{len(rows)} prompts ({len(pet[:n_pet])} pet, {len(other[:n_other])} other, {nf} 'not found'), {n_eval} kept for eval")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
