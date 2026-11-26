"""
Fine-tuning data that teaches the model to READ a passage and answer from it (for RAG).

    python make_rag_data.py data/raw/rag_train.txt --meta out/general/ckpt.pt --src_dir data/raw/pets

Each "reading" example looks exactly like what rag_chat.py will give the model:

    Context: Lilies are extremely dangerous to cats ...
    Question: Are lilies safe for cats?
    Answer: No. Lilies are extremely dangerous to cats ...
    <|endoftext|>

Sources:
  - SQuAD v1.1  (Wikipedia paragraphs + questions, answers copied from the paragraph; CC BY-SA 4.0)
  - Dolly-15k "closed_qa" and "information_extraction" (human-written answers from a given text; CC BY-SA 3.0)
  - the pet Q&A from make_pets_data.py WITHOUT context, so the model keeps its pet-care style
"""

import argparse
import json
import os
import random
import urllib.request

import torch

from tokenizer import EOT, Tok

SQUAD_URL = "https://rajpurkar.github.io/SQuAD-explorer/dataset/train-v1.1.json"


def fits(tok, text, max_tokens):
    return len(tok.encode(text)) + 1 <= max_tokens


def main():
    p = argparse.ArgumentParser()
    p.add_argument("out")
    p.add_argument("--meta", required=True)
    p.add_argument("--src_dir", default="data/raw/pets")
    p.add_argument("--pets_file", default="data/raw/pets/pets_combined.txt")
    p.add_argument("--max_tokens", type=int, default=250)
    p.add_argument("--n_squad", type=int, default=4000)
    p.add_argument("--n_pets", type=int, default=6000)
    args = p.parse_args()

    meta = (torch.load(args.meta, map_location="cpu")["meta"] if args.meta.endswith(".pt")
            else json.load(open(args.meta, encoding="utf-8")))
    tok = Tok(meta)
    random.seed(1337)
    examples, counts = [], {}

    # 1. SQuAD: short Wikipedia paragraphs, the answer is copied from the paragraph.
    squad_path = os.path.join(args.src_dir, "squad_train.json")
    if not os.path.exists(squad_path):
        print("downloading SQuAD ...")
        urllib.request.urlretrieve(SQUAD_URL, squad_path)
    pairs = []
    for article in json.load(open(squad_path, encoding="utf-8"))["data"]:
        for para in article["paragraphs"]:
            ctx = " ".join(para["context"].split())
            if len(ctx.split()) > 130:
                continue
            for qa in para["qas"][:1]:                      # one question per paragraph, for variety
                ans = qa["answers"][0]["text"].strip()
                # turn a short span like "1858" into a full sentence-style answer: "1858."
                pairs.append((ctx, " ".join(qa["question"].split()), ans.rstrip(".") + "."))
    random.shuffle(pairs)
    kept = 0
    for ctx, q, a in pairs:
        ex = f"Context: {ctx}\nQuestion: {q}\nAnswer: {a}"
        if fits(tok, ex, args.max_tokens):
            examples.append(ex)
            kept += 1
        if kept >= args.n_squad:
            break
    counts["squad"] = kept

    # 2. Dolly: human-written answers that use a given text.
    kept = 0
    for line in open(os.path.join(args.src_dir, "dolly.jsonl"), encoding="utf-8"):
        r = json.loads(line)
        if r["category"] not in ("closed_qa", "information_extraction"):
            continue
        ctx, q, a = (" ".join(r[k].split()) for k in ("context", "instruction", "response"))
        if not ctx or len(ctx.split()) > 130 or len(a.split()) > 60:
            continue
        ex = f"Context: {ctx}\nQuestion: {q}\nAnswer: {a}"
        if fits(tok, ex, args.max_tokens):
            examples.append(ex)
            kept += 1
    counts["dolly_context"] = kept

    # 3. Pet Q&A without context (keeps the friendly pet-care answering style).
    pets = [e.strip() for e in open(args.pets_file, encoding="utf-8").read().split(EOT) if e.strip()]
    random.shuffle(pets)
    examples += pets[: args.n_pets]
    counts["pets"] = min(args.n_pets, len(pets))

    random.shuffle(examples)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        for ex in examples:
            f.write(ex + "\n" + EOT + "\n")
    print(f"kept: {counts} | total {len(examples):,} examples")


if __name__ == "__main__":
    main()
