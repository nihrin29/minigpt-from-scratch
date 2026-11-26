"""
Build the fine-tuning text for MiniGPT from 3 human-written / open Q&A sources:

  1. Big Red Bark Chat  - 12,385 real dog/pet owner questions with answers from Cornell's dog-health
                          assistant (MIT licence)
                          https://huggingface.co/datasets/Sr523/big-red-bark-chat-evaluation
  2. Pets Stack Exchange - ~6,000 real questions with the best-voted human answer, many about cats
                          (Stack Exchange content, CC BY-SA)
                          https://huggingface.co/datasets/flax-sentence-embeddings/stackexchange_titlebody_best_voted_answer_jsonl
  3. Dolly-15k (a slice) - general human-written Q&A, so the model keeps general question-answering
                          skills (CC BY-SA 3.0)
                          https://huggingface.co/datasets/databricks/databricks-dolly-15k

    python make_pets_data.py data/raw/pets/pets_combined.txt --meta out/general/ckpt.pt --src_dir data/raw/pets

Each example becomes:

    Question: Can dogs eat chocolate?
    Answer: No. Chocolate contains theobromine, which is poisonous to dogs...
    <|endoftext|>

Cleaning:
- remove Markdown formatting (**bold**, ## headings) and links
- keep answers short (about 120 words max) by cutting at the end of a sentence,
  because small models learn short answers better and loop less
- make sure the whole example fits in the model's 256-token window
- drop duplicate questions and answers that end up too short
"""

import argparse
import gzip
import json
import os
import random
import re
import urllib.request

import torch

from tokenizer import EOT, Tok

SOURCES = {
    "brbc": ("brbc_dataset.json",
             "https://huggingface.co/datasets/Sr523/big-red-bark-chat-evaluation/resolve/main/brbc_dataset.json"),
    "pets_se": ("pets_se.jsonl.gz",
                "https://huggingface.co/datasets/flax-sentence-embeddings/stackexchange_titlebody_best_voted_answer_jsonl/resolve/main/pets.stackexchange.com.jsonl.gz"),
    "dolly": ("dolly.jsonl",
              "https://huggingface.co/datasets/databricks/databricks-dolly-15k/resolve/main/databricks-dolly-15k.jsonl"),
}


def clean(text):
    """Remove formatting so the model doesn't learn stray symbols."""
    text = (text or "").replace("\r", "")
    text = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", text)   # [text](link) -> text
    text = re.sub(r"https?://\S+", "", text)                # bare links
    text = re.sub(r"\*\*(.+?)\*\*", r"\1", text)            # **bold** -> bold
    text = re.sub(r"(?m)^#{1,6}\s*", "", text)               # ## Heading -> Heading
    text = re.sub(r"(?m)^\s*[\*•]\s+", "- ", text)           # * item -> - item
    text = text.replace("*", "")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{2,}", "\n", text)                    # no empty lines inside an answer
    return text.strip()


def first_words(text, max_words):
    """Keep whole sentences from the start while staying under max_words."""
    sentences = re.split(r"(?<=[.!?])\s+", text)
    kept = []
    for s in sentences:
        if len(" ".join(kept + [s]).split()) > max_words:
            break
        kept.append(s)
    return " ".join(kept)


def shorten(answer, question, tok, max_tokens, max_words):
    """Shorten the answer at a sentence boundary so the whole example fits."""
    answer = first_words(answer, max_words)
    while answer and len(tok.encode(f"Question: {question}\nAnswer: {answer}")) + 1 > max_tokens:
        sentences = re.split(r"(?<=[.!?])\s+", answer)
        answer = " ".join(sentences[:-1])
    return answer


def load(src_dir, name):
    fname, url = SOURCES[name]
    path = os.path.join(src_dir, fname)
    if not os.path.exists(path):
        print(f"downloading {fname} ...")
        urllib.request.urlretrieve(url, path)
    if name == "brbc":
        return [(r.get("question", ""), r.get("response", "")) for r in json.load(open(path, encoding="utf-8"))]
    if name == "pets_se":
        return [(r[0], r[1]) for r in (json.loads(line) for line in gzip.open(path, "rt", encoding="utf-8"))]
    rows = [json.loads(line) for line in open(path, encoding="utf-8")]
    return [(r["instruction"], r["response"]) for r in rows if r["category"] in ("open_qa", "general_qa")]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("out")
    p.add_argument("--meta", required=True, help="the base model's meta.json, or a .pt file containing 'meta'")
    p.add_argument("--src_dir", default="data/raw/pets")
    p.add_argument("--max_tokens", type=int, default=250)
    p.add_argument("--max_answer_words", type=int, default=120)
    p.add_argument("--max_question_words", type=int, default=60)
    p.add_argument("--min_answer_chars", type=int, default=80)
    p.add_argument("--dolly_count", type=int, default=3000)
    args = p.parse_args()

    meta = (torch.load(args.meta, map_location="cpu")["meta"] if args.meta.endswith(".pt")
            else json.load(open(args.meta, encoding="utf-8")))
    tok = Tok(meta)
    random.seed(1337)

    examples, seen, counts = [], set(), {}
    for name in ["brbc", "pets_se", "dolly"]:
        pairs = load(args.src_dir, name)
        if name == "dolly":
            random.shuffle(pairs)
        kept = 0
        for q, a in pairs:
            if name == "dolly" and kept >= args.dolly_count:
                break
            q = " ".join(clean(q).split())
            q = first_words(q, args.max_question_words) or " ".join(q.split()[:args.max_question_words])
            a = clean(a)
            if not q or not a:
                continue
            key = q.lower()[:120]
            if key in seen:                       # skip duplicate questions
                continue
            q = q[0].upper() + q[1:]
            short = shorten(a, q, tok, args.max_tokens, args.max_answer_words)
            if len(short) < args.min_answer_chars:
                continue
            seen.add(key)
            examples.append(f"Question: {q}\nAnswer: {short}")
            kept += 1
        counts[name] = kept

    random.shuffle(examples)                      # mix the sources together
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as out:
        for ex in examples:
            out.write(ex + "\n" + EOT + "\n")

    lengths = sorted(len(tok.encode(ex)) + 1 for ex in examples)
    print(f"kept: {counts} | total {len(examples):,} examples")
    print(f"tokens per example: median {lengths[len(lengths) // 2]}, max {lengths[-1]} | total ~{sum(lengths):,} tokens")


if __name__ == "__main__":
    main()
