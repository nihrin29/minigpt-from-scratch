"""
My GPT as an EMBEDDING model: it turns a sentence into 768 numbers that describe its MEANING,
so the search can find the right sentence even when the owner uses different words.

    python embed.py train   --init out/rag/ckpt.pt --pairs data/rag/embed_pairs.jsonl --out out/embed
    python embed.py library --model out/embed/ckpt.pt --passages data/rag/passages.jsonl

How it works:
  1. EMBED:  run the sentence through my GPT and AVERAGE the outputs of all its tokens -> 768 numbers,
             then scale them to length 1 (so comparing two sentences = their dot product, "cosine similarity").
  2. TRAIN (contrastive learning): take a batch of 128 question -> answer pairs. Each question should be
             most similar to ITS OWN answer and less similar to the other 127 answers in the batch.
             That is a 128-way multiple choice, trained with the normal cross-entropy loss.
  3. LIBRARY: embed every sentence of the search library once and save the numbers (out/embed/library.pt).
             At question time only the question needs to be embedded.
"""

import argparse
import json
import math
import random
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from model import GPTLanguageModel
from tokenizer import Tok

MAX_LEN = 64          # tokens per sentence/question (longer ones are cut)


def load_gpt(path, device):
    ckpt = torch.load(path, map_location="cpu")
    model = GPTLanguageModel(**ckpt["config"]).to(device)
    model.load_state_dict(ckpt["model"])
    return model, Tok(ckpt["meta"]), ckpt


def batch_ids(tok, texts, device):
    """Token ids padded on the right + a mask that is 1 for real tokens and 0 for padding."""
    ids = [tok.encode(t)[:MAX_LEN] or [tok.eot_id] for t in texts]
    L = max(len(x) for x in ids)
    idx = torch.tensor([x + [tok.eot_id] * (L - len(x)) for x in ids], device=device)
    mask = torch.tensor([[1] * len(x) + [0] * (L - len(x)) for x in ids], device=device, dtype=torch.float)
    return idx, mask


def embed(model, idx, mask):
    """1. EMBED: average of the GPT's last-layer outputs over the real tokens, scaled to length 1."""
    T = idx.shape[1]
    x = model.token_embedding_table(idx) + model.position_embedding_table(torch.arange(T, device=idx.device))
    h = model.ln_f(model.blocks(x)).float()                    # (B, T, 768): one vector per token
    # Padding is on the right and attention only looks backwards, so real tokens never "see" the padding.
    v = (h * mask[..., None]).sum(1) / mask.sum(1, keepdim=True)
    return F.normalize(v, dim=-1)


@torch.no_grad()
def embed_texts(model, tok, texts, device, bs=256):
    """Embed many texts (sorted by length so each batch has little padding). Returns (N, 768) on the CPU."""
    model.eval()
    order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
    out = torch.zeros(len(texts), model.lm_head.in_features)
    for s in range(0, len(order), bs):
        chunk = order[s:s + bs]
        idx, mask = batch_ids(tok, [texts[i] for i in chunk], device)
        with torch.autocast(device, dtype=torch.float16, enabled=device == "cuda"):
            out[chunk] = embed(model, idx, mask).cpu()
    return out


@torch.no_grad()
def retrieval_accuracy(model, tok, dev, device):
    """For each test question, rank all 1,000 test answers: is its own answer #1? In the top 5?"""
    q = embed_texts(model, tok, [p["q"] for p in dev], device)
    a = embed_texts(model, tok, [p["a"] for p in dev], device)
    rank = (q @ a.T).argsort(dim=1, descending=True)
    target = torch.arange(len(dev))[:, None]
    return (rank[:, :1] == target).any(1).float().mean().item(), (rank[:, :5] == target).any(1).float().mean().item()


def train(args):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(1337)
    rng = random.Random(1337)
    model, tok, ckpt = load_gpt(args.init, device)
    rows = [json.loads(l) for l in open(args.pairs, encoding="utf-8")]
    train_rows = [r for r in rows if r["split"] == "train"]
    dev = [r for r in rows if r["split"] == "dev"]
    steps = args.epochs * len(train_rows) // args.batch_size
    print(f"{len(train_rows):,} training pairs, {len(dev)} test pairs, {steps} steps, device {device}")

    top1, top5 = retrieval_accuracy(model, tok, dev, device)
    print(f"before training: right answer is #1 for {top1:.1%}, in the top 5 for {top5:.1%}", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    scaler = torch.amp.GradScaler(device, enabled=device == "cuda")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    start, step = time.time(), 0
    for epoch in range(args.epochs):
        rng.shuffle(train_rows)
        for b in range(0, len(train_rows) - args.batch_size + 1, args.batch_size):
            batch = train_rows[b:b + args.batch_size]
            # learning rate: short warm-up, then slowly down (cosine), like train.py
            lr = args.lr * min(1, (step + 1) / 100) * 0.5 * (1 + math.cos(math.pi * step / steps))
            for g in opt.param_groups:
                g["lr"] = lr
            model.train()                                       # dropout on (helps, like SimCSE)
            qi, qm = batch_ids(tok, [r["q"] for r in batch], device)
            ai, am = batch_ids(tok, [r["a"] for r in batch], device)
            with torch.autocast(device, dtype=torch.float16, enabled=device == "cuda"):
                q, a = embed(model, qi, qm), embed(model, ai, am)
            # 2. TRAIN: similarity of every question with every answer in the batch (128 x 128).
            #    The right answer for question i is answer i (the diagonal), so the "labels" are 0, 1, 2, ...
            sims = (q @ a.T) / args.temperature
            labels = torch.arange(len(batch), device=device)
            loss = (F.cross_entropy(sims, labels) + F.cross_entropy(sims.T, labels)) / 2   # both directions
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            step += 1
            if step % 50 == 0:
                print(f"step {step}/{steps}: loss {loss.item():.3f} ({(time.time() - start) / 60:.1f} min)", flush=True)
        top1, top5 = retrieval_accuracy(model, tok, dev, device)
        print(f"after epoch {epoch + 1}: right answer is #1 for {top1:.1%}, in the top 5 for {top5:.1%}", flush=True)
    torch.save({"model": model.state_dict(), "config": ckpt["config"], "meta": ckpt["meta"]}, out / "ckpt.pt")
    print("saved", out / "ckpt.pt")


def library(args):
    """3. LIBRARY: embed every search sentence once and save the numbers next to the model."""
    from rag import SentenceRetriever
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, tok, _ = load_gpt(args.model, device)
    texts = [p["text"] for p in SentenceRetriever(args.passages).passages]
    t = time.time()
    vecs = embed_texts(model, tok, texts, device)
    out = Path(args.model).parent / "library.pt"
    torch.save({"texts": texts, "vectors": vecs.half()}, out)
    print(f"embedded {len(texts):,} sentences in {time.time() - t:.0f}s -> {out}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["train", "library"])
    p.add_argument("--init", default="out/rag/ckpt.pt")
    p.add_argument("--pairs", default="data/rag/embed_pairs.jsonl")
    p.add_argument("--out", default="out/embed")
    p.add_argument("--model", default="out/embed/ckpt.pt")
    p.add_argument("--passages", default="data/rag/passages.jsonl")
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--batch_size", type=int, default=128)
    p.add_argument("--lr", type=float, default=3e-5)
    p.add_argument("--temperature", type=float, default=0.05)
    args = p.parse_args()
    train(args) if args.mode == "train" else library(args)
