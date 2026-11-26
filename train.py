"""
Train the GPT (video Part 3, 5, 6, 16).

Examples:
    # quick test on Shakespeare
    python train.py --data data/shakespeare --out out/shakespeare --max_iters 3000

    # fine-tune: start from a saved model, smaller learning rate
    python train.py --data data/pets --out out/pets --init_from out/tinystories/ckpt.pt --lr 1e-4
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from model import GPTLanguageModel
from tokenizer import Tok

# ---- [Notes 7: My settings] Settings (hyperparameters). Defaults are sized for a 2 GB laptop GPU. ----
p = argparse.ArgumentParser()
p.add_argument("--data", required=True)          # folder made by prepare.py
p.add_argument("--out", required=True)           # where to save the model
p.add_argument("--init_from", default=None)      # a saved model to continue from (fine-tuning)
p.add_argument("--batch_size", type=int, default=32)
p.add_argument("--block_size", type=int, default=128)  # context length
p.add_argument("--n_embd", type=int, default=192)
p.add_argument("--n_head", type=int, default=6)
p.add_argument("--n_layer", type=int, default=6)
p.add_argument("--dropout", type=float, default=0.2)
p.add_argument("--lr", type=float, default=1e-3)
p.add_argument("--max_iters", type=int, default=5000)
p.add_argument("--eval_interval", type=int, default=250)
p.add_argument("--eval_iters", type=int, default=50)
p.add_argument("--slow", action="store_true")    # use the video's one-head-at-a-time attention
p.add_argument("--warmup", type=int, default=0)  # learning-rate warm-up steps (0 = constant lr)
p.add_argument("--amp", action="store_true")     # half-precision maths: faster on Kaggle GPUs, not on the MX450
p.add_argument("--max_hours", type=float, default=0)  # stop + save after this many hours (0 = no limit)
p.add_argument("--resume", default=None)         # a last.pt to continue an unfinished training run
# GPT-2 improvements (from the "Reproduce GPT-2" video). Defaults = the 2-hour video's behaviour.
p.add_argument("--gelu", action="store_true")    # GELU instead of ReLU in the feed-forward layer
p.add_argument("--tie", action="store_true")     # weight tying: input table and output layer share weights
p.add_argument("--grad_clip", type=float, default=0)       # cap the size of each update (GPT-2: 1.0)
p.add_argument("--weight_decay", type=float, default=0.01)  # PyTorch's AdamW default (GPT-2: 0.1)
p.add_argument("--beta2", type=float, default=0.999)        # PyTorch's AdamW default (GPT-2: 0.95)
p.add_argument("--sft", action="store_true")    # data from prepare_sft.py: one example per row, loss on answers only
args = p.parse_args()

torch.manual_seed(1337)
device = "cuda" if torch.cuda.is_available() else "cpu"
data_dir, out_dir = Path(args.data), Path(args.out)
out_dir.mkdir(parents=True, exist_ok=True)

# ---- [Notes 2] Tokenizer (encode / decode, Part 2) ----
meta = json.loads((data_dir / "meta.json").read_text(encoding="utf-8"))
tok = Tok(meta)
vocab_size = tok.vocab_size

# ---- [Notes 3] Data loader (Part 3): random offsets -> chunks of 256 -> batches of 64 ----
sft_data = {}
if args.sft:
    # [Notes 10] Fine-tuning with loss masking: each row is one example, mask = 1 on the answer tokens.
    for split in ("train", "val"):
        sft_data[split] = (np.load(data_dir / f"{split}_x.npy"), np.load(data_dir / f"{split}_m.npy"))


def get_batch(split):
    if args.sft:
        rows, masks = sft_data[split]
        ix = np.random.randint(0, len(rows), args.batch_size)          # random examples
        x = torch.from_numpy(rows[ix, :-1].astype(np.int64))
        y = torch.from_numpy(rows[ix, 1:].astype(np.int64))
        y[torch.from_numpy(masks[ix, 1:] == 0)] = -100                 # -100 = "ignore this position" in the loss
        return x.to(device), y.to(device)
    # memmap = read straight from disk, so huge files don't fill the RAM
    data = np.memmap(data_dir / f"{split}.bin", dtype=tok.dtype, mode="r")
    ix = torch.randint(len(data) - args.block_size, (args.batch_size,))  # random offsets
    x = torch.stack([torch.from_numpy(data[i:i + args.block_size].astype(np.int64)) for i in ix])
    y = torch.stack([torch.from_numpy(data[i + 1:i + 1 + args.block_size].astype(np.int64)) for i in ix])
    return x.to(device), y.to(device)

# ---- Model ----
state = None
if args.resume:
    # [Notes 8] Resume: continue an unfinished run (e.g. after Kaggle's time limit): same model, same settings.
    state = torch.load(args.resume, map_location=device)
    assert state["meta"] == meta, "resumed run must use the same tokenizer (prepare with --vocab_from)"
    cfg = state["config"]
    model = GPTLanguageModel(**cfg)
    model.load_state_dict(state["model"])
    print(f"resuming from {args.resume} at step {state['iter']}")
elif args.init_from:
    # [Notes 10] Fine-tuning: start from an already trained model
    ckpt = torch.load(args.init_from, map_location=device)
    cfg = ckpt["config"]
    assert ckpt["meta"] == meta, "fine-tune data must use the same tokenizer (prepare it with --vocab_from)"
    cfg["dropout"] = args.dropout
    model = GPTLanguageModel(**cfg)
    model.load_state_dict(ckpt["model"])
    print(f"continuing from {args.init_from}")
else:
    cfg = dict(vocab_size=vocab_size, n_embd=args.n_embd, n_head=args.n_head,
               n_layer=args.n_layer, block_size=args.block_size, dropout=args.dropout,
               fast=not args.slow, gelu=args.gelu, tie=args.tie)
    model = GPTLanguageModel(**cfg)
model = model.to(device)
args.block_size = cfg["block_size"]
if args.sft:
    assert sft_data["train"][0].shape[1] == args.block_size + 1, "prepare_sft.py --block_size must match the model"
print(f"{sum(p.numel() for p in model.parameters()) / 1e6:.2f} M parameters | device: {device}")

# ---- [Notes 7: Checking and saving] Average loss over many batches (Part 6) ----
@torch.no_grad()
def estimate_loss():
    out = {}
    model.eval()  # switch off dropout
    for split in ["train", "val"]:
        losses = torch.zeros(args.eval_iters)
        for k in range(args.eval_iters):
            X, Y = get_batch(split)
            # Same half-precision mode as training (--amp): ~2-3x faster checks on the T4.
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=args.amp):
                _, loss = model(X, Y)
            losses[k] = loss.item()
        out[split] = losses.mean().item()
    model.train()
    return out

def save():
    """The best model so far: used for sampling and fine-tuning."""
    torch.save({"model": model.state_dict(), "config": cfg, "meta": meta}, out_dir / "ckpt.pt")


def save_last(it):
    """Everything needed to carry on later: model, optimizer memory, step number, loss history."""
    torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                "scaler": scaler.state_dict(), "iter": it, "best_val": best_val, "log": log,
                "config": cfg, "meta": meta}, out_dir / "last.pt")

# ---- Training loop (Part 5) ----
# [Notes 7: GPT-2 improvements] AdamW optimizer with weight decay.
# Weight decay gently pulls the big weight matrices towards zero, so no single number grows huge.
# Like GPT-2, it's only applied to matrices (2-D), not to biases or LayerNorm (1-D).
params = [p for p in model.parameters() if p.requires_grad]
optimizer = torch.optim.AdamW(
    [{"params": [p for p in params if p.dim() >= 2], "weight_decay": args.weight_decay},
     {"params": [p for p in params if p.dim() < 2], "weight_decay": 0.0}],
    lr=args.lr, betas=(0.9, args.beta2),
)
# Only used with --amp: keeps tiny half-precision gradients from rounding to zero.
# Without --amp it does nothing, so the loop is the same as the video's.
scaler = torch.amp.GradScaler(enabled=args.amp)


# [Notes 7: GPT-2 improvements] warm-up + cosine learning-rate schedule
def get_lr(it):
    """
    Learning-rate schedule (an idea from the GPT-2 video, not the 2-hour one).
    - warm-up: start tiny and grow to lr, so early random steps don't wreck the model
    - then slowly lower it (cosine) to lr/10, so the model "settles" at the end
    With --warmup 0 the lr just stays constant, exactly like the 2-hour video.
    """
    import math
    if args.warmup == 0:
        return args.lr
    if it < args.warmup:
        return args.lr * (it + 1) / args.warmup
    progress = (it - args.warmup) / max(1, args.max_iters - args.warmup)
    return args.lr / 10 + 0.5 * (args.lr - args.lr / 10) * (1 + math.cos(math.pi * progress))


log = []
best_val = float("inf")
start_iter = 0
if state:  # pick up exactly where the last run stopped
    optimizer.load_state_dict(state["optimizer"])
    scaler.load_state_dict(state["scaler"])
    start_iter, best_val, log = state["iter"], state["best_val"], state["log"]
    del state

# ===== [Notes 7: The loop] The main training loop, repeated 122,000 times =====
start = time.time()
for it in range(start_iter, args.max_iters + 1):
    for group in optimizer.param_groups:
        group["lr"] = get_lr(it)

    # [Notes 8] Time limit (Kaggle stops runs at 12 h): save everything and stop cleanly.
    if args.max_hours and time.time() - start > args.max_hours * 3600:
        save_last(it)
        print(f"time limit reached at step {it}: saved last.pt, resume with --resume")
        break

    # [Notes 7: Checking and saving] every 2,000 steps: check the loss, save ckpt.pt / last.pt
    if it % args.eval_interval == 0:
        losses = estimate_loss()
        mins = (time.time() - start) / 60
        print(f"step {it}: train loss {losses['train']:.4f}, val loss {losses['val']:.4f} ({mins:.1f} min)")
        log.append({"step": it, **losses})
        (out_dir / "log.json").write_text(json.dumps(log))
        if losses["val"] < best_val:  # keep the best version so far
            best_val = losses["val"]
            save()
        save_last(it)  # also save progress, in case the run is cut off unexpectedly

    # [Notes 7: The loop] one training step: batch -> guess -> loss -> backprop -> update
    xb, yb = get_batch("train")
    with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=args.amp):
        _, loss = model(xb, yb)             # 1. predict + measure how wrong
    optimizer.zero_grad(set_to_none=True)   # 2. clear old gradients
    scaler.scale(loss).backward()           # 3. backpropagation
    if args.grad_clip:
        # [Notes 7: GPT-2 improvements] Gradient clipping (GPT-2): if one unlucky batch gives a huge gradient,
        # shrink it so a single step can't wreck what the model has learned.
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
    scaler.step(optimizer)                  # 4. update the numbers
    scaler.update()

# ---- Show some generated text ----
start_id = tok.eot_id if tok.eot_id is not None else 0  # BPE: start as if a new story begins
context = torch.tensor([[start_id]], dtype=torch.long, device=device)
print(tok.decode(model.generate(context, max_new_tokens=300)[0].tolist()))
