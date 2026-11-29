"""
GRPO (Group Relative Policy Optimization): reinforcement learning for the RAG model, the method DeepSeek-R1 uses.

    python grpo.py --init out/rag/ckpt.pt --data data/rag/grpo_prompts.jsonl --out out/grpo --steps 250

The idea in 4 steps (repeated every training step):
  1. ASK:    take a question + its 3 context sentences
  2. TRY:    the model writes G different answers to it (a little randomness, temperature 1)
  3. GRADE:  each answer gets reward 1 if it copied the correct sentence (or said "not found" when
             nothing fits), else 0. The correct answer is only used for grading, the model never sees it.
  4. LEARN:  compare each answer with its GROUP's average reward (that is the "group relative" part).
             Better-than-average answers become more likely, worse ones less likely.
             A frozen copy of the starting model (v4) keeps the model from drifting too far (KL penalty).

No reward model and no value model are needed (that is what makes GRPO simpler than ChatGPT's PPO).
"""

import argparse
import json
import random
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from model import GPTLanguageModel
from rag import words
from tokenizer import Tok

NOT_FOUND = "I couldn't find"


# ---------- 3. GRADE: the reward rule ----------
def reward(answer, gold):
    """1.0 if the answer is the correct sentence (or a correct "not found"), else 0.0."""
    answer = answer.strip()
    if gold.startswith(NOT_FOUND):                 # nothing in the context answers the question
        return 1.0 if answer.startswith(NOT_FOUND) else 0.0
    if answer.startswith(NOT_FOUND):               # said "not found" but the answer WAS there
        return 0.0
    a, g = set(words(answer)), set(words(gold))
    if not a or not g:
        return 0.0
    same = len(a & g)
    # copied the right sentence: almost all its words match, and it didn't add much else
    return 1.0 if same / len(g) >= 0.8 and same / len(a) >= 0.8 else 0.0


# ---------- 2. TRY: the model writes G answers to the same prompt ----------
@torch.no_grad()
def sample_answers(model, prompt_ids, G, max_new, temperature, eot, device):
    idx = torch.tensor([prompt_ids] * G, device=device)       # G copies of the same prompt (same length, no padding)
    done = torch.zeros(G, dtype=torch.bool, device=device)
    for _ in range(max_new):
        with torch.autocast(device, dtype=torch.float16, enabled=device == "cuda"):
            logits, _ = model(idx)
        probs = F.softmax(logits[:, -1, :].float() / temperature, dim=-1)
        nxt = torch.multinomial(probs, 1)                      # pick each next token randomly (by probability)
        nxt[done] = eot                                        # finished answers just keep adding <|endoftext|>
        idx = torch.cat([idx, nxt], dim=1)
        done |= nxt.squeeze(1) == eot
        if done.all():
            break
    return idx[:, len(prompt_ids):]                            # only the answers, shape (G, T)


def answer_mask(ans, eot):
    """1 for the answer's tokens up to and including the first <|endoftext|>, 0 after it."""
    is_eot = (ans == eot).int()
    return (torch.cumsum(is_eot, dim=1) - is_eot) == 0


def answer_logprobs(model, prompt_ids, ans, device):
    """log-probability the model gives to each token of each answer, shape (G, T)."""
    G = ans.shape[0]
    prompt = torch.tensor([prompt_ids] * G, device=device)
    full = torch.cat([prompt, ans], dim=1)
    with torch.autocast(device, dtype=torch.float16, enabled=device == "cuda"):
        logits, _ = model(full[:, :-1])
    logits = logits[:, len(prompt_ids) - 1:, :].float()         # the positions that predict the answer tokens
    return torch.log_softmax(logits, dim=-1).gather(-1, ans.unsqueeze(-1)).squeeze(-1)


@torch.no_grad()
def evaluate(model, tok, rows, device, max_new):
    """Greedy answers (like the app) on held-out questions: share answered correctly."""
    ok = 0
    for r in rows:
        ids = tok.encode(r["prompt"])
        out = model.generate(torch.tensor([ids], device=device), max_new, temperature=0, stop_id=tok.eot_id)[0]
        ans = tok.decode(out[len(ids):].tolist()).replace("<|endoftext|>", "").split("\n")[0]
        ok += reward(ans, r["gold"])
    return ok / len(rows)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--init", default="out/rag/ckpt.pt")
    p.add_argument("--data", default="data/rag/grpo_prompts.jsonl")
    p.add_argument("--out", default="out/grpo")
    p.add_argument("--steps", type=int, default=250)
    p.add_argument("--prompts_per_step", type=int, default=8)   # B questions per step
    p.add_argument("--group", type=int, default=8)              # G answers per question
    p.add_argument("--lr", type=float, default=2e-6)
    p.add_argument("--beta", type=float, default=0.04)          # strength of the "stay close to v4" penalty
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--max_new", type=int, default=60)
    p.add_argument("--eval_every", type=int, default=50)
    p.add_argument("--n_eval", type=int, default=100)
    p.add_argument("--max_minutes", type=float, default=600)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()

    device = args.device
    torch.manual_seed(1337)
    rng = random.Random(1337)
    ckpt = torch.load(args.init, map_location="cpu")
    tok, cfg = Tok(ckpt["meta"]), ckpt["config"]

    policy = GPTLanguageModel(**cfg).to(device)    # the model we train
    policy.load_state_dict(ckpt["model"])
    ref = GPTLanguageModel(**cfg).to(device)       # frozen copy of v4 (never changes)
    ref.load_state_dict(ckpt["model"])
    policy.eval()                                  # no dropout: the same model writes and learns
    ref.eval()
    for q in ref.parameters():
        q.requires_grad_(False)

    rows = [json.loads(l) for l in open(args.data, encoding="utf-8")]
    train = [r for r in rows if r["split"] == "train"]
    evals = [r for r in rows if r["split"] == "eval"][:args.n_eval]
    print(f"{len(train)} training questions, {len(evals)} eval questions, device {device}")

    opt = torch.optim.AdamW(policy.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=0.0)
    scaler = torch.amp.GradScaler(device, enabled=device == "cuda")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    best = evaluate(policy, tok, evals, device, args.max_new)
    print(f"step 0: eval accuracy {best:.1%} (the starting v4 model)")
    torch.save({"model": policy.state_dict(), "config": cfg, "meta": ckpt["meta"]}, out / "ckpt.pt")

    start = time.time()
    for step in range(1, args.steps + 1):
        batch = rng.sample(train, args.prompts_per_step)        # 1. ASK
        opt.zero_grad(set_to_none=True)
        rewards_all, used = [], 0
        for r in batch:
            ids = tok.encode(r["prompt"])
            ans = sample_answers(policy, ids, args.group, args.max_new, args.temperature, tok.eot_id, device)  # 2. TRY
            texts = [tok.decode(a.tolist()).split("<|endoftext|>")[0].split("\n")[0] for a in ans]
            rew = torch.tensor([reward(t, r["gold"]) for t in texts], device=device)                         # 3. GRADE
            rewards_all += rew.tolist()
            if rew.std() == 0:            # all answers equally good (or bad): nothing to compare, skip
                continue
            adv = (rew - rew.mean()) / (rew.std() + 1e-4)       # 4. LEARN: better or worse than the group average?
            mask = answer_mask(ans, tok.eot_id).float()
            logp = answer_logprobs(policy, ids, ans, device)
            with torch.no_grad():
                ref_logp = answer_logprobs(ref, ids, ans, device)
            # KL penalty (how far the model moved from v4 on these tokens), always >= 0
            kl = torch.exp(ref_logp - logp) - (ref_logp - logp) - 1
            per_token = -adv[:, None] * logp + args.beta * kl
            loss = ((per_token * mask).sum(1) / mask.sum(1).clamp(min=1)).mean() / args.prompts_per_step
            scaler.scale(loss).backward()
            used += 1
        if used:
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
        mins = (time.time() - start) / 60
        if step % 10 == 0:
            print(f"step {step}: mean reward of tried answers {sum(rewards_all) / len(rewards_all):.2f}, "
                  f"questions used {used}/{len(batch)} ({mins:.1f} min)", flush=True)
        if step % args.eval_every == 0 or step == args.steps or mins > args.max_minutes:
            acc = evaluate(policy, tok, evals, device, args.max_new)
            print(f"step {step}: eval accuracy {acc:.1%}", flush=True)
            if acc >= best:                                     # keep the best model only
                best = acc
                torch.save({"model": policy.state_dict(), "config": cfg, "meta": ckpt["meta"]}, out / "ckpt.pt")
                print(f"  saved (best so far)")
        if mins > args.max_minutes:
            print("time limit reached")
            break
    print(f"done. best eval accuracy {best:.1%} -> {out / 'ckpt.pt'}")


if __name__ == "__main__":
    main()
