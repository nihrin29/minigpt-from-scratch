"""
Prepare fine-tuning data so the loss counts ONLY the answer (loss masking, like real chat-model fine-tuning).

    python prepare_sft.py data/raw/rag_train.txt data/rag_sft --vocab_from base_meta.json --block_size 256

Normal training (prepare.py) glues all text together and learns every token, including long contexts.
Here every example gets its own row:

    tokens: [Context: ... Question: ... Answer:][ the answer ... <|endoftext|>][padding]
    mask:   [            0 0 0 0 0 0          ][       1 1 1 1 1 1           ][ 0 0 0 ]

Only the tokens with mask 1 are used to compute the loss, so the model spends all its effort on
"given this context and question, write the right answer".

Writes train_x.npy / train_m.npy / val_x.npy / val_m.npy and meta.json.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from tokenizer import EOT, Tok


def main():
    p = argparse.ArgumentParser()
    p.add_argument("src")
    p.add_argument("out_dir")
    p.add_argument("--vocab_from", required=True)
    p.add_argument("--block_size", type=int, default=256)
    args = p.parse_args()

    meta = json.loads(Path(args.vocab_from).read_text(encoding="utf-8"))
    tok = Tok(meta)
    T = args.block_size + 1                       # +1 because targets are the inputs shifted by one

    rows, masks, skipped = [], [], 0
    for ex in open(args.src, encoding="utf-8").read().split(EOT):
        ex = ex.strip()
        if "Answer:" not in ex:
            continue
        cut = ex.index("Answer:") + len("Answer:")
        prompt_ids = tok.encode(ex[:cut])             # Context + Question + "Answer:"
        answer_ids = tok.encode(ex[cut:]) + [tok.eot_id]
        ids = prompt_ids + answer_ids
        if len(ids) > T:
            skipped += 1
            continue
        row = np.full(T, tok.eot_id, dtype=np.uint16)   # pad with <|endoftext|>
        row[:len(ids)] = ids
        mask = np.zeros(T, dtype=np.uint8)
        mask[len(prompt_ids):len(ids)] = 1             # learn only the answer (and the stop token)
        rows.append(row)
        masks.append(mask)

    rows, masks = np.stack(rows), np.stack(masks)
    n = int(0.95 * len(rows))                          # 95% train, 5% validation
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / "train_x.npy", rows[:n]); np.save(out / "train_m.npy", masks[:n])
    np.save(out / "val_x.npy", rows[n:]); np.save(out / "val_m.npy", masks[n:])
    (out / "meta.json").write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")
    print(f"{len(rows):,} examples ({n:,} train, {len(rows) - n:,} val), skipped {skipped} too long | "
          f"answer tokens per example: {masks.sum(1).mean():.0f}")


if __name__ == "__main__":
    main()
