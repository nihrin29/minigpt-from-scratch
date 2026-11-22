"""
Turn a text file into token IDs the model can train on (video Part 1-2: tokenization + split).

Usage:
    # characters, exactly like the video (Shakespeare)
    python prepare.py data/shakespeare.txt data/shakespeare

    # word-pieces: train our own BPE tokenizer with 4096 tokens (TinyStories)
    python prepare.py data/raw/train.txt data/tinystories --bpe 4096

    # fine-tuning data: reuse the tokenizer of the model we start from
    python prepare.py data/raw/pets.txt data/pets --vocab_from data/tinystories/meta.json

It writes, into the output folder:
    train.bin   90% of the token IDs
    val.bin     the last 10%
    meta.json   the tokenizer (so the same one is used for training and for writing)

Why .bin files instead of one big tensor like the video?
TinyStories is ~2 GB. As a PyTorch tensor of int64 that would need ~16 GB of RAM.
Saved as 1-2 bytes per token on disk, training reads just the parts it needs (memmap).
"""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

from tokenizer import EOT, Tok

MIN_COUNT = 100           # (char mode) characters rarer than this in big files are dropped
CHUNK = 50_000_000        # read big files 50 MB at a time so RAM stays low
BPE_TRAIN_BYTES = 300_000_000  # learn the word-pieces from the first ~300 MB (plenty for simple stories)


def build_char_meta(src):
    """Vocabulary = every character in the file (the video's `chars = sorted(set(text))`)."""
    counts = Counter()
    with open(src, encoding="utf-8", errors="ignore") as f:
        while block := f.read(CHUNK):
            counts.update(block)
    # Small files (like Shakespeare) keep every character, as in the video.
    min_count = MIN_COUNT if sum(counts.values()) > 10_000_000 else 1
    chars = sorted(ch for ch, n in counts.items() if n >= min_count and ch != "\x00")
    assert len(chars) < 255, "vocabulary must fit in one byte"
    return {"type": "char", "chars": chars}


def stories(src):
    """Yield one story at a time. TinyStories separates stories with a <|endoftext|> line."""
    story = []
    with open(src, encoding="utf-8", errors="ignore") as f:
        for line in f:
            if line.strip() == EOT:
                text = "".join(story).strip()
                if text:
                    yield text
                story = []
            else:
                story.append(line)
    text = "".join(story).strip()
    if text:
        yield text


# ===== [Notes 2: BPE] Learning the 8,192 word-pieces =====
def build_bpe_meta(src, vocab_size):
    """
    Learn word-pieces with Byte Pair Encoding (the GPT-2 method, Karpathy's tokenizer video):
    start from single bytes, then repeatedly merge the most common neighbouring pair
    ("t"+"h" -> "th", "th"+"e" -> "the", ...) until we have vocab_size tokens.
    """
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        special_tokens=[EOT],
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
    )

    def sample():
        seen = 0
        for s in stories(src):
            yield s
            seen += len(s)
            if seen > BPE_TRAIN_BYTES:
                return

    tok.train_from_iterator(sample(), trainer)
    return {"type": "bpe", "tokenizer": tok.to_str()}


def encode_file(src, tok, out_path):
    """Write every token ID to out_path. Returns how many tokens were written."""
    total = 0
    with open(out_path, "wb") as out:
        if tok.kind == "char":
            # Fast lookup table: character code -> ID (255 = unknown, gets skipped).
            lut = np.full(0x110000, 255, dtype=np.uint8)
            for ch, i in tok.stoi.items():
                lut[ord(ch)] = i
            with open(src, encoding="utf-8", errors="ignore") as f:
                while block := f.read(CHUNK):
                    ids = lut[np.frombuffer(block.encode("utf-32-le"), dtype=np.uint32)]
                    ids = ids[ids != 255]
                    ids.tofile(out)
                    total += len(ids)
        else:
            # Encode stories in batches (uses all CPU cores); each story ends with <|endoftext|>.
            batch = []

            def flush():
                nonlocal total
                ids = []
                for enc in tok.bpe.encode_batch(batch):
                    ids.extend(enc.ids)
                    ids.append(tok.eot_id)
                np.array(ids, dtype=np.uint16).tofile(out)
                total += len(ids)
                batch.clear()

            for s in stories(src):
                batch.append(s)
                if len(batch) == 20_000:
                    flush()
            if batch:
                flush()
    return total


def main():
    p = argparse.ArgumentParser()
    p.add_argument("src")
    p.add_argument("out_dir")
    p.add_argument("--bpe", type=int, default=0, help="train a BPE tokenizer with this many tokens")
    p.add_argument("--vocab_from", default=None, help="reuse the tokenizer in this meta.json")
    args = p.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.vocab_from:
        meta = json.loads(Path(args.vocab_from).read_text(encoding="utf-8"))
        meta.setdefault("type", "char")
    elif args.bpe:
        print(f"learning {args.bpe} word-pieces ...")
        meta = build_bpe_meta(args.src, args.bpe)
    else:
        meta = build_char_meta(args.src)
    tok = Tok(meta)

    print("encoding ...")
    all_ids = out_dir / "all.bin"
    total = encode_file(args.src, tok, all_ids)

    # [Notes 3] 90 / 10 split (train / val), same as the video.
    data = np.memmap(all_ids, dtype=tok.dtype, mode="r")
    n = int(0.9 * total)
    data[:n].tofile(out_dir / "train.bin")
    data[n:].tofile(out_dir / "val.bin")
    del data
    all_ids.unlink()

    (out_dir / "meta.json").write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")
    print(f"{meta['type']} tokenizer, vocab size {tok.vocab_size} | train: {n:,} tokens | val: {total - n:,} tokens")


if __name__ == "__main__":
    main()
