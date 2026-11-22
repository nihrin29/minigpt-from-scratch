"""
Turning text into token IDs and back (video Part 2: encode / decode).

Two kinds of tokenizer:
  "char" - one character = one token (exactly like the 2-hour video). Used for Shakespeare.
  "bpe"  - word-pieces learned from the data (Byte Pair Encoding, like GPT-2).
           "The dog was happy" -> ["The", " dog", " was", " happy"] = 4 tokens instead of 17.

The tokenizer's details are kept in meta.json (made by prepare.py) and inside every saved model,
so a model always uses the same tokenizer it was trained with.
"""

import numpy as np

EOT = "<|endoftext|>"  # special token marking the end of one story


# ===== [Notes 2] Tokens: text -> numbers (encode) and numbers -> text (decode) =====
class Tok:
    def __init__(self, meta):
        self.meta = meta
        self.kind = meta.get("type", "char")  # old files (Shakespeare test) have no "type" = char
        if self.kind == "char":
            chars = meta["chars"]
            self.stoi = {ch: i for i, ch in enumerate(chars)}
            self.itos = {i: ch for i, ch in enumerate(chars)}
            self.vocab_size = len(chars)
            self.dtype = np.uint8   # < 256 tokens: 1 byte each on disk
            self.eot_id = None
        else:
            from tokenizers import Tokenizer
            self.bpe = Tokenizer.from_str(meta["tokenizer"])
            self.vocab_size = self.bpe.get_vocab_size()
            self.dtype = np.uint16  # up to 65,535 tokens: 2 bytes each on disk
            self.eot_id = self.bpe.token_to_id(EOT)

    def encode(self, text):
        if self.kind == "char":
            return [self.stoi[c] for c in text if c in self.stoi]
        return self.bpe.encode(text).ids

    def decode(self, ids):
        if self.kind == "char":
            return "".join(self.itos[i] for i in ids)
        return self.bpe.decode(ids, skip_special_tokens=False)
