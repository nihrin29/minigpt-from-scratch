"""
The GPT model, exactly as built in Karpathy's "Let's build GPT" video (Parts 10-16).

Read it from the bottom class (GPTLanguageModel) upwards:
  GPTLanguageModel -> many Blocks -> each Block = MultiHeadAttention + FeedForward
  MultiHeadAttention -> several Heads
"""

import torch
import torch.nn as nn
from torch.nn import functional as F


# ===== [Notes 4.3] Self-attention: Query, Key, Value =====
class Head(nn.Module):
    """One head of self-attention (video Part 10-11)."""

    def __init__(self, n_embd, head_size, block_size, dropout):
        super().__init__()
        # Query: "what am I looking for?"  Key: "what do I contain?"  Value: "what I share"
        self.key = nn.Linear(n_embd, head_size, bias=False)
        self.query = nn.Linear(n_embd, head_size, bias=False)
        self.value = nn.Linear(n_embd, head_size, bias=False)
        # Lower-triangle of 1s: used to stop tokens seeing the future. Not learned.
        self.register_buffer("tril", torch.tril(torch.ones(block_size, block_size)))
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        B, T, C = x.shape
        k = self.key(x)    # (B, T, head_size)
        q = self.query(x)  # (B, T, head_size)
        # Affinities: how much each token "matches" each earlier token.
        # Divide by sqrt(head_size) so softmax stays soft ("scaled" attention, Part 10 note 6).
        # [Notes 4.3] query · key = match score, divided by √head_size (note 6)
        wei = q @ k.transpose(-2, -1) * k.shape[-1] ** -0.5          # (B, T, T)
        # [Notes 4.2] the triangle mask: the future becomes -infinity
        wei = wei.masked_fill(self.tril[:T, :T] == 0, float("-inf"))  # hide the future
        # [Notes 4.2] softmax turns the scores into percentages
        wei = F.softmax(wei, dim=-1)                                  # rows sum to 1
        wei = self.dropout(wei)
        # [Notes 4.3] collect a weighted mix of the values
        v = self.value(x)  # (B, T, head_size)
        return wei @ v     # weighted sum of values: (B, T, head_size)


# ===== [Notes 4.4] Multi-head attention =====
class MultiHeadAttention(nn.Module):
    """Several heads in parallel, results joined together (Part 12)."""

    def __init__(self, n_embd, num_heads, head_size, block_size, dropout):
        super().__init__()
        self.heads = nn.ModuleList(
            [Head(n_embd, head_size, block_size, dropout) for _ in range(num_heads)]
        )
        self.proj = nn.Linear(head_size * num_heads, n_embd)  # back onto the residual "highway"
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        out = torch.cat([h(x) for h in self.heads], dim=-1)
        return self.dropout(self.proj(out))


# ===== [Notes 4.3 + 4.4] The same attention, all 12 heads at once (used in my training) =====
class FastMultiHeadAttention(nn.Module):
    """
    The SAME maths as MultiHeadAttention above, just computed for all heads at once
    (video Part 18: "batched multi-headed self-attention", like nanoGPT).
    About 2x faster on this laptop, so we use it for the long TinyStories training.

    - One Linear makes q, k and v for every head in one go.
    - The heads become an extra dimension: (B, n_head, T, head_size).
    - scaled_dot_product_attention does: q @ k^T * scale -> causal mask -> softmax -> dropout -> @ v
      which is exactly what Head.forward does by hand.
    """

    def __init__(self, n_embd, num_heads, head_size, block_size, dropout):
        super().__init__()
        self.n_head = num_heads
        self.qkv = nn.Linear(n_embd, 3 * n_embd, bias=False)
        self.proj = nn.Linear(n_embd, n_embd)
        self.dropout = nn.Dropout(dropout)
        self.attn_dropout = dropout

    def forward(self, x):
        B, T, C = x.shape
        q, k, v = self.qkv(x).split(C, dim=2)
        # (B, T, C) -> (B, n_head, T, head_size)
        q, k, v = [t.view(B, T, self.n_head, C // self.n_head).transpose(1, 2) for t in (q, k, v)]
        y = F.scaled_dot_product_attention(
            q, k, v, is_causal=True, dropout_p=self.attn_dropout if self.training else 0.0
        )
        y = y.transpose(1, 2).contiguous().view(B, T, C)  # join the heads back together
        return self.dropout(self.proj(y))


# ===== [Notes 4.5] Feed-forward: each token "thinks" on its own =====
class FeedForward(nn.Module):
    """Each token 'thinks' on its own about what it gathered (Part 13). 4x wider inside."""

    def __init__(self, n_embd, dropout, gelu=False):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_embd, 4 * n_embd),
            # ReLU = the video. GELU = what GPT-2 uses: a smoother version of ReLU
            # (small negative values aren't cut to exactly 0), which tends to train a bit better.
            nn.GELU() if gelu else nn.ReLU(),
            nn.Linear(4 * n_embd, n_embd),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        return self.net(x)


# ===== [Notes 4.8] The Transformer block =====
class Block(nn.Module):
    """Transformer block: communicate (attention), then compute (feed-forward)."""

    def __init__(self, n_embd, n_head, block_size, dropout, fast=True, gelu=False):
        super().__init__()
        head_size = n_embd // n_head
        attention = FastMultiHeadAttention if fast else MultiHeadAttention
        self.sa = attention(n_embd, n_head, head_size, block_size, dropout)
        self.ffwd = FeedForward(n_embd, dropout, gelu)
        self.ln1 = nn.LayerNorm(n_embd)
        self.ln2 = nn.LayerNorm(n_embd)

    def forward(self, x):
        # Residual connections (Part 14): x = x + something.  Pre-norm LayerNorm (Part 15).
        # [Notes 4.6] residual: x = x + ...   [Notes 4.7] LayerNorm first (ln1, ln2)
        x = x + self.sa(self.ln1(x))     # attention = communication
        x = x + self.ffwd(self.ln2(x))   # feed-forward = computation
        return x


# ===== [Notes 4.9] The whole GPT =====
class GPTLanguageModel(nn.Module):
    """The whole GPT (Part 16)."""

    def __init__(self, vocab_size, n_embd, n_head, n_layer, block_size, dropout,
                 fast=True, gelu=False, tie=False):
        super().__init__()
        self.block_size = block_size
        self.token_embedding_table = nn.Embedding(vocab_size, n_embd)      # "what" the token is
        self.position_embedding_table = nn.Embedding(block_size, n_embd)   # "where" it is (Part 9)
        self.blocks = nn.Sequential(
            *[Block(n_embd, n_head, block_size, dropout, fast, gelu) for _ in range(n_layer)]
        )
        self.ln_f = nn.LayerNorm(n_embd)             # final LayerNorm
        self.lm_head = nn.Linear(n_embd, vocab_size)  # scores (logits) for the next token
        self.apply(self._init_weights)
        if tie:
            # [Notes 7: GPT-2 improvements] Weight tying (GPT-2): the input table ("token -> numbers") and the output layer
            # ("numbers -> token scores") share ONE matrix. Similar tokens should look similar
            # going in and coming out, and it saves vocab_size x n_embd parameters.
            self.lm_head.weight = self.token_embedding_table.weight

    def _init_weights(self, module):
        # Small random starting numbers (from the final code in the video's repo).
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, idx, targets=None):
        B, T = idx.shape
        # [Notes 4.9] token embedding ("what") + position embedding ("where")
        tok_emb = self.token_embedding_table(idx)                                      # (B, T, C)
        pos_emb = self.position_embedding_table(torch.arange(T, device=idx.device))  # (T, C)
        x = tok_emb + pos_emb
        x = self.blocks(x)        # [Notes 4.9] 13 Transformer blocks
        x = self.ln_f(x)          # [Notes 4.7] final LayerNorm
        logits = self.lm_head(x)  # (B, T, vocab_size)   [Notes 4.1] logits = scores for the next token

        if targets is None:
            return logits, None
        B, T, C = logits.shape
        # [Notes 4.1] loss (cross-entropy) = how wrong the guesses are
        loss = F.cross_entropy(logits.view(B * T, C), targets.view(B * T))  # how wrong we are
        return logits, loss

    # ===== [Notes 4.11] Generation (how it writes) =====
    @torch.no_grad()
    def generate(self, idx, max_new_tokens, temperature=1.0, stop_id=None):
        """Write new text one token at a time (Part 4). Stops early at stop_id (end of story)."""
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -self.block_size:]        # can only look back block_size tokens
            logits, _ = self(idx_cond)
            logits = logits[:, -1, :] / max(temperature, 1e-6)  # last position only
            if temperature == 0:                        # greedy: always the most likely token (best for copying)
                idx_next = logits.argmax(dim=-1, keepdim=True)
            else:
                probs = F.softmax(logits, dim=-1)       # scores -> probabilities
                idx_next = torch.multinomial(probs, num_samples=1)  # pick one randomly
            idx = torch.cat((idx, idx_next), dim=1)
            if stop_id is not None and idx_next.item() == stop_id:
                break
        return idx
