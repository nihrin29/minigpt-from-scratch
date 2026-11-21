# MiniGPT from scratch

A GPT-style language model built from scratch in PyTorch and trained on my own, as a step toward an
animal-welfare and pet-care assistant for Bangladesh.

Course project for CSE 3200 – Design Project II, University of Liberal Arts Bangladesh (Fall 2026).

## What it is

- A decoder-only Transformer (the same design as GPT), following Andrej Karpathy's "Let's build GPT"
- My own BPE tokenizer with 8,192 word-pieces
- GPT-2 style improvements: weight tying, GELU, gradient clipping, weight decay, warm-up + cosine learning rate,
  mixed precision
- Trained on Kaggle (Tesla T4), with auto-stop and resume to work around the 12-hour session limit

## The trained model

| | |
|---|---|
| Parameters | 98.6 million (768 width, 12 heads, 13 layers) |
| Context | 256 tokens |
| Training data | 2.25 billion tokens (85% FineWeb-Edu, 15% Wikipedia) |
| Training | 122,000 steps over 4 Kaggle runs (~33 GPU hours) |
| Validation loss | 9.14 at the start → 2.87 at the end |

## Files

| File | What it does |
|---|---|
| `model.py` | The GPT model: attention heads, feed-forward, Transformer blocks |
| `tokenizer.py` | Turns text into token IDs and back (characters or BPE) |
| `prepare.py` | Learns the BPE word-pieces and encodes the text into `train.bin` / `val.bin` |
| `get_general_data.py` | Downloads FineWeb-Edu + Wikipedia and mixes them 85/15 |
| `train.py` | Training loop, checkpoints, time limit and resume |
| `sample.py` | Loads a trained model and generates text |
| `make_kaggle_notebook.py` | Builds the Kaggle notebooks from these files |

## Quick start

```
pip install torch numpy tokenizers pyarrow

# quick test on Shakespeare (character level)
python prepare.py data/shakespeare.txt data/shakespeare
python train.py --data data/shakespeare --out out/shakespeare --max_iters 3000

# generate text from a trained model
python sample.py out/general/ckpt.pt "The heart is an organ that"
```

## Next steps

- Fine-tune on pet-health questions and answers
- Add retrieval (RAG) over pet-care facts and Bangladesh's Animal Welfare Act 2019
- Faster generation (KV cache, streaming)
