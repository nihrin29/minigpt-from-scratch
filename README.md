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

## Boop: the pet-care app

Boop is the web app on top of the model: a friendly pet-care chatbot that answers from trusted sources.

```
pip install flask
python app/server.py          # then open http://localhost:5000
```

It uses the RAG model `out/rag/ckpt.pt` (through `PetAssistant` in `rag_chat.py`). Without that file it
still runs and shows the best search result instead of a model answer.

**How the parts connect**

```
Browser (HTML / CSS / JavaScript)
   │  pages + fetch() calls
   ▼
app/server.py (Flask routes) ──► app/db.py (SQLite: users, pets, health, chats, messages, notes, feedback)
   │
   ▼
app/assistant.py (Boop's brain)
   ├─ small talk (hi / thanks / bye) → friendly reply + mood
   ├─ app/safety.py  → checked list of foods, plants, medicines → verified Toxic / Careful / Safe badge
   ├─ rag_chat.py    → rag.py search finds 3 sentences → my GPT copies the right one (temperature 0)
   └─ simple rules   → Boop's mood, emergency banner, follow-up questions
```

| File | What it does |
|---|---|
| `app/server.py` | All pages and API routes: accounts, chat, pets, vets, developer, settings |
| `app/assistant.py` | One question → one answer (safety check, search + model, mood, follow-ups) |
| `app/safety.py` | Hand-checked list of ~55 foods, plants and medicines (the guardrail) |
| `app/content.py` | Greetings, tips, starter questions, human years, health due dates |
| `app/compare.py` | Developer page: asks the base / pet fine-tune / RAG models one at a time |
| `app/db.py` | SQLite tables |
| `app/templates/` | The HTML pages (`macros.html` draws Boop and the pet avatars) |
| `app/static/` | `css/boop.css` (all styles), `js/` (chat, map, developer), Leaflet and the Nunito font |

**Screens:** welcome · sign up + add your pet · log in · chat (sources panel, safety badge, moods, read aloud,
voice input, save to notes) · My pets (health timeline, notes, vet report) · Find a vet (map) ·
Developer (Inspect, Compare, Stats) · Settings.

## Next steps

- Fine-tune on pet-health questions and answers
- Add retrieval (RAG) over pet-care facts and Bangladesh's Animal Welfare Act 2019
- Faster generation (KV cache, streaming)
