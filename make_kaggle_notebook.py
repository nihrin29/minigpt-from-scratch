"""
Builds the Kaggle notebooks from the project's code files, so Kaggle runs exactly the same code.

    python make_kaggle_notebook.py

Makes:
    kaggle_tinystories.ipynb  - 52M model on TinyStories (simple stories)
    kaggle_general.ipynb      - ~100M model on FineWeb-Edu + Wikipedia (general English)
    kaggle_finetune.ipynb     - fine-tune that model on pet-care Q&A

Big data lives in /tmp on Kaggle, so it isn't copied into the saved Output (only out/ is).
"""

import json
from pathlib import Path

HERE = Path(__file__).parent
DATA = "/tmp/data"


def md(s):
    return {"cell_type": "markdown", "metadata": {}, "source": s}


def code(s):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s}


def writefile(name):
    return code(f"%%writefile {name}\n" + (HERE / name).read_text(encoding="utf-8"))


def notebook(name, title, intro, files, data_md, data_code, run, train_md, train_args, prompts):
    out = f"out/{run}"
    cells = [
        md(f"# {title}\n{intro}\n\n"
           "**Settings:** Accelerator = **GPU T4**, Internet = **On**.\n\n"
           "**To run:** **Save Version → Save & Run All (Commit)**. It keeps running after you close the tab.\n\n"
           "**Time limit:** training stops itself after **10.5 hours** (+ setup ≈ 11 h), under Kaggle's 12 h. "
           f"Everything is saved in the run's **Output** (`{out}/`)."),
        *[writefile(f) for f in files],
        md("## 1. Check the GPU"),
        code("!nvidia-smi\nimport torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))\n!df -h /tmp /kaggle/working"),
        md("## 2. Resume setting\n"
           "**First run:** leave `RESUME` empty.\n\n"
           "**If a run stopped at the time limit:** open this notebook again, **Add Input → Your Work → this notebook's output**, "
           f"set `RESUME` to the path of `last.pt` there (like `/kaggle/input/<notebook-name>/{out}/last.pt`), and run again. "
           "The data is then encoded with the SAME tokenizer as before, and training continues from the same step."),
        code('RESUME = ""\n'
             'resume_flag = f"--resume {RESUME}" if RESUME else ""\n'
             "if RESUME:\n"
             "    import json, torch\n"
             '    json.dump(torch.load(RESUME, map_location="cpu")["meta"], open("old_meta.json", "w"))\n'
             '    tok_flag = "--vocab_from old_meta.json"\n'
             "else:\n"
             '    tok_flag = ""\n'
             'print("resume:", RESUME or "no (fresh start)")'),
        md(data_md.replace("## 2.", "## 3.")),
        code(data_code),
        md(train_md.replace("## 3.", "## 4.") + "\n\n"
           "- `ckpt.pt` = best model so far, `last.pt` = everything needed to continue"),
        code(f"!python -u train.py --data {DATA}/{run} --out {out} {{resume_flag}} {train_args}"),
        md("## 5. Let it write"),
        code("\n".join(f'!python sample.py {out}/ckpt.pt "{p}"' for p in prompts)),
        md("## 6. Keep the tokenizer with the model (needed for fine-tuning later)"),
        code(f"!cp {DATA}/{run}/meta.json {out}/meta.json\n!ls -la {out}"),
    ]
    nb = {"cells": cells,
          "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                       "language_info": {"name": "python"}},
          "nbformat": 4, "nbformat_minor": 5}
    (HERE / name).write_text(json.dumps(nb, indent=1), encoding="utf-8")
    print("wrote", name)


COMMON = ("--block_size 256 --batch_size 64 --dropout 0 --warmup 1000 "
          "--eval_interval 2000 --eval_iters 100 "
          "--gelu --tie --grad_clip 1.0 --weight_decay 0.1 --beta2 0.95 --amp --max_hours 10.5")

notebook(
    "kaggle_tinystories.ipynb",
    "MiniGPT: TinyStories, 52M parameters",
    "Our own word-piece tokenizer (4096 tokens) + GPT-2 improvements. Simple, clean English stories.",
    ["tokenizer.py", "model.py", "prepare.py", "train.py", "sample.py"],
    "## 2. Download TinyStories (~2.2 GB), learn 4096 word-pieces, turn the text into token IDs",
    f"!mkdir -p {DATA}/raw\n"
    f"!wget -q -O {DATA}/raw/train.txt https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/TinyStoriesV2-GPT4-train.txt\n"
    f"!python prepare.py {DATA}/raw/train.txt {DATA}/tinystories {{tok_flag or '--bpe 4096'}}\n"
    f"!rm {DATA}/raw/train.txt",
    "tinystories",
    "## 3. Train (~52M parameters: 640 embedding, 10 heads, 10 layers)\n"
    "- TinyStories is ~500M training tokens; 60,000 steps × 64 × 256 ≈ **2 passes** (~1B tokens, the ~20 tokens/parameter rule)",
    "--n_embd 640 --n_head 10 --n_layer 10 --lr 6e-4 --max_iters 60000 " + COMMON,
    ["Once upon a time, there was a little dog", "Lily found a hurt cat in the rain."],
)

notebook(
    "kaggle_general.ipynb",
    "MiniGPT: general English (FineWeb-Edu + Wikipedia), ~100M parameters",
    "A general English base model: 85% FineWeb-Edu (educational web pages) + 15% Wikipedia. "
    "Our own word-piece tokenizer (8192 tokens) + GPT-2 improvements.",
    ["tokenizer.py", "model.py", "prepare.py", "train.py", "sample.py", "get_general_data.py"],
    "## 2. Download FineWeb-Edu + Wikipedia, mix them 85/15, learn 8192 word-pieces, turn the text into token IDs\n"
    "About 9.5 billion characters ≈ 2.2 billion tokens (~2B for training = the ~20 tokens/parameter rule for 100M). "
    "This step takes a while (download + encoding).",
    f"!python -u get_general_data.py {DATA}/raw/general.txt --chars 9.5e9 --wiki_share 0.15 --n_fineweb 5 --n_wiki 4 --tmp {DATA}/parquet\n"
    "!df -h /tmp\n"
    f"!python -u prepare.py {DATA}/raw/general.txt {DATA}/general {{tok_flag or '--bpe 8192'}}\n"
    f"!rm {DATA}/raw/general.txt",
    "general",
    "## 3. Train (~98.6M parameters: 768 embedding, 12 heads, 13 layers)\n"
    "- ~2B training tokens; 122,000 steps × 64 × 256 ≈ **1 pass**. Needs ~3 runs: use RESUME for runs 2 and 3.",
    "--n_embd 768 --n_head 12 --n_layer 13 --lr 6e-4 --max_iters 122000 "
    + COMMON.replace("--max_hours 10.5", "--max_hours 10")   # data prep here can take ~1 h
            .replace("--eval_iters 100", "--eval_iters 50"),  # quicker checks (still 50 x 16k tokens each)
    ["The heart is an organ that", "Dogs need to be vaccinated because"],
)


# ---------------------------------------------------------------------------
# Fine-tuning notebook: start from the trained base model, train on pet-care Q&A.
# ---------------------------------------------------------------------------
FT_ARGS = " ".join([
    "--batch_size 64 --dropout 0.1 --lr 1e-4 --warmup 50 --max_iters 700",
    "--eval_interval 50 --eval_iters 20",
    "--grad_clip 1.0 --weight_decay 0.1 --beta2 0.95 --amp",
])
PROMPTS = [
    "Question: Can dogs eat chocolate?\\nAnswer:",
    "Question: How often should I feed my kitten?\\nAnswer:",
    "Question: My cat is not eating and seems tired. What should I do?\\nAnswer:",
    "Question: How can I help a stray dog with a wound?\\nAnswer:",
]
ft_cells = [
    md("# MiniGPT: fine-tune on pet-care Q&A\n"
       "Starts from my trained 98.6M base model and teaches it to **answer questions**.\n\n"
       "**Data:** ~21,000 Q&A: Big Red Bark Chat (pet health), Pets Stack Exchange (human answers, many about cats) "
       "and a slice of Dolly-15k (general Q&A).\n\n"
       "**Settings:** Accelerator = **GPU T4**, Internet = **On**.\n\n"
       "**Input:** attach the base model's notebook output: **Add Input → Your Work → notebook49963bfc15**.\n\n"
       "**To run:** **Save Version → Save & Run All (Commit)**."),
    *[writefile(f) for f in ["tokenizer.py", "model.py", "prepare.py", "train.py", "sample.py", "make_pets_data.py"]],
    md("## 1. Check the GPU, and point to the base model"),
    code("!nvidia-smi --query-gpu=name,memory.total --format=csv\n"
         "BASE = \"/kaggle/input/notebooks/nabilanahrinsikder/notebook49963bfc15/out/general/last.pt\"   # the fully trained base model\n"
         "import os, json, torch\n"
         "print('base model found:', os.path.exists(BASE))\n"
         "json.dump(torch.load(BASE, map_location='cpu')['meta'], open('base_meta.json', 'w'))   # its tokenizer"),
    md("## 2. Build the Q&A data and turn it into token IDs (with the SAME tokenizer as the base model)"),
    code(f"!mkdir -p {DATA}/raw\n"
         f"!python -u make_pets_data.py {DATA}/raw/pets.txt --meta base_meta.json --src_dir {DATA}/raw\n"
         f"!python -u prepare.py {DATA}/raw/pets.txt {DATA}/pets --vocab_from base_meta.json"),
    md("## 3. Fine-tune\n"
       "- `--init_from` loads the trained base model instead of starting from random numbers\n"
       "- small learning rate (`1e-4`) so it keeps its English while learning the Q&A format\n"
       "- ~700 steps ≈ 3 passes over the Q&A data (about 15 minutes)"),
    code(f"!python -u train.py --data {DATA}/pets --out out/pets --init_from {{BASE}} {FT_ARGS}"),
    md("## 4. Before vs after: the same questions to the base model and the fine-tuned model"),
    code("\n".join(
        [f'print("===== BASE MODEL =====")'] +
        [f'!python sample.py {{BASE}} "{p}"' for p in PROMPTS[:2]] +
        [f'print("===== FINE-TUNED MODEL =====")'] +
        [f'!python sample.py out/pets/ckpt.pt "{p}"' for p in PROMPTS]
    )),
    md("## 5. Keep the tokenizer with the model"),
    code(f"!cp {DATA}/pets/meta.json out/pets/meta.json\n!ls -la out/pets"),
]
ft_nb = {"cells": ft_cells,
         "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                      "language_info": {"name": "python"}},
         "nbformat": 4, "nbformat_minor": 5}
(HERE / "kaggle_finetune.ipynb").write_text(json.dumps(ft_nb, indent=1), encoding="utf-8")
print("wrote kaggle_finetune.ipynb")


# ---------------------------------------------------------------------------
# RAG fine-tuning notebook: teach the pet-tuned model to answer FROM a given passage.
# ---------------------------------------------------------------------------
RAG_ARGS = " ".join([
    "--sft --batch_size 64 --dropout 0.1 --lr 1e-4 --warmup 50 --max_iters 1100",
    "--eval_interval 100 --eval_iters 20",
    "--grad_clip 1.0 --weight_decay 0.1 --beta2 0.95 --amp",
])
# Test questions worded differently from the training templates (held-out style).
RAG_TESTS = ["Can my dog eat grapes?", "Are lilies okay to have in a home with cats?", "Is chocolate harmful to dogs?",
             "A stray dog bit my hand, what do I do?", "My cat keeps shaking its head and scratching its ear",
             "How many times a day should I feed a kitten?", "Can I give my dog paracetamol for pain?",
             "My puppy has had diarrhea since yesterday", "Can I wash my dog with my own shampoo?",
             "Which phone should I buy?"]
rag_cells = [
    md("# MiniGPT: RAG fine-tune v4 (read 3 sentences, copy the one that answers)\n"
       "RAFT-style: each example has 1 correct sentence + 2 distractors (or none → \"not found\"), and the answer "
       "is always copied from the context. Loss on answers only.\n\n"
       "**Data:** pet questions from templates (17 topics) answered from our checked sources, SQuAD, BoolQ, "
       "Pets Stack Exchange.\n\n"
       "**Settings:** GPU T4, Internet On. **Input:** Add Input → Your Work → the pet fine-tune notebook."),
    code("!mkdir -p knowledge data/raw/pets data/rag"),
    *[writefile(f) for f in ["tokenizer.py", "model.py", "prepare_sft.py", "train.py", "make_pets_data.py",
                             "rag.py", "build_knowledge.py", "make_rag_data.py", "rag_chat.py", "knowledge/pet_facts.md"]],
    md("## 1. Point to the pet-tuned model (copy the path of `out/pets/ckpt.pt` from the Input panel)"),
    code("BASE = \"/kaggle/input/notebooks/nabilanahrinsikder/PUT-PET-NOTEBOOK-NAME-HERE/out/pets/ckpt.pt\"\n"
         "import os, json, torch\n"
         "print('model found:', os.path.exists(BASE))\n"
         "json.dump(torch.load(BASE, map_location='cpu')['meta'], open('base_meta.json', 'w'))"),
    md("## 2. Build the knowledge library and the training data (same tokenizer as the model)"),
    code("!python -u make_pets_data.py data/raw/pets/pets_combined.txt --meta base_meta.json --src_dir data/raw/pets\n"
         "!python -u build_knowledge.py data/rag/passages.jsonl\n"
         "!python -u make_rag_data.py data/raw/rag_train.txt --meta base_meta.json --src_dir data/raw/pets --passages data/rag/passages.jsonl\n"
         f"!python -u prepare_sft.py data/raw/rag_train.txt {DATA}/rag --vocab_from base_meta.json --block_size 256"),
    md("## 3. Fine-tune with loss on the answers only (~1,100 steps ≈ 3 passes, ~15 min)"),
    code(f"!python -u train.py --data {DATA}/rag --out out/rag --init_from {{BASE}} {RAG_ARGS}"),
    md("## 4. Test the full RAG assistant (search → read → answer → source), with new wordings"),
    code("!python rag_chat.py out/rag/ckpt.pt " + " ".join(f'"{q}"' for q in RAG_TESTS)),
    code(f"!cp {DATA}/rag/meta.json out/rag/meta.json\n!cp data/rag/passages.jsonl out/rag/\n!ls -la out/rag"),
]
(HERE / "kaggle_rag_finetune.ipynb").write_text(json.dumps(
    {"cells": rag_cells, "metadata": ft_nb["metadata"], "nbformat": 4, "nbformat_minor": 5}, indent=1), encoding="utf-8")
print("wrote kaggle_rag_finetune.ipynb")

# ---------- GRPO: reinforcement learning on top of the RAG v4 model ----------
grpo_cells = [
    md("# MiniGPT: GRPO (reinforcement learning, like DeepSeek-R1) on the RAG v4 model\n"
       "Each step: the model writes 8 answers per question, each gets reward 1 (copied the correct sentence / "
       "correct \"not found\") or 0, and answers better than their group's average become more likely. "
       "A frozen copy of v4 keeps the model close to where it started.\n\n"
       "**Settings:** GPU T4, Internet On. **Input:** Add Input → Your Work → the RAG v4 notebook "
       "(the v4 notebook), and Upload → New Dataset → `data/rag/grpo_prompts.jsonl` (the 6,000 questions)."),
    code("!mkdir -p data/rag out/grpo"),
    *[writefile(f) for f in ["tokenizer.py", "model.py", "rag.py", "rag_chat.py", "grpo.py"]],
    md("## 1. Find the RAG v4 model in the Input"),
    code("import glob, shutil\n"
         "found = glob.glob('/kaggle/input/**/out/rag/ckpt.pt', recursive=True) \\\n"
         "     or glob.glob('/kaggle/input/**/*.pt', recursive=True) or glob.glob('/kaggle/input/**/*.zip', recursive=True)\n"
         "print(found)\n"
         "INIT = found[0]\n"
         "lib = glob.glob('/kaggle/input/**/out/rag/passages.jsonl', recursive=True)\n"
         "if lib: shutil.copy(lib[0], 'data/rag/passages.jsonl')   # the library, for the final test\n"
         "q = glob.glob('/kaggle/input/**/grpo_prompts.jsonl', recursive=True)\n"
         "print('questions file:', q)\n"
         "DATA = q[0]   # upload data/rag/grpo_prompts.jsonl as a dataset if this is empty"),
    md("## 2. GRPO training (~250 steps, about 45-60 min). Watch 'eval accuracy' go up"),
    code("!python -u grpo.py --init {INIT} --data {DATA} --out out/grpo --steps 250 --max_minutes 150"),
    md("## 3. Test the full assistant with the GRPO model"),
    code("!python rag_chat.py out/grpo/ckpt.pt " + " ".join(f'"{q}"' for q in RAG_TESTS)),
]
(HERE / "kaggle_grpo.ipynb").write_text(json.dumps(
    {"cells": grpo_cells, "metadata": ft_nb["metadata"], "nbformat": 4, "nbformat_minor": 5}, indent=1), encoding="utf-8")
print("wrote kaggle_grpo.ipynb")

# ---------- Embedding model: my GPT trained to find sentences by MEANING ----------
embed_cells = [
    md("# MiniGPT: my GPT as an embedding model (meaning-based search)\n"
       "Contrastive learning: in each batch of 128 question → answer pairs, every question is pulled close to its "
       "own answer and pushed away from the other 127. Then the whole search library is turned into numbers once.\n\n"
       "**Settings:** GPU T4, Internet On. **Input:** Add Input → Your Work → the RAG v4 notebook, and the dataset "
       "with `embed_pairs.jsonl` + `passages.jsonl`."),
    code("!mkdir -p data/rag out/embed"),
    *[writefile(f) for f in ["tokenizer.py", "model.py", "rag.py", "embed.py"]],
    md("## 1. Find the starting model and the data in the Input"),
    code("import glob\n"
         "find = lambda name: glob.glob(f'/kaggle/input/**/{name}', recursive=True)\n"
         "INIT = (find('out/rag/ckpt.pt') or find('*.pt'))[0]\n"
         "PAIRS = find('embed_pairs.jsonl')[0]\n"
         "LIB = find('passages.jsonl')[0]\n"
         "print(INIT, PAIRS, LIB, sep='\\n')"),
    md("## 2. Contrastive training (2 passes over ~69k pairs, about 10-15 min). Watch the '#1' accuracy go up"),
    code("!python -u embed.py train --init {INIT} --pairs {PAIRS} --out out/embed --epochs 2"),
    md("## 3. Turn the whole search library into numbers (~67k sentences, a few minutes)"),
    code("!python -u embed.py library --model out/embed/ckpt.pt --passages {LIB}\n!ls -la out/embed"),
]
(HERE / "kaggle_embed.ipynb").write_text(json.dumps(
    {"cells": embed_cells, "metadata": ft_nb["metadata"], "nbformat": 4, "nbformat_minor": 5}, indent=1), encoding="utf-8")
print("wrote kaggle_embed.ipynb")
