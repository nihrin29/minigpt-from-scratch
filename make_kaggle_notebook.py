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
    "--batch_size 64 --dropout 0.1 --lr 1e-4 --warmup 30 --max_iters 500",
    "--eval_interval 50 --eval_iters 20",
    "--grad_clip 1.0 --weight_decay 0.1 --beta2 0.95 --amp",
])
RAG_PROMPTS = [
    "Context: Chocolate is poisonous to dogs and cats. It contains theobromine and caffeine. Even small amounts can cause vomiting, a racing heart, tremors or seizures.@@Question: Can dogs eat chocolate?@@Answer:",
    "Context: Lilies are extremely dangerous to cats. Eating a leaf, a petal, pollen or even drinking the vase water can cause kidney failure.@@Question: Are lilies safe for my cat?@@Answer:",
    "Context: If a person is bitten by a dog, wash the wound immediately with soap and running water for about 15 minutes, then go to a hospital quickly for rabies vaccination.@@Question: A stray dog bit me. What should I do?@@Answer:",
]
rag_cells = [
    md("# MiniGPT: RAG fine-tune (learn to answer from a passage)\n"
       "Starts from the **pet-tuned** model and teaches it to read a `Context:` passage and answer from it.\n\n"
       "**Data:** SQuAD (Wikipedia paragraphs), Dolly closed-QA, plus pet Q&A.\n\n"
       "**Settings:** GPU T4, Internet On. **Input:** Add Input → Your Work → the pet fine-tune notebook."),
    *[writefile(f) for f in ["tokenizer.py", "model.py", "prepare.py", "train.py", "sample.py",
                             "make_pets_data.py", "make_rag_data.py"]],
    md("## 1. Point to the pet-tuned model (copy the path of `out/pets/ckpt.pt` from the Input panel)"),
    code("BASE = \"/kaggle/input/notebooks/nabilanahrinsikder/PUT-PET-NOTEBOOK-NAME-HERE/out/pets/ckpt.pt\"\n"
         "import os, json, torch\n"
         "print('model found:', os.path.exists(BASE))\n"
         "json.dump(torch.load(BASE, map_location='cpu')['meta'], open('base_meta.json', 'w'))"),
    md("## 2. Build the data (same tokenizer as the model)"),
    code(f"!mkdir -p {DATA}/raw\n"
         f"!python -u make_pets_data.py {DATA}/raw/pets_combined.txt --meta base_meta.json --src_dir {DATA}/raw\n"
         f"!python -u make_rag_data.py {DATA}/raw/rag_train.txt --meta base_meta.json --src_dir {DATA}/raw --pets_file {DATA}/raw/pets_combined.txt\n"
         f"!python -u prepare.py {DATA}/raw/rag_train.txt {DATA}/rag --vocab_from base_meta.json"),
    md("## 3. Fine-tune (~500 steps, ~10 min)"),
    code(f"!python -u train.py --data {DATA}/rag --out out/rag --init_from {{BASE}} {RAG_ARGS}"),
    md("## 4. Test: does it answer from the passage?"),
    code("\n".join([f'!python sample.py out/rag/ckpt.pt "{p}"'.replace("@@", "\\n") for p in RAG_PROMPTS])),
    code(f"!cp {DATA}/rag/meta.json out/rag/meta.json\n!ls -la out/rag"),
]
(HERE / "kaggle_rag_finetune.ipynb").write_text(json.dumps(
    {"cells": rag_cells, "metadata": ft_nb["metadata"], "nbformat": 4, "nbformat_minor": 5}, indent=1), encoding="utf-8")
print("wrote kaggle_rag_finetune.ipynb")
