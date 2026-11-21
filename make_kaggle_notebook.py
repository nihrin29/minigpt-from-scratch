"""
Builds the Kaggle notebooks from the project's code files, so Kaggle runs exactly the same code.

    python make_kaggle_notebook.py

Makes:
    kaggle_tinystories.ipynb  - 52M model on TinyStories (simple stories)
    kaggle_general.ipynb      - 55M model on FineWeb-Edu + Wikipedia (general English)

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
