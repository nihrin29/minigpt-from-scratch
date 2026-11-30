"""
Make question -> answer-sentence pairs to train my GPT as an embedding (meaning-search) model.

    python make_embed_data.py data/raw/rag_train.txt data/rag/embed_pairs.jsonl

Each pair is {"q": a question, "a": the sentence that answers it}. During training, each question is pulled
close to ITS sentence and pushed away from the other sentences in the same batch (contrastive learning).

Sources (the same open datasets as before):
  - RAG v4 training examples: pet template questions + Pets Stack Exchange -> the correct context sentence
  - SQuAD: Wikipedia question -> the sentence that contains the answer
  - Big Red Bark Chat: real owner question -> a useful sentence from the vet assistant's answer
  - Pets Stack Exchange: real owner question -> a sentence from the best answer
"""

import gzip
import json
import random
import re
import sys

from rag import split_sentences, useful

EOT = "<|endoftext|>"
NOT_FOUND = "I couldn't find"


def short(text, n=40):
    return " ".join(text.split()[:n])


def answer_sentences(answer):
    """The first few useful sentences of a forum/vet answer (same filter as the search library)."""
    return [s for s in split_sentences(" ".join(answer.split()))
            if 6 <= len(s.split()) <= 45 and useful(s) and not FRIENDLY.search(s)
            and sum(c.isascii() for c in s) > 0.97 * len(s)][:3]     # skip non-English answers


# kind words that don't carry any pet-care information
FRIENDLY = re.compile(r"(?i)\b(it sounds like|sounds like you|wonderful job|i'm glad|i am glad|so sorry|i can see|"
                      r"you're doing|it's great|it is great|i understand)\b")


def main(rag_train, out, n_squad=40000, n_dev=1000):
    rng = random.Random(1337)
    pairs = []

    # 1. RAG v4 examples (pet templates, Stack Exchange, SQuAD, BoolQ) with a real answer sentence
    for ex in open(rag_train, encoding="utf-8").read().split(EOT):
        if "\nQuestion: " not in ex or "\nAnswer: " not in ex:
            continue
        q = ex.split("\nQuestion: ")[1].split("\nAnswer: ")[0]
        a = ex.split("\nAnswer: ")[1].strip()
        if not a.startswith(NOT_FOUND):
            pairs.append({"q": short(q), "a": a, "src": "rag"})

    # 2. SQuAD: question -> the sentence holding the answer
    squad = []
    for art in json.load(open("data/raw/pets/squad_train.json", encoding="utf-8"))["data"]:
        for para in art["paragraphs"]:
            sents = split_sentences(" ".join(para["context"].split()))
            for qa in para["qas"]:
                if qa.get("is_impossible") or not qa["answers"]:
                    continue
                ans = qa["answers"][0]["text"]
                s = next((s for s in sents if ans in s and len(s.split()) <= 45), None)
                if s:
                    squad.append({"q": " ".join(qa["question"].split()), "a": s, "src": "squad"})
    rng.shuffle(squad)
    pairs += squad[:n_squad]

    # 3. Big Red Bark Chat: real owner questions -> one useful answer sentence
    for r in json.load(open("data/raw/pets/brbc_dataset.json", encoding="utf-8")):
        a = re.sub(r"\*\*(.+?)\*\*", r"\1", r.get("response") or "")
        a = re.sub(r"(?m)^#{1,6}\s*", "", a).replace("*", "")
        sents = answer_sentences(a)
        if r.get("question") and sents:
            pairs.append({"q": short(r["question"]), "a": rng.choice(sents), "src": "brbc"})

    # 4. Pets Stack Exchange: real owner questions -> one sentence of the best answer
    for line in gzip.open("data/raw/pets/pets_se.jsonl.gz", "rt", encoding="utf-8"):
        q, a = json.loads(line)
        sents = answer_sentences(a)
        if sents:
            pairs.append({"q": short(q), "a": sents[0], "src": "se"})

    # remove exact duplicates, shuffle, keep 1,000 aside to measure how well the search learned
    seen, uniq = set(), []
    for p in pairs:
        key = (p["q"], p["a"])
        if key not in seen:
            seen.add(key)
            uniq.append(p)
    rng.shuffle(uniq)
    with open(out, "w", encoding="utf-8") as f:
        for i, p in enumerate(uniq):
            p["split"] = "dev" if i < n_dev else "train"
            f.write(json.dumps(p, ensure_ascii=False) + "\n")
    from collections import Counter
    print(f"{len(uniq):,} pairs:", dict(Counter(p["src"] for p in uniq)), f"({n_dev} kept for testing)")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
