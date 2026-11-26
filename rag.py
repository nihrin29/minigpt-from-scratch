"""
The RAG retriever: finds the passages in the library that best match a question.
Written from scratch with TF-IDF (no search library).

    python rag.py "Can dogs eat chocolate?"

TF-IDF in one sentence: a word counts more if it appears often in a passage (TF)
but rarely across the whole library (IDF), so "chocolate" matters much more than "the".
"""

import json
import math
import re
import sys
from collections import Counter, defaultdict

STOP = set("a an the and or of to in on for is are was were be been it its this that these those with as at by "
           "from my your our their his her i you we they he she do does did can could should would will how what "
           "why when which who whom if not no so but about into than then there here have has had just also very "
           "me him them us any some much many more most".split())


def stem(w):
    """Very simple stemming: 'bites', 'bitten', 'biting' -> 'bit', so different word forms still match."""
    for end in ("ings", "ing", "ies", "ied", "es", "ed", "en", "s", "e"):
        if w.endswith(end) and len(w) - len(end) >= 3:
            return w[: -len(end)]
    return w


def words(text):
    """Lower-case, stemmed words without punctuation and common filler words."""
    return [stem(w) for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in STOP and len(w) > 1]


class Retriever:
    def __init__(self, path="data/rag/passages.jsonl"):
        self.passages = [json.loads(line) for line in open(path, encoding="utf-8")]
        counts = [Counter(words(p["text"])) for p in self.passages]
        n = len(self.passages)
        df = Counter(w for c in counts for w in c)                                # in how many passages each word appears
        self.idf = {w: math.log((n + 1) / (d + 1)) + 1 for w, d in df.items()}   # rare words get a bigger weight
        self.index = defaultdict(list)                                           # word -> [(passage number, weight)]
        for i, c in enumerate(counts):
            vec = {w: (1 + math.log(tf)) * self.idf[w] for w, tf in c.items()}
            norm = math.sqrt(sum(v * v for v in vec.values())) or 1.0
            for w, v in vec.items():
                self.index[w].append((i, v / norm))

    def search(self, question, k=3, prefer_articles=True):
        """Return the k best passages for the question (cosine similarity of TF-IDF vectors)."""
        q = Counter(words(question))
        qvec = {w: (1 + math.log(tf)) * self.idf[w] for w, tf in q.items() if w in self.idf}
        norm = math.sqrt(sum(v * v for v in qvec.values())) or 1.0
        scores = defaultdict(float)
        for w, qv in qvec.items():
            for i, pv in self.index[w]:
                scores[i] += (qv / norm) * pv
        if prefer_articles:   # small boost for checked facts and articles over forum answers
            for i in scores:
                if "Stack Exchange" not in self.passages[i]["source"]:
                    scores[i] *= 1.15
        best = sorted(scores, key=scores.get, reverse=True)[:k]
        return [dict(self.passages[i], score=round(scores[i], 3)) for i in best]


if __name__ == "__main__":
    r = Retriever()
    for p in r.search(" ".join(sys.argv[1:]) or "Can dogs eat chocolate?"):
        print(f"[{p['score']}] {p['source']} | {p['title']}\n   {p['text'][:220]}\n")
