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
           "me him them us any some much many more most keep keeps get gets make okay ok know knowing come comes coming out".split())


def stem(w):
    """Simple stemming so word forms match: puppies->puppy, grapes->grap, grape->grap, biting->bit, kittens->kitten."""
    if w.endswith("ies") and len(w) > 4:
        w = w[:-3] + "y"
    elif w.endswith("s") and not w.endswith("ss") and len(w) > 3:
        w = w[:-1]
    if w.endswith("ing") and len(w) > 5:
        w = w[:-3]
    elif w.endswith("ed") and len(w) > 4:
        w = w[:-2]
    if w.endswith("e") and len(w) > 3:
        w = w[:-1]
    return w


SAME = {"bitten": "bite", "bit": "bite", "diarrhoea": "diarrhea", "faeces": "feces", "fed": "feed", "feeding": "feed", "meal": "feed", "meals": "feed",
         "pee": "urine", "pees": "urine", "peeing": "urine", "urinate": "urine", "urinating": "urine", "urination": "urine",
         "losing": "loss", "lose": "loss", "lost": "loss", "throwing": "vomit", "puke": "vomit", "puking": "vomit",
         "vaccinated": "vaccine", "vaccinate": "vaccine", "vaccination": "vaccine", "vaccines": "vaccine",
         "neutered": "neuter", "neutering": "neuter", "spay": "neuter", "spayed": "neuter", "spaying": "neuter",
         "moldy": "mouldy", "mold": "mould", "molds": "mould", "salty": "salt", "salted": "salt", "ate": "eat", "eaten": "eat", "eats": "eat", "poop": "feces", "stool": "feces",
         "tummy": "belly", "stomach": "belly", "abdomen": "belly",
         "colour": "color", "behaviour": "behavior", "anaemia": "anemia", "oesophagus": "esophagus"}


def words(text):
    """Lower-case, stemmed words without punctuation and common filler words (UK/US spellings unified)."""
    return [stem(SAME.get(w, w)) for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in STOP and len(w) > 1]


class Retriever:
    def __init__(self, path="data/rag/passages.jsonl"):
        self.passages = [json.loads(line) for line in open(path, encoding="utf-8")]
        # "match" (if present) is the text used for searching; "text" is what gets shown and given to the model
        counts = [Counter(words(p.get("match", p["text"]))) for p in self.passages]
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
        if prefer_articles:   # trust checked sources more: fact sheet > WHO/FDA/EPA > Wikipedia > forum
            weights = {"fact sheet": 1.8, "WHO": 1.3, "FDA": 1.3, "EPA": 1.3, "Wikipedia": 1.0,
                       "Big Red Bark": 0.8, "Stack Exchange": 0.75}
            for i in scores:
                src = self.passages[i]["source"]
                scores[i] *= next((w for k, w in weights.items() if k in src), 0.9)
        # Right animal: if the question is about a cat, push down sentences only about dogs (and the other way round)
        asks_cat, asks_dog = bool(CAT.search(question)), bool(DOG.search(question))
        if asks_cat != asks_dog:
            for i in scores:
                t = self.passages[i]["text"]
                if (asks_cat and DOG.search(t) and not CAT.search(t)) or (asks_dog and CAT.search(t) and not DOG.search(t)):
                    scores[i] *= 0.5
        # sentences that contain MORE of the question's words are better: score x (0.5 + 0.5 x share of words found)
        qwords = set(qvec)
        for i in scores:
            have = qwords & set(words(self.passages[i].get("match", self.passages[i]["text"])))
            scores[i] *= 0.5 + 0.5 * len(have) / max(1, len(qwords))
        for i in scores:      # very short sentences get unfairly high cosine scores, so lower them a bit
            if len(self.passages[i]["text"].split()) < 8:
                scores[i] *= 0.75
        best, seen = [], set()
        for i in sorted(scores, key=scores.get, reverse=True):   # skip exact duplicate sentences
            t = self.passages[i]["text"]
            if t not in seen:
                seen.add(t)
                best.append(i)
            if len(best) == k:
                break
        return [dict(self.passages[i], score=round(scores[i], 3)) for i in best]


def split_sentences(text):
    """Split a passage into sentences (drops the 'Title:' prefix and very short bits)."""
    text = re.sub(r"^[^:]{1,80}:\s", "", text)
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if len(s.split()) >= 5]


FILLER = re.compile(r"(?i)\b(i understand|let me|based on your|great question|i'd be happy|i would be happy|hello|hi there|"
                    r"i'm sorry|i am sorry|your previous|feel free|i hope this|i need to be honest|good question|thank you|thanks for|reaching out|it looks like|on your mind|great that you|be worrying|worrying for|i can provide|happy to provide|helpful information|several reasons|concerning situation|definitely concerning|very concerned|helpful to know|since your dog has|several reasons|i can help|many different reasons|many possible causes|some information)\b")


def useful(s):
    """Drop chat filler and questions from Q&A answers; keep sentences that state a fact or advice."""
    emoji = re.search("[🌀-🫿☀-➿]", s)   # chat headings with emoji
    list_header = re.search(r"(:|\d+\.)\s*$", s.rstrip()) or re.search(r"(?i)here.?s what|here is what|include:", s)
    return not s.rstrip().endswith("?") and not FILLER.search(s) and not emoji and not list_header


DOG = re.compile(r"(?i)\b(dogs?|pupp(y|ies)|canines?)\b")
CAT = re.compile(r"(?i)\b(cats?|kittens?|felines?)\b")


# Words (word starts) that show a question is about pets. No pet word -> not our topic ("What is the capital of France?").
PET_TOPIC = ("pet", "cat", "kitten", "kitty", "dog", "pupp", "pup", "rabbit", "bunn", "bird", "parrot", "hamster",
             "guinea", "fish", "turtle", "tortoise", "horse", "cow", "goat", "animal", "vet", "paw", "fur", "tail",
             "whisker", "litter", "leash", "collar", "harness", "kennel", "cage", "crate", "flea", "tick", "worm",
             "deworm", "parasite", "vaccin", "rabies", "neuter", "spay", "steril", "groom", "nail", "claw",
             "bark", "meow", "purr", "hiss", "growl", "scratch", "bite", "biting", "bit", "chew", "lick", "food", "feed",
             "eat", "ate", "drink", "treat", "kibble", "toy", "potty", "vomit", "throw", "diarr", "poop", "stool",
             "pee", "urin", "sick", "fever", "limp", "itch", "skin", "ear", "eye", "teeth", "tooth", "gum", "weight",
             "breath", "cough", "sneez", "pregnan", "stray", "adopt", "breed", "bath", "shed", "hair", "toxic",
             "poison", "medicine", "pill", "dose", "injur", "wound", "blood", "bleed", "seizure", "hairball", "lily",
             "lilies", "plant", "shampoo", "chocolate", "grape", "garlic", "onion", "milk")


def on_topic(text):
    """True if the question contains at least one pet-related word."""
    return any(w.startswith(p) for w in re.findall(r"[a-z]+", text.lower()) for p in PET_TOPIC)


class SentenceRetriever(Retriever):
    """
    Same TF-IDF search, but over single SENTENCES instead of whole passages.
    Short results fit in the model's 256-token window (3 sentences ≈ 60–100 words),
    and this is exactly what the RAG fine-tune data (make_rag_data.py) trains the model on.
    """

    def __init__(self, path="data/rag/passages.jsonl", include_forum=True):
        import tempfile
        rows = []
        for line in open(path, encoding="utf-8"):
            p = json.loads(line)
            is_qa = p["text"].startswith("Question:")
            if not include_forum and is_qa:
                continue
            if is_qa:
                # Q&A (Big Red Bark, Stack Exchange): use the first 4 answer sentences. Each one is SEARCHED
                # together with its question ("match"), but only the sentence itself is shown/given to the model.
                q, _, a = p["text"][len("Question:"):].partition(" Answer: ")
                for s in [s for s in split_sentences(a) if 6 <= len(s.split()) <= 45 and useful(s)][:4]:
                    rows.append(json.dumps({"text": s, "match": f"{q} {s}", "title": p["title"],
                                            "source": p["source"], "url": p["url"]}))
                continue
            # fact-sheet lines are already short facts: keep each line whole (splitting loses meaning)
            units = [re.sub(r"^[^:]{1,80}:\s", "", p["text"])] if "fact sheet" in p["source"] else split_sentences(p["text"])
            for s in units:
                if len(s.split()) <= 45:
                    rows.append(json.dumps({"text": s, "title": p["title"], "source": p["source"], "url": p["url"]}))
        tmp = tempfile.NamedTemporaryFile("w", suffix=".jsonl", delete=False, encoding="utf-8")
        tmp.write("\n".join(rows))
        tmp.close()
        super().__init__(tmp.name)


if __name__ == "__main__":
    r = Retriever()
    for p in r.search(" ".join(sys.argv[1:]) or "Can dogs eat chocolate?"):
        print(f"[{p['score']}] {p['source']} | {p['title']}\n   {p['text'][:220]}\n")
