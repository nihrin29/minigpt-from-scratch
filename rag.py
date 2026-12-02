"""
The RAG retriever: finds the passages in the library that best match a question.
Written from scratch with TF-IDF (no search library).

    python rag.py "Can dogs eat chocolate?"

TF-IDF in one sentence: a word counts more if it appears often in a passage (TF)
but rarely across the whole library (IDF), so "chocolate" matters much more than "the".
"""

import json
import math
import os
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

    def word_scores(self, question):
        """WORD match: TF-IDF cosine similarity between the question and each passage that shares a word with it."""
        q = Counter(words(question))
        qvec = {w: (1 + math.log(tf)) * self.idf[w] for w, tf in q.items() if w in self.idf}
        norm = math.sqrt(sum(v * v for v in qvec.values())) or 1.0
        scores = defaultdict(float)
        for w, qv in qvec.items():
            for i, pv in self.index[w]:
                scores[i] += (qv / norm) * pv
        # sentences that contain MORE of the question's words are better: score x (0.5 + 0.5 x share of words found)
        qwords = set(qvec)
        for i in scores:
            have = qwords & set(words(self.passages[i].get("match", self.passages[i]["text"])))
            scores[i] *= 0.5 + 0.5 * len(have) / max(1, len(qwords))
        for i in scores:      # very short sentences get unfairly high cosine scores, so lower them a bit
            if len(self.passages[i]["text"].split()) < 8:
                scores[i] *= 0.75
        return scores

    def adjust(self, question, scores, prefer_articles=True):
        """Rules on top of any score: trusted sources first, and the right animal."""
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
        # Question type: similarity alone doesn't know WHAT KIND of answer is wanted.
        #   "why / what causes / is it serious"  -> sentences that EXPLAIN causes or meaning go up,
        #                                           bare "see a vet" sentences go down
        #   "what should I do / how do I"        -> ADVICE sentences go up
        asks_why, asks_do = bool(WHY_Q.search(question)), bool(DO_Q.search(question))
        if asks_why or asks_do:
            for i in scores:
                t = self.passages[i]["text"]
                if asks_why and EXPLAIN.search(t):
                    scores[i] *= 1.3
                elif asks_why and vet_only(t):
                    scores[i] *= 0.8
                if asks_do and ADVICE.search(t):
                    scores[i] *= 1.3
        return scores

    def top(self, scores, k):
        best, seen = [], set()
        for i in sorted(scores, key=scores.get, reverse=True):   # skip exact duplicate sentences
            t = self.passages[i]["text"]
            if t not in seen:
                seen.add(t)
                best.append(i)
            if len(best) == k:
                break
        return [dict(self.passages[i], score=round(float(scores[i]), 3)) for i in best]

    def search(self, question, k=3, prefer_articles=True):
        """Return the k best passages for the question (word match + source and animal rules)."""
        return self.top(self.adjust(question, self.word_scores(question), prefer_articles), k)


# What kind of answer does the question want? (used by Retriever.adjust and rag_chat's answer building)
WHY_Q = re.compile(r"(?i)\b(why|what causes?|what is causing|what could cause|reasons?|cause of|what does (it|this|that) mean|"
                   r"is (it|this|that) (a sign|serious|normal|bad|dangerous|an emergency)|sign of|what is wrong)\b")
DO_Q = re.compile(r"(?i)\b(what (should|can|do) i do|how (do|can|should) i|how to|what to do|treat|treatment|cure|remedy|"
                  r"help (him|her|it|my)|get rid of|stop (him|her|it|my)|prevent)\b")
# Sentences that explain a cause or what something means
EXPLAIN = re.compile(r"(?i)\b(can be a sign|is a sign|signs? of|sign that|can mean|may mean|could mean|caused by|"
                     r"can be caused|because|due to|happens when|result of|can lead to|leads? to|may have|could have|"
                     r"might have|life-threatening|emergency|damages?|poisonous|toxic|dangerous)\b")
# Sentences that give advice (something to do)
ADVICE = re.compile(r"(?i)\b(see a vet|go to a vet|call a vet|contact a vet|take (it|him|her|your)|give|keep|feed|wash|"
                    r"clean|brush|remove|avoid|never|do not|don't|make sure|check|offer|move|rinse|stop|wipe|let)\b")


def vet_only(s):
    """A short sentence that only says to see a vet, without explaining anything."""
    return len(s.split()) < 22 and bool(re.search(r"(?i)\bvet\b", s)) and not EXPLAIN.search(s)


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
    # short intro sentences that only announce a list: "A dull coat can happen for several different reasons."
    intro = len(s.split()) < 16 and INTRO.search(s)
    return not s.rstrip().endswith("?") and not FILLER.search(s) and not emoji and not list_header and not intro


INTRO = re.compile(r"(?i)\b(several|many|a few|various|a number of|multiple|lots of)\s+(different\s+|possible\s+|common\s+)?"
                   r"(reasons|causes|factors|things|explanations|possibilities)\b")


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
             "lilies", "plant", "shampoo", "chocolate", "grape", "garlic", "onion", "milk",
             # from the app's list
             "rabbit", "hamster", "play", "walk", "train", "fat", "thin", "sleep", "medic", "safe", "flower", "catnip",
             # food, health and care words
             "diet", "nutri", "health", "vitamin", "supplement", "meal", "snack", "protein", "calcium", "care",
             "groom", "vaccin", "allerg", "symptom", "disease", "infect", "virus", "parasite",
             # body words owners use
             "belly", "tummy", "stomach", "hip", "leg", "hind", "nose", "mouth", "tongue", "nail", "tooth", "teeth",
             # dog and cat breeds (owners often write the breed instead of "dog" or "cat")
             "chihuahua", "lab", "retriever", "shepherd", "husky", "pug", "poodle", "terrier", "beagle", "bulldog",
             "boxer", "rottweiler", "doberman", "dachshund", "doxie", "pomeranian", "shih", "tzu", "corgi", "collie",
             "spaniel", "maltese", "yorkie", "pitbull", "heeler", "schnauzer", "mastiff", "greyhound", "cockalier",
             "persian", "siamese", "maine", "coon", "bengal", "ragdoll", "tabby", "deshi")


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
        # The fact sheet is read straight from knowledge/pet_facts.md (if it's there), so a new fact line only
        # needs a restart, not a rebuild of the whole library.
        facts_file = os.path.join(os.path.dirname(os.path.abspath(__file__)), "knowledge", "pet_facts.md")
        lines = [json.loads(line) for line in open(path, encoding="utf-8")]
        if os.path.exists(facts_file):
            from build_knowledge import fact_sheet
            lines = [p for p in lines if "fact sheet" not in p["source"]] + fact_sheet(facts_file)
        for p in lines:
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


def clean_for_meaning(question):
    """
    Query cleaning for the MEANING search only (the word search still sees everything):
    ages, weights, numbers and names (capitalised words inside the sentence, like "Lily" or "Boston")
    pull the meaning search toward sentences about ages or flowers instead of the actual problem.
    "My Boston terrier Lily ate two grapes" -> "My terrier ate two grapes"
    """
    q = re.sub(r"(?i)\b\d+(\.\d+)?\s*(-|to)?\s*\d*\s*(years?|yrs?|months?|mos?|weeks?|wks?|days?|hours?|hrs?|"
               r"minutes?|mins?|lbs?|pounds?|kg|oz)\b(\s+old)?", " ", question)
    q = re.sub(r"(?i)\b(half|one|two|three|four|five|six|seven|eight|nine|ten|twelve)[ -](year|month|week)s?[ -]old\b", " ", q)
    q = re.sub(r"\b\d+(\.\d+)?\b", " ", q)
    words_ = q.split()
    keep = [w for i, w in enumerate(words_)                      # a capital at a sentence start is not a name
            if i == 0 or not w[:1].isupper() or words_[i - 1][-1:] in ".!?" or w in ("I", "I'm", "I've")]
    q = " ".join(keep)
    return q if len(q.split()) >= 2 else question


class HybridRetriever(SentenceRetriever):
    """
    WORDS + MEANING search, like real search engines.
      - word score:    TF-IDF (above), great for exact names like garlic, xylitol, permethrin
      - meaning score: my GPT trained as an embedding model (embed.py), great when the owner uses other words
                       ("fell from the 5th floor" ~ "injured in falls from balconies")
    Combined score = word score + MEANING_WEIGHT x (meaning similarity above the "unrelated" level),
    then the same rules as before (trusted sources first, right animal).
    """
    MEANING_WEIGHT = 0.6    # tuned on a checklist of 26 questions: words only 17/26, words + meaning 24/26
    UNRELATED = 0.3          # typical similarity of two unrelated sentences: below this, meaning adds nothing

    def __init__(self, path="data/rag/passages.jsonl", model=None, device=None):
        import torch
        from embed import embed_texts, load_gpt
        super().__init__(path)
        model = model or EMBED_MODEL
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.embed_model, self.embed_tok, _ = load_gpt(model, self.device)
        self.embed_texts = embed_texts
        # the library's meaning-numbers were made once on Kaggle (embed.py library); match them by sentence text
        lib = torch.load(os.path.join(os.path.dirname(model), "library.pt"), map_location="cpu")
        row = {t: i for i, t in enumerate(lib["texts"])}
        texts = [p["text"] for p in self.passages]
        missing = list(dict.fromkeys(t for t in texts if t not in row))   # e.g. fact lines added after Kaggle
        if missing:                                            # embed them once and save, so next start is fast
            extra = embed_texts(self.embed_model, self.embed_tok, missing, self.device)
            for t in missing:
                row[t] = len(lib["texts"])
                lib["texts"].append(t)
            lib["vectors"] = torch.cat([lib["vectors"], extra.half()])
            torch.save(lib, os.path.join(os.path.dirname(model), "library.pt"))
        self.vectors = torch.stack([lib["vectors"][row[t]].float() for t in texts])

    def meaning_scores(self, question):
        q = self.embed_texts(self.embed_model, self.embed_tok, [clean_for_meaning(question)], self.device)[0]
        return self.vectors @ q                                # cosine similarity with every library sentence

    def search(self, question, k=3, prefer_articles=True):
        word = self.word_scores(question)
        meaning = self.meaning_scores(question)
        candidates = set(word) | set(meaning.topk(100).indices.tolist())   # word matches + the 100 closest in meaning
        scores = {i: word.get(i, 0.0) + self.MEANING_WEIGHT * max(0.0, float(meaning[i]) - self.UNRELATED)
                  for i in candidates}
        return self.top(self.adjust(question, scores, prefer_articles), k)


EMBED_MODEL = os.path.join(os.path.dirname(os.path.abspath(__file__)), "out", "embed", "ckpt.pt")


def make_retriever(path="data/rag/passages.jsonl", model=EMBED_MODEL):
    """Words + meaning if the embedding model is there, otherwise words only (the app still works without it)."""
    if os.path.exists(model) and os.path.exists(os.path.join(os.path.dirname(model), "library.pt")):
        return HybridRetriever(path, model)
    return SentenceRetriever(path)


if __name__ == "__main__":
    r = Retriever()
    for p in r.search(" ".join(sys.argv[1:]) or "Can dogs eat chocolate?"):
        print(f"[{p['score']}] {p['source']} | {p['title']}\n   {p['text'][:220]}\n")
