"""
Boop's brain: turns one question into one answer. The flow:

  question
    -> small talk?  ("hi", "thanks", "bye")         -> friendly reply + mood, no model needed
    -> safety check (safety.py, the checked list)    -> ❌ / ⚠️ / ✅ badge
    -> PetAssistant.ask (rag_chat.py)                -> search 3 sentences -> my GPT copies the right one
    -> mood + emergency banner + follow-up chips     -> simple rules (normal code)

The model is loaded once (the first time someone asks) and kept in memory.
If out/rag/ckpt.pt is not on the laptop yet, Boop still works in "sources only" mode:
it shows the best sentence the search found, and switches to the model as soon as the file exists.
"""

import os
import re
import threading
import time

import safety

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.environ.get("BOOP_MODEL", os.path.join(ROOT, "out", "rag", "ckpt.pt"))
PASSAGES = os.path.join(ROOT, "data", "rag", "passages.jsonl")
NOT_FOUND = "I couldn't find this in my sources. Please ask a vet."

# Words that mean "this could be an emergency" -> worried Boop + red banner with Find a vet
DANGER = ["poison", "poisoned", "poisoning", "vomit", "vomiting", "throwing up", "blood", "bleeding", "seizure",
          "seizures", "fitting", "collapsed", "collapse", "not breathing", "can't breathe", "cant breathe",
          "choking", "hit by a car", "unconscious", "won't wake", "swallowed", "overdose", "emergency", "dying"]
ATE = ["ate", "eaten", "eat some", "swallowed", "licked", "chewed", "drank", "got into"]

HELLO = ["hi", "hello", "hey", "hiya", "good morning", "good evening", "good afternoon", "yo"]
THANKS = ["thanks", "thank you", "thx", "ty", "love it", "love you", "great", "awesome", "perfect", "helpful"]
BYE = ["bye", "goodbye", "good night", "goodnight", "see you", "see ya", "later", "cya", "gotta go"]

FOLLOW_UPS = {   # topic word -> follow-up questions (shown as chips under the answer)
    "vaccin": ["How often does a {k} need vaccines?", "What vaccines does a {k} need?"],
    "worm": ["How often should I deworm my {k}?", "What are signs of worms in a {k}?"],
    "flea": ["How do I get rid of fleas?", "How often should I give flea treatment?"],
    "vomit": ["When should I take my {k} to the vet for vomiting?", "What can I feed a {k} with an upset stomach?"],
    "teeth": ["How do I brush my {k}'s teeth?", "What are signs of dental problems?"],
    "eat": ["What human foods are toxic to {k}s?", "How often should I feed my {k}?"],
    "food": ["What human foods are toxic to {k}s?", "How often should I feed my {k}?"],
    "groom": ["How often should I brush my {k}?", "How do I trim my {k}'s nails?"],
    "weight": ["How do I know if my {k} is overweight?", "How much exercise does a {k} need?"],
    "plant": ["Which plants are safe for {k}s?", "What should I do if my {k} ate a toxic plant?"],
}


OFF_TOPIC = "I'm Boop, a pet care assistant, so I can only help with questions about pets. 🐾"

# Word beginnings that show a question is about pets or their care ("vaccin" matches vaccine, vaccination...)
# The pet-word check lives in rag.py (one list for the app and the command line, including breed names)
from rag import on_topic, words  # noqa: E402

# words that only point back to something said before (they are not a topic of their own)
POINTERS = set(words("it its that this they them those these he she him her reason reasons cause causes "
                     "symptom symptoms sign signs treatment treatments risk risks else really why how long much often"))

# Follow-up questions point back to the last one: "it", "that", "the reasons", "what should I do", "why"...
FOLLOW = re.compile(r"(?i)\b(it|its|it's|that|this|they|them|those|these|he|she|him|her|"
                    r"the (reasons?|causes?|symptoms?|signs?|treatments?|cure|dose|dosage|risks?)|"
                    r"what (should|can|do) i do|how long|how much|how often|what else)\b|^\s*(why|how|and|so|really)\b")
ANIMAL = re.compile(r"(?i)\b(dogs?|pupp(y|ies)|cats?|kittens?|kitty|rabbits?|birds?|pets?)\b")


def is_followup(question, pet_name=None):
    """True for short questions that point back ("Is it serious?", "What are the reasons?") and don't name an
    animal themselves. "How much should I feed my kitten?" is a new question, not a follow-up."""
    if len(question.split()) > 10 or ANIMAL.search(question):
        return False
    if pet_name and re.search(rf"\b{re.escape(pet_name)}\b", question, re.IGNORECASE):
        return False
    # A question with its OWN topic (2+ real words like "healthy diet", "eat rice") is a new question, even if it
    # says "him" or "her": "Suggest a healthy diet for him" must not be mixed with the last question.
    # "Is it serious?" (1 word: serious) or "What should I do?" (0 words) really need the last question.
    own_words = [w for w in words(question) if w not in POINTERS]
    if len(own_words) >= 2:
        return False
    return bool(FOLLOW.search(question))      # "Which phone should I buy?" has no pointer -> stays off-topic


def has_any(text, words):
    t = " " + re.sub(r"[^a-z' ]", " ", text.lower()) + " "
    t = re.sub(r"\s+", " ", t)
    return any(f" {w} " in t for w in words)


class Boop:
    def __init__(self):
        self.bot = None           # PetAssistant (my GPT + search), loaded on first use
        self.retriever = None     # search only, used while the model file is missing
        self.lock = threading.Lock()   # one question at a time on the GPU

    # ---------- loading ----------
    def model_ready(self):
        return os.path.exists(MODEL_PATH)

    def load(self):
        if self.bot is None and self.model_ready():
            from rag_chat import PetAssistant
            self.bot = PetAssistant(MODEL_PATH, PASSAGES)
            self.retriever = self.bot.retriever
        if self.retriever is None:
            from rag import SentenceRetriever
            self.retriever = SentenceRetriever(PASSAGES)

    # ---------- small talk ----------
    def small_talk(self, q, pet_name):
        words = re.sub(r"[^a-z' ]", " ", q.lower()).split()
        if len(words) > 6:
            return None
        who = pet_name or "your pet"
        if has_any(q, BYE):
            return "Bye! Take good care of " + who + " 🐾", "sleepy"
        if has_any(q, THANKS):
            return "You're welcome! Give " + who + " a cuddle from me 💛", "winky"
        if has_any(q, HELLO):
            return f"Hi! I'm Boop. Ask me anything about {who}'s care.", "happy"
        return None

    # ---------- the main step ----------
    def answer(self, question, pet=None, skip=0, step=None, previous=None):
        """Returns everything the chat and the Developer page show for one question.
        step(label, detail): called after each real step, so the chat can show "Boop is thinking" live.
        previous: the user's last question in this chat (for follow-ups like "What are the reasons?")."""
        start = time.time()
        steps = []

        def report(label, detail=""):
            steps.append({"label": label, "detail": detail, "t": round(time.time() - start, 2)})
            if step:
                step(label, detail)

        pet_kind = pet["kind"] if pet else None
        pet_name = pet["name"] if pet else None
        result = {"question": question, "safety": None, "emergency": False, "followups": [],
                  "sources": [], "used": None, "prompt": None, "prompt_tokens": None, "new_tokens": None,
                  "model": "MiniGPT RAG v4" if self.model_ready() else "sources only (model file not found)"}

        chat = None if skip else self.small_talk(question, pet_name)
        if chat:
            result.update(text=chat[0], mood=chat[1], note="small talk", seconds=0.0)
            return result

        # 0. Conversation memory: a follow-up like "What are the reasons?" or "Is it serious?" makes no sense alone,
        #    so it is joined with the previous question in this chat before searching and asking the model:
        #    "My dog's coat seems dull, is that a sign of something? What are the reasons?"
        #    Only ONE previous question (the one the user typed), cut to 30 words: my GPT only sees 256 tokens,
        #    so a long chain of old questions would push the source sentences out of its window.
        if previous and is_followup(question, pet_name):
            previous = " ".join(previous.split()[:30])
            question = f"{previous.strip().rstrip('?.! ')}? {question}"
            report("Understood as a follow-up", f'joined with your last question: "{previous.strip()[:60]}"')

        # 1. Safety check: the verified list, independent of the model
        result["safety"] = safety.check(question, pet_kind)
        kind = safety.pet_kind_in(question, pet_kind)
        s = result["safety"]
        report("Checked the safety list", f"{s['name']}: {s['label'].lower()}" if s else "no risky foods or plants")

        # 2. The model never saw "Brian" in training, so the pet's name becomes the pet type:
        #    "Brian chewed a lily leaf" -> "my cat chewed a lily leaf" (the app remembers who Brian is, not the model)
        model_q = question
        if pet_name and pet_kind in ("cat", "dog", "rabbit"):
            model_q = re.sub(rf"\b{re.escape(pet_name)}\b", f"my {pet_kind}", question, flags=re.IGNORECASE)
            model_q = re.sub(r"\b(my|your) my\b", "my", model_q, flags=re.IGNORECASE)
            if model_q != question:
                report(f'Replaced "{pet_name}" with "my {pet_kind}"', "the model was never trained on pet names")
        # Topic guardrail: Boop only answers pet questions. "Which phone should I buy?" has no pet word,
        # no pet name and no food from the checked list -> polite "pets only" reply, the model is not asked.
        if not result["safety"] and not on_topic(model_q):
            report("Checked the topic", "not a pet question, so the model is not asked")
            result.update(text=OFF_TOPIC, mood="confused", note="off topic (no pet words)", seconds=0.0, steps=steps)
            return result

        # 3. Search + my GPT. The pet type is added to the SEARCH only, as a small hint.
        search_query = model_q if has_any(model_q, sum(safety.KIND_WORDS.values(), [])) or not pet_kind \
            else f"{model_q} {pet_kind}"
        if self.bot is None and self.model_ready():     # first question after a restart: loading takes a while
            report("Loading my GPT and the search index", "first question since the server started")
        with self.lock:
            self.load()
            # Off-topic check WITHOUT the pet hint: "Which phone should I buy?" + "cat" must not find cat facts
            raw = self.retriever.search(question, k=1)
            found = self.retriever.search(search_query, k=3 + skip)[skip:]
            total = f"{len(self.retriever.passages):,}"
            if not raw or raw[0]["score"] < 0.15:
                report(f"Searched {total} sentences", "nothing close enough was found")
                r = {"answer": NOT_FOUND, "sources": [], "used": None, "note": "nothing relevant found"}
            elif self.bot:
                report(f"Searched {total} sentences", f"found {len(found)}, best match {round(found[0]['score'] * 100)}%"
                       if found else "nothing found")
                report("Asking my GPT", "98.6M parameters, reading the 3 sentences")
                r = self.bot.ask(model_q, search_query=search_query, skip=skip)
                result.update(self.bot.last)
            else:
                report(f"Searched {total} sentences", f"found {len(found)} (model file missing, showing sources only)")
                ok = found and found[0]["score"] >= 0.15
                r = {"answer": found[0]["text"] if ok else NOT_FOUND, "sources": found,
                     "used": found[0] if ok else None,
                     "note": "sources only: showed the best search result" if ok else "nothing relevant found"}

        result["text"] = r["answer"]
        result["note"] = r["note"]
        result["sources"] = [{"text": s["text"], "title": s["title"], "source": s["source"], "url": s.get("url", ""),
                              "score": round(s["score"], 3)} for s in r["sources"]]
        if r["used"] is not None:
            result["used"] = next((i for i, s in enumerate(r["sources"]) if s["text"] == r["used"]["text"]), None)
        if r.get("also") is not None:          # second source used for the explanation or the advice
            result["also"] = next((i for i, s in enumerate(r["sources"]) if s["text"] == r["also"]["text"]), None)
        not_found = r["answer"] == NOT_FOUND or r["answer"].startswith("I couldn't find")
        if self.bot and r["sources"]:
            check = ("not in my sources" if not_found else
                     f"copied from source [{result['used'] + 1}]" if r["note"] == "model answer" and result["used"] is not None
                     else "used the best source instead")
            report("Checked the answer against the sources", check)

        # 3. Mood + emergency banner (simple rules)
        level = result["safety"]["level"] if result["safety"] else None
        danger = has_any(question, DANGER) or (level == "toxic" and has_any(question, ATE))
        result["emergency"] = danger
        if danger or level == "toxic":
            result["mood"] = "worried"
        elif not_found:
            result["mood"] = "confused"
            result["text"] = NOT_FOUND
        else:
            result["mood"] = "happy"

        # 4. Follow-up chips
        k = kind if kind in ("cat", "dog", "rabbit") else "pet"
        if result["safety"] and level == "toxic":
            result["followups"].append(f"What should I do if my {k} ate {result['safety']['match']}?")
        for word, qs in FOLLOW_UPS.items():
            if word in question.lower():
                result["followups"] += [x.format(k=k) for x in qs]
                break
        result["followups"] = [f for f in dict.fromkeys(result["followups"]) if f.lower() != question.lower()][:2]
        result["seconds"] = round(time.time() - start, 2)
        result["steps"] = steps
        return result


boop = Boop()
