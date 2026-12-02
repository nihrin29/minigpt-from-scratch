"""
Ask MiniGPT a pet-care question with RAG (the core of the app).

    python rag_chat.py out/rag/ckpt.pt "Can my dog eat grapes?"

Steps:
  1. SEARCH: rag.make_retriever finds the 3 best sentences in our checked sources (words + meaning)
  2. READ:   the model gets "Context: [1] .. [2] .. [3] ..\nQuestion: ..\nAnswer:" (the same format it was trained on)
  3. ANSWER: greedy decoding (no randomness), so it copies the right sentence
  4. SAFETY NET: if the search found nothing relevant, or the answer is not from the sources,
     we fall back to "not found" / the best sentence. The source is always shown.
"""

import re
import sys

import torch

from model import GPTLanguageModel
from rag import ADVICE, CAT, DO_Q, DOG, EXPLAIN, make_retriever, on_topic, vet_only, words
from tokenizer import Tok

NOT_FOUND = "I couldn't find this in my sources. Please ask a vet."
MIN_SCORE = 0.15          # below this, the search didn't really find anything related


class PetAssistant:
    def __init__(self, ckpt_path, passages="data/rag/passages.jsonl"):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        ckpt = torch.load(ckpt_path, map_location=self.device)
        self.tok = Tok(ckpt["meta"])
        self.model = GPTLanguageModel(**ckpt["config"]).to(self.device).eval()
        self.model.load_state_dict(ckpt["model"])
        self.retriever = make_retriever(passages)   # words + meaning if the embedding model is there

    def ask(self, question, k=3, search_query=None, skip=0):
        """search_query: what to search for (the app adds the pet type, e.g. "... cat"); default = the question.
        skip: leave out the best N search results (the app's "show another source" button)."""
        r = self.pick(question, k, search_query, skip)
        r["question"] = question
        return self.complete(r)

    def complete(self, r):
        """
        A fuller answer from the sources: an owner should understand WHY, not only hear "see a vet".
          - if the chosen sentence doesn't explain anything (e.g. only "see a vet"), put an EXPLAINING
            sentence from the other sources in front of it
          - if it explains but gives no advice, add an ADVICE sentence after it
        At most 2 sentences, both copied from the sources (nothing is made up), and both are cited.
        """
        main, found = r.get("used"), r.get("sources", [])
        if main is None or len(found) < 2:
            return r
        if r["note"] == "model answer":       # my GPT chose the sentence: show that sentence in full
            r["answer"] = main["text"]
        # the extra sentence must be about the SAME thing (share at least two real topic words with the chosen one, not just
        # "dog"/"cat"/"vet"), and come from a checked source (fact sheet, WHO/FDA/EPA, Wikipedia), not a forum
        generic = set(words("dog dogs cat cats pet pets puppy kitten vet vets"))
        topic = set(words(main["text"])) - generic
        others = [f for f in found if f["text"] != main["text"] and f["score"] >= max(MIN_SCORE, 0.4 * main["score"])
                  and len(topic & (set(words(f["text"])) - generic)) >= 2
                  and not any(forum in f["source"] for forum in ("Big Red Bark", "Stack Exchange"))]
        # and about the right animal: a cat question must not get an extra sentence that is only about dogs
        q = r.get("question", "")
        asks_cat, asks_dog = bool(CAT.search(q)), bool(DOG.search(q))
        if asks_cat != asks_dog:
            wrong, right = (DOG, CAT) if asks_cat else (CAT, DOG)
            others = [f for f in others if not (wrong.search(f["text"]) and not right.search(f["text"]))]
        extra, before = None, False
        asks_do = bool(DO_Q.search(r.get("question", "")))
        if asks_do and not re.search(r"(?i)\bvet\b", main["text"]):
            # "What should I do?" but the chosen sentence never says when to get help -> add the vet/action sentence
            extra = next((f for f in others if re.search(r"(?i)\bvet\b", f["text"])), None)
        elif not EXPLAIN.search(main["text"]):
            extra = next((f for f in others if EXPLAIN.search(f["text"]) and not vet_only(f["text"])), None)
            before = True
        elif not ADVICE.search(main["text"]):
            extra = next((f for f in others if ADVICE.search(f["text"])), None)
        if extra:
            r["answer"] = f"{extra['text']} {r['answer']}" if before else f"{r['answer']} {extra['text']}"
            r["also"] = extra
            r["note"] += " + explanation" if before else " + advice"
        return r

    def pick(self, question, k=3, search_query=None, skip=0):
        """Search, then my GPT picks the sentence that answers (with the safety net and safety rule)."""
        self.last = {}
        if not on_topic(question):           # not a pet question: don't search, don't guess
            return {"answer": NOT_FOUND, "sources": [], "used": None, "note": "not a pet question"}
        found = self.retriever.search(search_query or question, k=k + skip)[skip:]
        if not found or found[0]["score"] < MIN_SCORE:
            return {"answer": NOT_FOUND, "sources": found, "used": None, "note": "nothing relevant found"}

        context = "\n".join(f"[{i + 1}] {f['text']}" for i, f in enumerate(found))
        prompt = f"Context: {context}\nQuestion: {question}\nAnswer:"
        ids = torch.tensor([self.tok.encode(prompt)], dtype=torch.long, device=self.device)
        self.last = {"prompt": prompt, "prompt_tokens": ids.shape[1]}   # kept for the app's Developer page
        out = self.model.generate(ids, max_new_tokens=80, temperature=0, stop_id=self.tok.eot_id)[0].tolist()
        self.last["new_tokens"] = len(out) - ids.shape[1]
        answer = self.tok.decode(out[ids.shape[1]:]).replace("<|endoftext|>", "").strip()
        answer = answer.split("\n")[0].strip()           # one answer only: stop at a new line
        if not answer or "Question:" in answer or "Answer:" in answer or answer.rstrip("?") in question:
            return {"answer": found[0]["text"], "sources": found, "used": found[0],
                    "note": "safety net: model repeated the question, showed top source"}

        if answer.startswith("I couldn't find"):
            return {"answer": NOT_FOUND, "sources": found, "used": None, "note": "model said not found"}
        # Which sentence did it copy? Pick the source sentence that shares the most words with the answer.
        aw = set(words(answer))
        overlaps = [len(aw & set(words(f["text"]))) / max(1, len(aw)) for f in found]
        best = max(range(len(found)), key=lambda i: overlaps[i])
        if overlaps[best] < 0.8 or len(aw) < 3:   # not really copied from the sources -> use the best search result
            return {"answer": found[0]["text"], "sources": found, "used": found[0], "note": "safety net: showed top source"}
        # Safety rule: if the search's clear winner is a line from our own checked fact sheet but the model copied
        # a weaker sentence, show the fact sheet line instead (the model sometimes picks [2] or [3] by mistake).
        top = found[0]
        if best != 0 and "fact sheet" in top["source"] and top["score"] >= 1.2 * found[best]["score"]:
            return {"answer": top["text"], "sources": found, "used": top, "note": "safety rule: trusted fact sheet line"}
        return {"answer": answer, "sources": found, "used": found[best], "note": "model answer"}


if __name__ == "__main__":
    bot = PetAssistant(sys.argv[1])
    for q in sys.argv[2:]:
        r = bot.ask(q)
        print(f"Q: {q}\nA: {r['answer']}")
        if r["used"]:
            print(f"   Source: {r['used']['source']} | {r['used']['title']}")
        print(f"   ({r['note']})\n")
