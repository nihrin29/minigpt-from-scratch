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

import sys

import torch

from model import GPTLanguageModel
from rag import make_retriever, on_topic, words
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
