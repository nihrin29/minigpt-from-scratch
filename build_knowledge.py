"""
Build the RAG "library": short passages of trusted pet-care text, each with its source.

    python build_knowledge.py data/rag/passages.jsonl

Sources (all open licence or public domain):
  - Wikipedia articles (CC BY-SA)
  - FDA, EPA, CDC pages (US government, public domain; source credited)
  - WHO rabies fact sheet (CC BY-NC-SA 3.0 IGO, non-commercial use)
  - Pets Stack Exchange questions with their best human answer (CC BY-SA)
  - knowledge/pet_facts.md: our own short fact sheet

Each line of the output is one passage:
  {"text": "...", "title": "Lilium", "source": "Wikipedia", "url": "https://..."}
"""

import gzip
import html
import json
import os
import re
import sys
import urllib.parse
import urllib.request

UA = {"User-Agent": "MiniGPT-student-project/0.1"}
WORDS_PER_PASSAGE = 120

WIKIPEDIA = [
    "Theobromine poisoning", "Grape toxicity in dogs", "Xylitol", "Lilium", "List of poisonous plants",
    "Dog food", "Cat food", "Dog health", "Cat health", "Deworming", "Dirofilaria immitis", "Flea", "Tick",
    "Toxocara canis", "Canine parvovirus", "Rabies", "Neutering", "Feral cat", "Free-ranging dog",
    "Trap–neuter–return", "Raw feeding", "Obesity in pets", "Allium", "Ethylene glycol poisoning",
    "Permethrin", "Dog grooming", "Cat behavior", "Dog behavior", "Canine distemper",
    "Carnivore protoparvovirus 1", "Feline immunodeficiency virus", "Dermatophytosis", "Pet food",
    "Persin", "Macadamia", "Sago palm",
    # common health problems owners ask about
    "Feline lower urinary tract disease", "Feline idiopathic cystitis", "Bladder stone (animal)", "Diabetes in cats",
    "Diabetes in dogs", "Feline hyperthyroidism", "Kennel cough", "Feline calicivirus", "Feline viral rhinotracheitis",
    "Gastric dilatation volvulus", "Leptospirosis", "Mange", "Otodectes cynotis", "Giardiasis", "Dipylidium caninum",
    "Ctenocephalides felis", "Toxoplasmosis", "Hairball", "Canine hip dysplasia", "Periodontal disease",
    "Feline infectious peritonitis", "Feline leukemia virus", "Heartworm", "Canine coronavirus", "Pyometra",
    "Separation anxiety disorder", "Cat litter", "Puppy", "Kitten", "Cat", "Dog",
]
WEB_PAGES = [
    ("FDA", "Potentially Dangerous Items for Your Pet",
     "https://www.fda.gov/animal-veterinary/animal-health-literacy/potentially-dangerous-items-your-pet"),
    ("EPA", "Controlling Fleas and Ticks on Your Pet", "https://www.epa.gov/pets/controlling-fleas-and-ticks-your-pet"),
    ("EPA", "EPA's Regulation of Flea and Tick Products", "https://www.epa.gov/pets/epas-regulation-flea-and-tick-products"),
    ("CDC", "Healthy Pets", "https://www.cdc.gov/healthy-pets/index.html"),
    ("CDC", "Healthy Pets: Dogs", "https://www.cdc.gov/healthy-pets/about/dogs.html"),
    ("CDC", "Healthy Pets: Cats", "https://www.cdc.gov/healthy-pets/about/cats.html"),
    ("WHO", "Rabies fact sheet", "https://www.who.int/news-room/fact-sheets/detail/rabies"),
]


def fetch(url, tries=4):
    """Download a page. Waits and retries if the site says 'too many requests',
    and falls back to curl (which uses Windows' own certificates) if Python's download fails."""
    import subprocess
    import time
    for i in range(tries):
        try:
            return urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=60).read().decode("utf-8", "ignore")
        except urllib.error.HTTPError as e:
            if e.code == 429:            # rate limited: wait a bit longer each time
                time.sleep(3 * (i + 1))
                continue
            break
        except Exception:
            break
    out = subprocess.run(["curl", "-sL", "-A", "Mozilla/5.0", url], capture_output=True, timeout=90)
    if out.returncode != 0 or not out.stdout:
        raise RuntimeError("download failed")
    return out.stdout.decode("utf-8", "ignore")


def split_passages(text, title, source, url):
    """Cut text into ~120-word passages at sentence ends. The title is added so search can match it."""
    text = re.sub(r"\s+", " ", text).strip()
    sentences = re.split(r"(?<=[.!?])\s+", text)
    out, cur = [], []
    for s in sentences:
        cur.append(s)
        if len(" ".join(cur).split()) >= WORDS_PER_PASSAGE:
            out.append(" ".join(cur))
            cur = []
    if cur and len(" ".join(cur).split()) > 15:
        out.append(" ".join(cur))
    return [{"text": f"{title}: {p}", "title": title, "source": source, "url": url} for p in out]


def wikipedia(title):
    q = urllib.parse.urlencode({"action": "query", "prop": "extracts", "explaintext": 1, "redirects": 1,
                                "titles": title, "format": "json"})
    page = next(iter(json.loads(fetch("https://en.wikipedia.org/w/api.php?" + q))["query"]["pages"].values()))
    text = page.get("extract", "")
    # drop reference-style sections at the end
    text = re.split(r"\n== (See also|References|Further reading|External links|Notes) ==", text)[0]
    text = re.sub(r"=+ [^=]+ =+", " ", text)          # remove "== Heading ==" lines
    url = "https://en.wikipedia.org/wiki/" + urllib.parse.quote(page["title"].replace(" ", "_"))
    return split_passages(text, page["title"], "Wikipedia (CC BY-SA)", url)


def web_page(source, title, url):
    raw = fetch(url)
    raw = re.sub(r"(?is)<(script|style|nav|header|footer)[^>]*>.*?</\1>", " ", raw)
    main = re.search(r"(?is)<main[^>]*>(.*?)</main>", raw)
    raw = main.group(1) if main else raw
    parts = re.findall(r"(?is)<(?:p|li|h2|h3)[^>]*>(.*?)</(?:p|li|h2|h3)>", raw)
    text = " ".join(html.unescape(re.sub(r"<[^>]+>", " ", p)).strip() for p in parts)
    return split_passages(text, title, f"{source} (public domain)" if source != "WHO" else "WHO (CC BY-NC-SA 3.0 IGO)", url)


def stack_exchange(path):
    out = []
    for line in gzip.open(path, "rt", encoding="utf-8"):
        q, a = json.loads(line)
        q = " ".join(q.split())[:300]
        a = re.sub(r"\s+", " ", a).strip()
        a = " ".join(a.split()[:150])
        out.append({"text": f"Question: {q} Answer: {a}", "title": q[:80], "source": "Pets Stack Exchange (CC BY-SA)",
                    "url": "https://pets.stackexchange.com"})
    return out


def big_red_bark(path):
    """Big Red Bark Chat (MIT): 12,385 real pet-owner questions with answers from Cornell's dog-health assistant."""
    out = []
    for r in json.load(open(path, encoding="utf-8")):
        q = " ".join((r.get("question") or "").split())[:300]
        a = re.sub(r"\*\*(.+?)\*\*", r"\1", r.get("response") or "")
        a = re.sub(r"(?m)^#{1,6}\s*", "", a).replace("*", "")
        a = " ".join(re.sub(r"\s+", " ", a).split()[:150])
        if q and a:
            out.append({"text": f"Question: {q} Answer: {a}", "title": q[:80],
                        "source": "Big Red Bark Chat, Cornell (MIT)", "url": "https://huggingface.co/datasets/Sr523/big-red-bark-chat-evaluation"})
    return out


def fact_sheet(path):
    out = []
    for block in re.split(r"(?m)^## ", open(path, encoding="utf-8").read())[1:]:
        heading, *lines = block.strip().split("\n")
        for line in lines:
            if line.strip():
                out.append({"text": f"{heading}: {line.strip()}", "title": heading,
                            "source": "MiniGPT fact sheet (own words)", "url": ""})
    return out


def main(out_path):
    passages = []
    import time
    for t in WIKIPEDIA:
        time.sleep(1)                    # be polite to Wikipedia: one request per second
        try:
            passages += wikipedia(t)
        except Exception as e:
            print("  skipped Wikipedia:", t, e)
    for src, title, url in WEB_PAGES:
        try:
            got = web_page(src, title, url)
            print(f"  {src}: {title} -> {len(got)} passages")
            passages += got
        except Exception as e:
            print(f"  skipped {src}: {title} ({e})")
    passages += stack_exchange("data/raw/pets/pets_se.jsonl.gz")
    passages += big_red_bark("data/raw/pets/brbc_dataset.json")
    passages += fact_sheet("knowledge/pet_facts.md")

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        for p in passages:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")
    from collections import Counter
    print(f"{len(passages):,} passages:", dict(Counter(p["source"] for p in passages)))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "data/rag/passages.jsonl")
