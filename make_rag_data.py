"""
RAG fine-tuning data, version 3: teach the model to READ 3 sentences and COPY the one that answers the question.

    python make_rag_data.py data/raw/rag_train.txt --meta out/general/ckpt.pt --src_dir data/raw/pets

Why this design (RAFT, Berkeley 2024: "open-book exam" training):
  - The app gives the model the 3 best sentences found by rag.SentenceRetriever.
    So training uses exactly that format: 1 correct sentence + 2 "distractor" sentences, shuffled.
  - The answer is ALWAYS a sentence copied from the context. A 98.6M model can't reliably reason
    ("poisonous" -> "no, it can't eat it"), but it CAN learn to copy the right sentence.
  - ~20% of examples contain no correct sentence -> answer NOT_FOUND, so the model learns to say
    it doesn't know instead of guessing.

Every example:
    Context: [1] sentence
    [2] sentence
    [3] sentence
    Question: ...
    Answer: <one of the sentences, copied>

Sources:
  - Pet questions made by templates (code) for the 17 topics real owners ask about most
    (found by analysing ~18,000 real questions), answered from our checked sources via the retriever
  - SQuAD v1.1 (CC BY-SA 4.0): answer = the sentence containing the answer
  - BoolQ (CC BY-SA 3.0): yes/no questions, answer = the most relevant sentence (never a bare yes/no)
  - Pets Stack Exchange (CC BY-SA): real pet questions, answer = best sentence of the human answer
"""

import argparse
import gzip
import json
import os
import random
import re
import urllib.request

import torch

from rag import SentenceRetriever, split_sentences, words
from tokenizer import EOT, Tok

NOT_FOUND = "I couldn't find this in my sources. Please ask a vet."
SQUAD_URL = "https://rajpurkar.github.io/SQuAD-explorer/dataset/train-v1.1.json"
BOOLQ_URL = "https://huggingface.co/datasets/google/boolq/resolve/main/data/train-00000-of-00001.parquet"

# ---------------------------------------------------------------------------------------------
# Pet question templates. {a} = animal ("dog", "cat", "puppy", "kitten"), {x} = the item.
# Each entry: (search words used to find the answer sentence, a word the answer must contain, questions)
# ---------------------------------------------------------------------------------------------
FOOD_Q = ["Can my {a} eat {x}?", "Is {x} safe for my {a}?", "Is it okay to give my {a} {x}?",
          "My {a} ate {x}. What should I do?", "Is {x} bad for a {a}?", "Can a {a} have {x}?",
          "What happens if my {a} eats {x}?", "Is {x} toxic to {a}s?", "Should I worry if my {a} ate some {x}?",
          "Why is {x} dangerous for {a}s?"]
FOODS = [("chocolate", "hocolate"), ("grapes", "rape"), ("raisins", "aisin"), ("onions", "nion"), ("garlic", "arlic"),
         ("xylitol", "ylitol"), ("cooked bones", "bone"), ("alcohol", "lcohol"), ("coffee", "offee"),
         ("avocado", "vocado"), ("macadamia nuts", "acadamia"), ("milk", "ilk"), ("salty food", "salt")]
PLANT_Q = ["Are {x} safe for {a}s?", "Is it okay to keep {x} at home with a {a}?", "My {a} chewed {x}. Is it dangerous?",
           "Are {x} poisonous to {a}s?", "Can {x} hurt my {a}?", "Is it safe to have {x} if I have a {a}?"]
PLANTS = [("lilies", "Lilies"), ("sago palms", "ago palm"), ("oleander", "leander"), ("azaleas", "zalea"),
          ("tulip bulbs", "ulip"), ("daffodils", "affodil"), ("aloe vera plants", "loe")]
HOUSE_Q = ["Is {x} dangerous for my {a}?", "My {a} licked {x}. What should I do?", "Is {x} safe around {a}s?",
           "Can {x} poison a {a}?", "What happens if my {a} swallows {x}?"]
HOUSE = [("antifreeze", "ntifreeze"), ("rat poison", "oison"), ("bleach", "leach"), ("floor cleaner", "cleaner"),
         ("essential oils", "ssential"), ("tea tree oil", "tea tree"), ("mosquito coils", "osquito")]
MED_Q = ["Can I give my {a} {x}?", "Is {x} safe for {a}s?", "My {a} is in pain. Can I give it {x}?",
         "Is human {x} okay for a {a}?"]
MEDS = [("paracetamol", "aracetamol"), ("ibuprofen", "buprofen"), ("human medicine", "medicine")]

# (search words, required word, question list) for symptom, care and other topics; {a} is replaced too
TOPICS = [
    ("vomit repeated blood weakness", "omit", ["My {a} is vomiting. Should I worry?", "Why does my {a} keep throwing up?",
     "My {a} vomited twice today. What should I do?", "When is vomiting serious in a {a}?"]),
    ("diarrhoea blood lasts day", "iarrh", ["My {a} has diarrhea. What should I do?", "My {a} has loose stool for two days.",
     "Is diarrhea dangerous for my {a}?", "There is blood in my {a}'s poop. Is that bad?"]),
    ("puppies kittens dehydrated vomiting diarrhoea", "ehydrat", ["My puppy has diarrhea. Is it serious?",
     "My kitten is vomiting a lot. What should I do?", "Can puppies get dehydrated from diarrhea?"]),
    ("red cloudy watery eyes squinting", "eye", ["My {a}'s eye is red and watery.", "Why is my {a} squinting?",
     "My {a} has a cloudy eye. What should I do?", "What does it mean if my {a}'s eyes are swollen?"]),
    ("head shaking scratching ears smell discharge", "ear", ["My {a} keeps shaking its head.", "Why is my {a} scratching its ears?",
     "My {a}'s ears smell bad. What is wrong?", "Does my {a} have ear mites?"]),
    ("limping crying touched pain move", "imp", ["My {a} is limping. What should I do?", "How do I know if my {a} is in pain?",
     "My {a} cries when I touch its leg.", "Why does my {a} not want to move?"]),
    ("clean wounds water licking deep bleeding", "ound", ["How do I clean my {a}'s wound?", "My {a} has a deep cut and is bleeding.",
     "What should I do if my {a} gets a bite wound?", "My {a} keeps licking its wound."]),
    ("fast noisy open mouth breathing blue gums", "reath", ["My {a} is breathing fast with its mouth open.",
     "Why is my {a} breathing heavily?", "My {a}'s gums look blue.", "Is noisy breathing in a {a} an emergency?"]),
    ("cough lasts days heartworm", "ough", ["My {a} has been coughing for a week.", "Why does my {a} keep coughing?",
     "Is coughing serious in a {a}?"]),
    ("feel ribs overweight fat", "ribs", ["How do I know if my {a} is overweight?", "Is my {a} too fat?",
     "How can I tell if my {a} is a healthy weight?"]),
    ("sudden weight loss illness", "loss", ["My {a} is losing weight suddenly.", "Why is my {a} getting thinner?",
     "Should I worry if my {a} lost weight?"]),
    ("neutering spaying castrating litters cancers", "eutering", ["Should I neuter my {a}?", "What are the benefits of spaying a {a}?",
     "Why should I get my {a} neutered?", "Does neutering help my {a}?"]),
    ("pregnant good food quiet place birth", "regnant", ["My {a} is pregnant. How do I take care of her?",
     "What does a pregnant {a} need?"]),
    ("medicine prescribed vet dose antibiotics course", "ntibiotic", ["Can I stop my {a}'s antibiotics early?",
     "How should I give medicine to my {a}?", "Should my {a} finish all of its antibiotics?"]),
    ("sudden changes behaviour hiding aggression pain", "ehaviour", ["Why is my {a} suddenly hiding?", "My {a} became aggressive suddenly.",
     "Why did my {a}'s behavior change?"]),
    ("puppies bite chew teething toys", "eething", ["Why does my puppy bite so much?", "How do I stop my puppy from chewing everything?",
     "My puppy keeps biting my hands."]),
    ("litter box dirty noisy urinary", "itter box", ["Why is my cat peeing outside the litter box?", "My cat stopped using the litter box.",
     "How do I get my cat to use the litter box again?"]),
    ("brush loose hair trim nails quick", "nail", ["How do I trim my {a}'s nails?", "How often should I brush my {a}?",
     "How do I groom my {a} at home?"]),
    ("bathing often dry skin cats rarely", "ath", ["How often should I bathe my {a}?", "Can I bathe my {a} every day?",
     "Do cats need baths?"]),
    ("human shampoo pH irritate skin", "hampoo", ["Can I use human shampoo on my {a}?", "Is baby shampoo okay for my {a}?",
     "What shampoo should I use for my {a}?"]),
    ("dog flea product cat permethrin", "ermethrin", ["Can I use dog flea treatment on my cat?", "Is dog flea medicine safe for cats?",
     "I put my dog's flea product on my cat. What now?"]),
    ("flea product reacts wash mild soap", "eacts", ["My {a} reacted badly to a flea treatment.", "What do I do if flea medicine makes my {a} sick?"]),
    ("puppies kittens roundworms dewormed every two weeks", "ewormed", ["How often should I deworm my {a}?", "When should I deworm my puppy?",
     "Does my kitten need deworming?", "How often should a {a} get worm medicine?"]),
    ("pet worms roundworms hookworms infect people children", "infect people", ["Can I get worms from my {a}?",
     "Can my children catch worms from our {a}?"]),
    ("fleas ticks spread diseases check", "lea", ["How do I check my {a} for fleas and ticks?", "Are ticks dangerous for my {a}?"]),
    ("rabies fatal preventable vaccinated", "abies", ["Does my {a} need a rabies vaccine?", "Is rabies dangerous?",
     "Can rabies be prevented?", "Should I vaccinate my {a} against rabies?"]),
    ("bitten scratched stray dog wash wound soap 15 minutes hospital", "bitten", ["A stray dog bit me. What should I do?",
     "My child was scratched by a cat. What should we do?", "What should I do after a dog bite?", "A street dog bit me on the leg."]),
    ("puppies vaccinated parvovirus distemper kittens panleukopenia", "accinated", ["When should my puppy get vaccines?",
     "What vaccines does my kitten need?", "When do puppies get their first shots?"]),
    ("heatstroke panting drooling weakness shade cool water", "eatstroke", ["My {a} is panting heavily on a hot day.",
     "What are the signs of heatstroke in a {a}?", "How do I cool down my {a} in hot weather?"]),
    ("never leave pet parked car", "car", ["Can I leave my {a} in the car for a few minutes?", "Is it safe to leave a {a} in a parked car?"]),
    ("walk dogs cooler morning evening hot weather", "alk", ["When should I walk my dog in summer?", "Is it okay to walk my dog at noon when it is hot?"]),
    ("approach stray slowly calmly sudden movements", "pproach", ["How should I approach a stray dog?", "Is it safe to touch a street cat?",
     "How do I make friends with a stray dog?"]),
    ("injured stray distance rescue group towel blanket", "njured", ["I found an injured stray dog. What should I do?",
     "How can I help a hurt street cat?", "How do I move an injured stray?"]),
    ("feeding strays clean water plain food rice", "eeding stray", ["What can I feed stray dogs?", "What food is good for street cats?",
     "Is it okay to feed strays rice?"]),
    ("trap neuter return reduces stray population", "rap", ["What is TNR?", "How can we reduce the number of stray dogs?",
     "What is trap-neuter-return?"]),
    ("kittens small meals three four times day", "Kittens", ["How often should I feed my kitten?", "How many times a day should a kitten eat?",
     "How often do adult cats need to eat?", "How many meals does a dog need per day?"]),
    ("complete balanced pet food species life stage", "balanced", ["What should I feed my {a}?", "What is the best food for my {a}?",
     "What kind of food does a puppy need?"]),
    ("cats obligate carnivores taurine dog food", "aurine", ["Can my cat eat dog food?", "Can cats be vegetarian?", "Why do cats need meat?"]),
    ("fresh clean water always", "water", ["How much water does my {a} need?", "Does my {a} need fresh water every day?"]),
    ("overfeeding treats obesity joint diabetes", "besity", ["Is it bad to give my {a} lots of treats?", "Why is obesity bad for my {a}?"]),
    ("nose temperature not reliable sign", "ose", ["Does a dry nose mean my dog is sick?", "My dog's nose is warm. Is he ill?"]),
    ("healthy dogs cats eat grass", "rass", ["Why does my {a} eat grass?", "Is it normal for my {a} to eat grass?"]),
    ("cats injured falls balconies", "fall", ["Do cats always land on their feet?", "Can my cat get hurt falling from a balcony?"]),
    ("indoor cats vaccines deworming exposed", "ndoor", ["Does an indoor cat need vaccines?", "Do indoor cats need deworming?"]),
    # v4: common problems owners ask about (each has its own fact sheet line)
    ("blood urine cystitis bladder stones", "urinary tract problem", ["There is blood in my {a}'s urine.",
        "Blood is coming out with my {a}'s pee. What should I do?", "My {a} is peeing small amounts very often."]),
    ("male cat litter box nothing comes out blocked urethra", "blocked urethra", ["My male cat keeps going to the litter box but nothing comes out.",
        "My male cat is straining to pee.", "My cat can't pee. Is it serious?"]),
    ("drinks lot water pees lot kidney diabetes", "kidney disease or diabetes", ["My {a} drinks a lot of water and pees a lot.",
        "Why is my {a} so thirsty all the time?"]),
    ("swollen belly tries vomit bloat", "bloat", ["My dog's belly is swollen and he is trying to vomit.",
        "My dog is retching but nothing comes up.", "My dog's stomach looks big and hard."]),
    ("bad breath red gums dental", "dental", ["My {a} has bad breath.", "My {a}'s gums are red and bleeding.",
        "How do I take care of my {a}'s teeth?"]),
    ("itching scratching hair loss fleas mites allergies", "hair loss", ["My {a} keeps scratching and losing hair.",
        "Why is my {a} so itchy?", "My {a} has bald patches."]),
    ("cat not eating more than a day", "not eating for more than", ["My cat is not eating.", "My cat hasn't eaten since yesterday."]),
    ("dog refuses food day vomits weak", "refuses food", ["My dog is not eating his food.", "My dog has not eaten for two days."]),
    ("treat fleas vet approved product species age", "To treat fleas", ["My {a} has fleas. What should I do?",
        "How do I get rid of fleas on my kitten?"]),
    ("remove tick tweezers pull straight", "remove a tick", ["How do I remove a tick from my {a}?", "My {a} has ticks."]),
    ("worms poop vomit deworming medicine", "worms in your dog", ["I saw worms in my {a}'s poop.", "My {a} has worms."]),
    ("cats dog food main food taurine", "dog food as their main", ["Can my cat eat dog food?", "Is it okay to feed my cat dog food?"]),
    ("dog panting heavily hot day overheating", "panting heavily", ["My dog is panting heavily on a hot day.", "My dog is panting a lot in the heat."]),
    ("neuter cat dog most vets recommend months", "most vets recommend", ["Should I neuter my {a}?", "When should I spay my {a}?"]),
    ("dog bit cat scratched son daughter child wash", "your son", ["A dog bit my son. What should I do?",
        "My cat scratched my daughter and it bled."]),
]
ANIMALS = {"dog": ["dog", "puppy"], "cat": ["cat", "kitten"]}


def fill(q, a, x=""):
    return q.replace("{a}", a).replace("{x}", x)


def numbered(sentences):
    return "\n".join(f"[{i + 1}] {s}" for i, s in enumerate(sentences))


def make_example(question, oracle, distractors, rng, no_oracle=False):
    """Build one Context/Question/Answer example (RAFT-style)."""
    if no_oracle:
        ctx = distractors[:3]
        answer = NOT_FOUND
    else:
        ctx = [oracle] + distractors[:2]
        answer = oracle
    # v4: in real use the search usually puts the right sentence first, so put it at [1] in 60% of examples
    # (the rest shuffled, so the model still learns to look at [2] and [3] when the best one is there)
    if no_oracle or rng.random() >= 0.6:
        rng.shuffle(ctx)
    else:
        rest = ctx[1:]
        rng.shuffle(rest)
        ctx = [oracle] + rest
    return f"Context: {numbered(ctx)}\nQuestion: {question}\nAnswer: {answer}"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("out")
    p.add_argument("--meta", required=True)
    p.add_argument("--src_dir", default="data/raw/pets")
    p.add_argument("--passages", default="data/rag/passages.jsonl")
    p.add_argument("--max_tokens", type=int, default=250)
    p.add_argument("--n_squad", type=int, default=12000)
    p.add_argument("--n_boolq", type=int, default=5000)
    p.add_argument("--n_pets_se", type=int, default=4000)
    p.add_argument("--template_repeats", type=int, default=4)
    p.add_argument("--no_oracle_share", type=float, default=0.2)
    args = p.parse_args()

    meta = (torch.load(args.meta, map_location="cpu")["meta"] if args.meta.endswith(".pt")
            else json.load(open(args.meta, encoding="utf-8")))
    tok = Tok(meta)
    rng = random.Random(1337)
    fits = lambda t: len(tok.encode(t)) + 1 <= args.max_tokens
    examples, counts = [], {}

    def add(name, ex):
        if fits(ex):
            examples.append(ex)
            counts[name] = counts.get(name, 0) + 1

    # 1. Template pet questions, answered from our checked sources ----------------------------
    r = SentenceRetriever(args.passages)

    def oracle_and_distractors(query, key):
        found = r.search(query, k=12)
        oracle = next((f["text"] for f in found if key.lower() in f["text"].lower()), None)
        others = [f["text"] for f in found if key.lower() not in f["text"].lower()]
        return oracle, others

    jobs = []
    for x, key in FOODS:
        jobs += [(fill(q, a, x), f"{x} {a} eat toxic", key) for q in FOOD_Q for kind in ANIMALS.values() for a in kind]
    for x, key in PLANTS:
        jobs += [(fill(q, a, x), f"{x} {a} toxic plant", key) for q in PLANT_Q for a in ("dog", "cat")]
    for x, key in HOUSE:
        jobs += [(fill(q, a, x), f"{x} {a} poison", key) for q in HOUSE_Q for a in ("dog", "cat")]
    for x, key in MEDS:
        jobs += [(fill(q, a, x), f"{x} {a} medicine", key) for q in MED_Q for a in ("dog", "cat")]
    for search, key, qs in TOPICS:
        for q in qs:
            for a in (("dog", "cat") if "{a}" in q else ("",)):
                jobs.append((fill(q, a), search, key))
    missing = set()
    for _ in range(args.template_repeats):
        for question, query, key in jobs:
            oracle, others = oracle_and_distractors(query, key)
            if oracle is None:
                missing.add(key)
                continue
            if len(others) < 3:
                others += [s["text"] for s in rng.sample(r.passages, 3)]
            ds = rng.sample(others[:8], min(3, len(others[:8])))
            add("pet_templates", make_example(question, oracle, ds, rng, rng.random() < args.no_oracle_share))
    if missing:
        print("no answer sentence found for:", sorted(missing))

    # 2. SQuAD: answer = the sentence that contains the answer --------------------------------
    squad_path = os.path.join(args.src_dir, "squad_train.json")
    if not os.path.exists(squad_path):
        urllib.request.urlretrieve(SQUAD_URL, squad_path)
    items = []
    for article in json.load(open(squad_path, encoding="utf-8"))["data"]:
        for para in article["paragraphs"]:
            sents = [s for s in split_sentences(" ".join(para["context"].split())) if len(s.split()) <= 45]
            if len(sents) < 3:
                continue
            for qa in para["qas"][:2]:
                ans = qa["answers"][0]["text"]
                oracle = next((s for s in sents if ans in s), None)
                if oracle:
                    items.append((" ".join(qa["question"].split()), oracle, [s for s in sents if s != oracle]))
    rng.shuffle(items)
    for q, oracle, others in items[: args.n_squad]:
        add("squad", make_example(q, oracle, rng.sample(others, min(3, len(others))), rng,
                                  rng.random() < args.no_oracle_share and len(others) >= 3))

    # 3. BoolQ: yes/no questions, answer = the most relevant sentence (never a bare yes/no) -----
    import pyarrow.parquet as pq
    boolq_path = os.path.join(args.src_dir, "boolq_train.parquet")
    if not os.path.exists(boolq_path):
        urllib.request.urlretrieve(BOOLQ_URL, boolq_path)
    rows = pq.read_table(boolq_path).to_pylist()
    rng.shuffle(rows)
    kept = 0
    for row in rows:
        sents = [s for s in split_sentences(row["passage"]) if len(s.split()) <= 45]
        if len(sents) < 3:
            continue
        q = row["question"].strip()
        q = q[0].upper() + q[1:] + "?"
        qw = set(words(q))
        oracle = max(sents, key=lambda s: len(qw & set(words(s))))
        if len(qw & set(words(oracle))) < 2:
            continue
        others = [s for s in sents if s != oracle]
        before = counts.get("boolq", 0)
        add("boolq", make_example(q, oracle, rng.sample(others, min(3, len(others))), rng,
                                  rng.random() < args.no_oracle_share and len(others) >= 3))
        kept += counts.get("boolq", 0) > before
        if kept >= args.n_boolq:
            break

    # 4. Pets Stack Exchange: real questions; answer = best sentence of the human answer -------
    se = [json.loads(line) for line in gzip.open(os.path.join(args.src_dir, "pets_se.jsonl.gz"), "rt", encoding="utf-8")]
    pool = [s for _, a in se for s in split_sentences(" ".join(a.split()))[:3] if len(s.split()) <= 45]
    rng.shuffle(se)
    kept = 0
    for q, a in se:
        q = " ".join(" ".join(q.split()).split()[:40])
        sents = [s for s in split_sentences(" ".join(a.split()))[:4] if 6 <= len(s.split()) <= 45]
        if not sents:
            continue
        qw = set(words(q))
        oracle = max(sents, key=lambda s: len(qw & set(words(s))))
        if len(qw & set(words(oracle))) < 2:
            continue
        before = counts.get("pets_se", 0)
        add("pets_se", make_example(q, oracle, rng.sample(pool, 3), rng, rng.random() < args.no_oracle_share))
        kept += counts.get("pets_se", 0) > before
        if kept >= args.n_pets_se:
            break

    rng.shuffle(examples)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        for ex in examples:
            f.write(ex + "\n" + EOT + "\n")
    nf = sum(1 for e in examples if e.endswith(NOT_FOUND))
    print(f"kept: {counts} | total {len(examples):,} | 'not found' answers: {nf:,} ({nf / len(examples):.0%})")


if __name__ == "__main__":
    main()
