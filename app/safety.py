"""
The safety check (guardrail): a hand-checked list of common foods and plants.

Why: my model is small and can make mistakes. For dangerous foods a mistake could hurt a pet,
so the app looks the food up in this fixed list and shows a VERIFIED badge above the model's answer:
    ❌ Toxic   ⚠️ Careful   ✅ Safe
This is normal code, not AI, so it gives the same correct answer every time.
Facts follow common veterinary guidance (FDA, ASPCA, my own fact sheet). Not a diagnosis.

Each item: words to look for, a level per pet type ("all" = every pet unless listed), and a short reason.
"""

import re

T, C, S = "toxic", "careful", "safe"

ITEMS = [
    # ---------- Toxic foods ----------
    {"name": "Chocolate", "words": ["chocolate", "cocoa", "brownie", "brownies"], "level": {"all": T},
     "why": "Contains theobromine and caffeine. Dark and baking chocolate are the most dangerous. It can cause vomiting, a racing heart and seizures."},
    {"name": "Grapes and raisins", "words": ["grape", "grapes", "raisin", "raisins", "sultana", "sultanas"], "level": {"all": T},
     "why": "Can cause sudden kidney failure, even in small amounts."},
    {"name": "Onions, garlic, leeks and chives", "words": ["onion", "onions", "garlic", "leek", "leeks", "chive", "chives", "shallot", "shallots"], "level": {"all": T},
     "why": "Damage red blood cells. Raw, cooked and powdered forms are all harmful."},
    {"name": "Xylitol (sugar-free sweetener)", "words": ["xylitol", "sugar-free", "sugarfree", "chewing gum", "bubble gum"], "level": {"all": T},
     "why": "Found in sugar-free gum and sweets. Causes a dangerous drop in blood sugar and liver damage, especially in dogs."},
    {"name": "Alcohol", "words": ["alcohol", "beer", "wine", "vodka", "whisky", "whiskey", "rum"], "level": {"all": T},
     "why": "Even small amounts can cause vomiting, breathing problems and coma in pets."},
    {"name": "Coffee, tea and energy drinks", "words": ["coffee", "caffeine", "tea", "energy drink", "energy drinks", "espresso"], "level": {"all": T},
     "why": "Caffeine can cause restlessness, a racing heart and tremors."},
    {"name": "Macadamia nuts", "words": ["macadamia", "macadamias"], "level": {"all": T},
     "why": "Can cause weakness, vomiting and tremors in dogs."},
    {"name": "Avocado", "words": ["avocado", "avocados", "guacamole"], "level": {"all": C, "rabbit": T, "bird": T},
     "why": "Contains persin, which is dangerous for rabbits and birds. In dogs the pit can block the intestines."},
    {"name": "Raw bread dough", "words": ["dough", "raw dough", "bread dough"], "level": {"all": T},
     "why": "Rises in the stomach and makes alcohol as it ferments."},
    {"name": "Cooked bones", "words": ["cooked bone", "cooked bones", "chicken bone", "chicken bones", "fish bone", "fish bones", "rib bone", "rib bones"], "level": {"all": T},
     "why": "Cooked bones splinter and can pierce the mouth, throat or intestines."},
    {"name": "Fruit pits and seeds", "words": ["cherry", "cherries", "peach pit", "plum", "plums", "apricot pit", "apple seeds", "apple core"], "level": {"all": C},
     "why": "Pits and seeds contain cyanide compounds and can cause choking or blockages. The fruit flesh is the only part that might be OK."},
    {"name": "Nutmeg", "words": ["nutmeg"], "level": {"all": T},
     "why": "Contains myristicin, which can cause tremors and a fast heart rate."},
    {"name": "Mouldy food", "words": ["mould", "mouldy", "mold", "moldy", "rotten", "compost"], "level": {"all": T},
     "why": "Mould can contain toxins that cause tremors and seizures."},
    {"name": "Wild mushrooms", "words": ["mushroom", "mushrooms", "toadstool", "toadstools"], "level": {"all": T},
     "why": "Some wild mushrooms are deadly. Shop-bought plain mushrooms are less risky, but it's safest to avoid them."},
    {"name": "Salt and salty snacks", "words": ["salt", "salty", "crisps", "chips", "pretzel", "pretzels"], "level": {"all": C},
     "why": "Too much salt can cause vomiting and salt poisoning. Small pets are most at risk."},

    # ---------- Medicines and chemicals ----------
    {"name": "Paracetamol (acetaminophen)", "words": ["paracetamol", "acetaminophen", "tylenol", "panadol"], "level": {"all": T},
     "why": "Very toxic to cats and dangerous for dogs. Only give medicine prescribed by a vet."},
    {"name": "Ibuprofen and human painkillers", "words": ["ibuprofen", "aspirin", "naproxen", "painkiller", "painkillers", "advil", "nurofen"], "level": {"all": T},
     "why": "Can cause stomach ulcers and kidney damage. Only give medicine prescribed by a vet."},
    {"name": "Dog flea treatment (permethrin) on cats", "words": ["permethrin"], "level": {"all": C, "cat": T},
     "why": "Permethrin in many dog flea products can cause seizures in cats. Use only products made for cats."},
    {"name": "Antifreeze", "words": ["antifreeze", "ethylene glycol"], "level": {"all": T},
     "why": "Tastes sweet but causes deadly kidney failure. This is an emergency."},
    {"name": "Rat and mouse poison", "words": ["rat poison", "mouse poison", "rodenticide"], "level": {"all": T},
     "why": "Can stop blood from clotting or damage the brain. This is an emergency."},
    {"name": "Essential oils", "words": ["essential oil", "essential oils", "tea tree", "eucalyptus oil", "peppermint oil"], "level": {"all": C, "cat": T},
     "why": "Many oils (like tea tree) are toxic to cats, even on the skin or in a diffuser."},

    # ---------- Plants ----------
    {"name": "Lilies", "words": ["lily", "lilies"], "level": {"all": C, "cat": T},
     "why": "Deadly for cats: even pollen or water from the vase can cause kidney failure. For dogs, most lilies cause stomach upset."},
    {"name": "Sago palm", "words": ["sago", "sago palm"], "level": {"all": T},
     "why": "All parts, especially the seeds, can cause liver failure."},
    {"name": "Oleander", "words": ["oleander"], "level": {"all": T},
     "why": "Affects the heart. All parts of the plant are poisonous."},
    {"name": "Azalea and rhododendron", "words": ["azalea", "azaleas", "rhododendron", "rhododendrons"], "level": {"all": T},
     "why": "Can cause vomiting, weakness and heart problems."},
    {"name": "Tulip and daffodil bulbs", "words": ["tulip", "tulips", "daffodil", "daffodils", "bulb", "bulbs", "hyacinth"], "level": {"all": T},
     "why": "The bulbs are the most poisonous part and can cause vomiting and heart problems."},
    {"name": "Poinsettia", "words": ["poinsettia", "poinsettias"], "level": {"all": C},
     "why": "Usually only mild mouth and stomach irritation, but best kept out of reach."},
    {"name": "Aloe vera", "words": ["aloe"], "level": {"all": C},
     "why": "Can cause vomiting and diarrhoea if eaten."},
    {"name": "Ivy", "words": ["ivy"], "level": {"all": C},
     "why": "Can cause vomiting, drooling and stomach pain."},
    {"name": "Catnip", "words": ["catnip"], "level": {"all": S},
     "why": "Safe for cats and fun for most of them. Too much can upset the stomach."},

    # ---------- Careful ----------
    {"name": "Milk and dairy", "words": ["milk", "dairy", "ice cream", "yogurt", "yoghurt"], "level": {"all": C},
     "why": "Many adult cats and dogs are lactose intolerant and get diarrhoea. Fresh water is the best drink."},
    {"name": "Cheese", "words": ["cheese"], "level": {"all": C, "rabbit": T},
     "why": "A tiny piece is OK for most dogs, but it is fatty and can upset the stomach. Rabbits should never eat dairy."},
    {"name": "Tuna", "words": ["tuna"], "level": {"all": C},
     "why": "Fine as a small treat, but too much can cause health problems. Choose tuna in water, not oil or brine."},
    {"name": "Raw meat and fish", "words": ["raw meat", "raw chicken", "raw fish", "sushi", "raw egg", "raw eggs"], "level": {"all": C},
     "why": "Can carry bacteria like Salmonella. Raw egg white can also block a vitamin (biotin)."},
    {"name": "Peanut butter", "words": ["peanut butter"], "level": {"all": C},
     "why": "Plain peanut butter is OK in small amounts for dogs, but check the label: some brands contain xylitol, which is toxic."},
    {"name": "Fatty meat (ham, bacon, sausages)", "words": ["ham", "bacon", "sausage", "sausages", "salami", "pepperoni"], "level": {"all": C},
     "why": "Fatty, salty meat can cause stomach upset and pancreatitis."},
    {"name": "Corn on the cob", "words": ["corn cob", "corncob", "cob"], "level": {"all": C},
     "why": "The cob can block the intestines. Plain corn kernels are OK in small amounts."},
    {"name": "Citrus fruits", "words": ["oranges", "orange juice", "lemon", "lemons", "lime", "limes", "grapefruit"], "level": {"all": C},
     "why": "The acid and oils can upset the stomach. Peel and seeds are the worst parts."},
    {"name": "Bread", "words": ["bread", "toast"], "level": {"all": C},
     "why": "Plain baked bread is not toxic, but it has little value. Raw dough is dangerous."},
    {"name": "Dog food for cats", "words": ["dog food"], "level": {"all": S, "cat": C},
     "why": "Cats need taurine and more protein, which dog food doesn't have enough of. Fine for dogs."},
    {"name": "Cat food for dogs", "words": ["cat food"], "level": {"all": S, "dog": C},
     "why": "Too rich and fatty for dogs as a regular meal. Fine for cats."},
    {"name": "Carrots", "words": ["carrot", "carrots"], "level": {"all": S, "rabbit": C},
     "why": "A healthy crunchy snack for dogs. For rabbits, carrots are sugary: give only as a small treat. Hay should be most of their diet."},
    {"name": "Lettuce", "words": ["lettuce", "iceberg"], "level": {"all": C},
     "why": "Iceberg lettuce has little value and can cause diarrhoea in rabbits. Dark leafy greens like romaine are better."},

    # ---------- Safe in small amounts ----------
    {"name": "Cooked chicken", "words": ["chicken", "turkey"], "level": {"all": S},
     "why": "Plain, boneless and unseasoned cooked chicken is a healthy treat. Never give cooked bones."},
    {"name": "Cooked plain rice", "words": ["rice"], "level": {"all": S},
     "why": "Plain cooked rice is gentle on the stomach."},
    {"name": "Pumpkin", "words": ["pumpkin"], "level": {"all": S},
     "why": "Plain cooked pumpkin (not pie filling) is good for digestion."},
    {"name": "Apples (no seeds or core)", "words": ["apple", "apples"], "level": {"all": S},
     "why": "Slices are a good snack. Remove the seeds and core first."},
    {"name": "Blueberries", "words": ["blueberry", "blueberries"], "level": {"all": S},
     "why": "A healthy treat in small amounts."},
    {"name": "Banana", "words": ["banana", "bananas"], "level": {"all": S},
     "why": "OK as a small treat. It is sugary, so don't give too much."},
    {"name": "Watermelon (no seeds or rind)", "words": ["watermelon"], "level": {"all": S},
     "why": "Refreshing in small amounts. Remove the seeds and rind."},
    {"name": "Cucumber", "words": ["cucumber", "cucumbers"], "level": {"all": S},
     "why": "A low-calorie crunchy snack."},
    {"name": "Green beans", "words": ["green beans", "green bean"], "level": {"all": S},
     "why": "Plain green beans are a healthy snack."},
    {"name": "Cooked eggs", "words": ["egg", "eggs", "boiled egg", "scrambled egg"], "level": {"all": S, "rabbit": T},
     "why": "Plain cooked eggs are a good source of protein. Rabbits are herbivores and should not eat eggs."},
    {"name": "Cooked fish (boneless)", "words": ["fish", "salmon"], "level": {"all": S},
     "why": "Plain cooked boneless fish is a healthy treat. Avoid raw fish and fish bones."},
    {"name": "Strawberries", "words": ["strawberry", "strawberries"], "level": {"all": S},
     "why": "A sweet treat in small amounts."},
    {"name": "Hay", "words": ["hay", "timothy"], "level": {"all": S},
     "why": "Hay should be most of a rabbit's diet. It keeps their teeth and stomach healthy."},
]

KIND_WORDS = {"cat": ["cat", "cats", "kitten", "kittens", "kitty"],
              "dog": ["dog", "dogs", "puppy", "puppies", "pup"],
              "rabbit": ["rabbit", "rabbits", "bunny", "bunnies"]}
LABELS = {T: "Toxic", C: "Careful", S: "Safe"}
ORDER = {T: 0, C: 1, S: 2}


def pet_kind_in(question, default):
    """Which animal is the question about? The words in the question win, else the selected pet."""
    q = " " + re.sub(r"[^a-z ]", " ", question.lower()) + " "
    for kind, ws in KIND_WORDS.items():
        if any(f" {w} " in q for w in ws):
            return kind
    return default or "dog"


# Phrases that contain a listed word but are NOT about eating it ("milk teeth" are baby teeth)
NOT_FOOD = ["milk teeth", "milk tooth", "orange cat", "orange tabby", "tea cup"]


def check(question, default_kind=None):
    """Look for a food/plant from the list in the question. Returns the most serious match, or None."""
    q = " " + re.sub(r"[^a-z\- ]", " ", question.lower()) + " "
    q = re.sub(r"\s+", " ", q)
    for phrase in NOT_FOOD:
        q = q.replace(phrase, " ")
    kind = pet_kind_in(question, default_kind)
    found = []
    for item in ITEMS:
        hits = [w for w in item["words"] if f" {w} " in q]
        if hits:
            level = item["level"].get(kind, item["level"]["all"])
            found.append({"name": item["name"], "level": level, "label": LABELS[level], "why": item["why"],
                          "kind": kind, "source": "Boop's checked list (FDA, ASPCA guidance)",
                          "match": max(hits, key=len)})
    if not found:
        return None
    # most serious first; if equal, the longest matched words ("tea tree" beats "tea")
    return sorted(found, key=lambda f: (ORDER[f["level"]], -len(f["match"])))[0]
