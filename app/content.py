"""
Small pieces of text and maths the app uses (no AI here, just normal code):
  - greetings that change each time
  - tip of the day (one per day, matched to the pet type)
  - 4 starter questions matched to the pet type and age
  - pet age in human years
  - health timeline: next due date + colour
"""

import random
from datetime import date

GREETINGS = [
    "Hi {name}! How's {pet} today?",
    "Hello {name}! What's {pet} up to?",
    "Welcome back, {name}! Any questions about {pet}?",
    "Hey {name}! How can I help with {pet} today?",
    "Good to see you, {name}! Is {pet} doing well?",
]
GREETINGS_NO_PET = ["Hi {name}! What would you like to know?", "Hello {name}! Ask me anything about pet care."]

TIPS = {
    "cat": [
        "Cats often don't drink enough. A water fountain or a wide bowl away from the food can help.",
        "Lilies are very toxic to cats. Even pollen or water from the vase can harm their kidneys.",
        "Keep the litter box clean. Many cats stop using a dirty box.",
        "Scratching is normal for cats. A scratching post saves your sofa.",
        "Most adult cats don't digest milk well. Fresh water is the best drink.",
        "Brushing your cat helps stop hairballs, especially for long-haired cats.",
        "Play with your cat every day. It keeps them fit and stops boredom.",
    ],
    "dog": [
        "Grapes and raisins can cause kidney failure in dogs, even in small amounts.",
        "Sugar-free gum can contain xylitol, which is very dangerous for dogs.",
        "Daily walks keep dogs healthy and calm. Most dogs need at least one walk a day.",
        "Never leave a dog in a hot car, even for a few minutes.",
        "Chocolate is poisonous to dogs. Dark chocolate is the most dangerous.",
        "Cooked bones can splinter. Don't give cooked bones to your dog.",
        "Brush your dog's teeth a few times a week to keep their gums healthy.",
    ],
    "rabbit": [
        "Hay should be most of a rabbit's diet. It keeps their teeth and stomach healthy.",
        "Rabbits are social. They are happier with a rabbit friend.",
        "Rabbits' teeth never stop growing. Chewing hay keeps them short.",
    ],
    "other": [
        "Fresh water every day is one of the simplest ways to keep any pet healthy.",
        "Regular vet check-ups catch problems early.",
        "Ask your vet which foods are safe for your pet before trying something new.",
    ],
}

STARTERS = {
    "cat": {
        "young": ["When should my kitten get vaccinated?", "How often should I feed my kitten?",
                  "How do I litter train my kitten?", "Can kittens drink milk?"],
        "adult": ["How much should my cat eat?", "Can cats drink milk?",
                  "Which plants are toxic to cats?", "How do I keep my cat's teeth healthy?"],
        "senior": ["How do I care for an older cat?", "Why is my old cat losing weight?",
                   "Which plants are toxic to cats?", "How often should an older cat see a vet?"],
    },
    "dog": {
        "young": ["When should my puppy get vaccinated?", "How do I stop my puppy biting?",
                  "How often should I feed my puppy?", "How do I house train my puppy?"],
        "adult": ["Can dogs eat chocolate?", "How often should I walk my dog?",
                  "Why does my dog eat grass?", "Can dogs eat grapes?"],
        "senior": ["How do I care for a senior dog?", "Why is my old dog sleeping so much?",
                   "Can dogs eat chocolate?", "How often should an older dog see a vet?"],
    },
    "rabbit": {"any": ["What should my rabbit eat?", "Why are my rabbit's teeth so long?",
                       "Can rabbits eat carrots?", "Do rabbits need vaccinations?"]},
    "other": {"any": ["Can my pet eat chocolate?", "How often should my pet see a vet?",
                      "What are signs that my pet is sick?", "What is deworming?"]},
}


def greeting(user_name, pet):
    first = user_name.split()[0]
    if pet:
        return random.choice(GREETINGS).format(name=first, pet=pet["name"])
    return random.choice(GREETINGS_NO_PET).format(name=first)


def tip_of_the_day(kind):
    tips = TIPS.get(kind, TIPS["other"])
    return tips[date.today().toordinal() % len(tips)]          # same tip all day, a new one tomorrow


def starters(pet):
    if pet is None:
        return STARTERS["other"]["any"]
    groups = STARTERS.get(pet["kind"], STARTERS["other"])
    if "any" in groups:
        return groups["any"]
    age = pet["age_years"]
    stage = "young" if age is not None and age < 1 else "senior" if age is not None and age >= 10 else "adult"
    return groups[stage]


def human_years(kind, age):
    """Common rule of thumb for cats and medium dogs: year 1 = 15, year 2 = 24, then +4 (cat) / +5 (dog) a year."""
    if age is None or kind not in ("cat", "dog"):
        return None
    if age <= 1:
        return round(15 * age)
    if age <= 2:
        return round(15 + 9 * (age - 1))
    return round(24 + (4 if kind == "cat" else 5) * (age - 2))


# ---------- Health timeline ----------

def add_months(d, months):
    """2 Sep + 3 months = 2 Dec (and 31 Jan + 1 month = 28/29 Feb)."""
    m = d.month - 1 + months
    year, month = d.year + m // 12, m % 12 + 1
    days_in_month = [31, 29 if year % 4 == 0 and (year % 100 or year % 400 == 0) else 28,
                     31, 30, 31, 30, 31, 31, 30, 31, 30, 31][month - 1]
    return date(year, month, min(d.day, days_in_month))


def health_status(record, today=None):
    """next_due = last_date + repeat_every. Colour: red = due within a week (or late), amber = within a month."""
    today = today or date.today()
    last = date.fromisoformat(record["last_date"])
    if not record["repeat_months"]:
        return {"next_due": None, "label": "Done", "colour": "grey", "days": None}
    due = add_months(last, record["repeat_months"])
    days = (due - today).days
    if days < 0:
        label, colour = f"Overdue by {-days} day{'s' if days != -1 else ''}", "red"
    elif days == 0:
        label, colour = "Due today", "red"
    elif days <= 7:
        label, colour = f"Due in {days} day{'s' if days != 1 else ''}", "red"
    elif days <= 31:
        label, colour = f"Due {due.day} {due.strftime('%b')}", "amber"
    else:
        label, colour = f"Due {due.strftime('%b %Y')}", "grey"
    return {"next_due": due.isoformat(), "label": label, "colour": colour, "days": days}
