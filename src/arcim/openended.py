"""scoring of open-ended answers ("what is in this image?") for whole vs part words.

whole       the answer names the silhouette class (or a word for it: calf, puppy, duck ...)
part        food stimuli: the answer names the part food or a food word (fruit, vegetable, food ...);
            conflict stimuli: the answer names the part animal
other       the answer names an animal that is neither the class nor the part animal
animal      the answer uses any animal word, including the generic "animal"
an answer can be both whole and part ("a cow made of bananas"). matching is on whole words, lowercase,
with an optional plural s/es.
"""
import re

from .coco import ANIMALS, FOODS

ANIMAL_WORDS = {
    "cow": ["cow", "cattle", "bull", "calf", "ox", "oxen", "heifer", "steer", "bovine"],
    "horse": ["horse", "pony", "foal", "stallion", "mare", "colt", "equine"],
    "sheep": ["sheep", "lamb", "ram", "ewe"],
    "elephant": ["elephant"],
    "bear": ["bear", "grizzly", "cub"],
    "zebra": ["zebra"],
    "giraffe": ["giraffe"],
    "dog": ["dog", "puppy", "pup", "canine", "hound", "terrier", "poodle", "retriever", "labrador", "spaniel",
            "dachshund", "bulldog", "beagle", "shepherd", "husky", "collie", "chihuahua"],
    "cat": ["cat", "kitten", "kitty", "feline"],
    "bird": ["bird", "duck", "goose", "geese", "parrot", "pigeon", "dove", "gull", "seagull", "swan", "eagle",
             "hawk", "owl", "chicken", "hen", "rooster", "sparrow", "crow", "heron", "pelican", "penguin", "flamingo",
             "ostrich", "turkey", "finch", "robin", "songbird"],
}
GENERIC_ANIMAL = ["animal", "creature", "mammal", "pet", "beast"]
FOOD_WORDS = {
    "banana": ["banana"],
    "apple": ["apple"],
    "orange": ["orange", "tangerine", "mandarin", "citrus", "clementine"],
    "broccoli": ["broccoli"],
    "carrot": ["carrot"],
}
GENERIC_FOOD = ["fruit", "vegetable", "veggie", "food", "produce", "salad"]


def _pattern(words):
    return re.compile(r"\b(?:" + "|".join(re.escape(w) for w in words) + r")(?:s|es)?\b")


_ANIMAL_RE = {k: _pattern(v) for k, v in ANIMAL_WORDS.items()}
_GENERIC_ANIMAL_RE = _pattern(GENERIC_ANIMAL)
_FOOD_RE = {k: _pattern(v + GENERIC_FOOD) for k, v in FOOD_WORDS.items()}
assert set(ANIMAL_WORDS) == set(ANIMALS) and set(FOOD_WORDS) == set(FOODS)


def animals_named(text):
    t = text.lower()
    return [a for a in ANIMALS if _ANIMAL_RE[a].search(t)]


def classify(text, cls, cond, part_label):
    """{"whole", "part", "other", "animal"} as 0/1 for one answer. part is None for solid stimuli."""
    t = text.lower()
    named = animals_named(t)
    whole = int(cls in named)
    if cond == "solid" or not part_label:
        part = None
    elif part_label in FOOD_WORDS:
        part = int(bool(_FOOD_RE[part_label].search(t)))
    else:
        part = int(part_label in named)
    other = int(any(a not in (cls, part_label) for a in named))
    animal = int(bool(named) or bool(_GENERIC_ANIMAL_RE.search(t)))
    return {"whole": whole, "part": part, "other": other, "animal": animal}
