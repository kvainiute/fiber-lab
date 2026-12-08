"""Group free-text item types ("cat ear beanie", "shawl / wrap") into a few kinds (hat, scarf...)."""

import re

# First match wins, so specific phrases come before general ones ("pajama top" before "top").
# Words match at the start of a word only: "top" must not match "laptop".
KIND_RULES = [
    ("sleepwear", ("pajama",)),
    ("headband", ("headband", "ear warmer")),
    ("hat", ("hat", "beanie", "bonnet", "brimmed", "toque")),
    ("socks and slippers", ("sock", "slipper", "mid-calf")),
    ("mittens", ("mitten", "glove")),
    ("apron", ("apron",)),
    ("jacket", ("jacket", "coat")),
    ("dress", ("dress",)),
    ("top or sweater", ("pullover", "sweater", "cardigan", "vest", "top", "tee", "t-shirt", "hoodie", "blouse")),
    ("scarf, shawl or cowl", ("scarf", "shawl", "wrap", "cowl", "kerchief", "cape")),
    ("blanket or quilt", ("blanket", "throw", "bedspread", "quilt")),
    ("bag or pouch", ("bag", "tote", "pouch", "purse", "wristlet", "backpack", "rucksack", "drawstring", "travel case")),
    ("toy", ("amigurumi", "animal", "toy", "plush", "plant", "easter egg")),
    ("embroidery design", ("embroider", "wall hanging", "hoop")),
    ("home and kitchen", ("dishcloth", "scrubbie", "hot pad", "towel", "cosy", "coaster", "cover", "warmer", "pillow",
                          "doily", "container", "holder", "organizer")),
]


def kind_of(item_type: str | None) -> str:
    text = (item_type or "").lower()
    return next((kind for kind, words in KIND_RULES if any(re.search(rf"\b{word}", text) for word in words)), "other")
