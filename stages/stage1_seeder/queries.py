"""Search queries for find_urls.py, built from craft x project type x difficulty."""

import random
from itertools import cycle

PROJECTS = {
    "crochet": [
        "amigurumi", "blanket", "cardigan", "hat", "granny square", "tote bag", "shawl",
        "top", "scarf", "baby booties", "dishcloth", "pillow", "market bag", "toy",
    ],
    "knitting": [
        "socks", "sweater", "hat", "scarf", "shawl", "mittens", "blanket", "cowl",
        "cardigan", "baby sweater", "dishcloth", "toy", "vest", "headband",
    ],
    "sewing": [
        "tote bag", "skirt", "dress", "zipper pouch", "top", "pajama pants", "apron",
        "baby clothes", "pillow cover", "jacket", "scrunchie", "backpack",
    ],
    "quilting": [
        "baby quilt", "quilt block", "table runner", "throw quilt", "mini quilt", "jelly roll quilt",
        "fat quarter quilt", "placemat", "quilted pillow", "wall hanging",
    ],
    "embroidery": [
        "flower", "sampler", "hoop art", "alphabet", "animal", "botanical", "landscape",
        "lettering", "mushroom", "bird", "sashiko",
    ],
}

DIFFICULTIES = ["beginner", "easy", "intermediate", "advanced"]


def build_queries(crafts: list[str], count: int, paid_share: float, rng: random.Random | None = None) -> list[str]:
    rng = rng or random.Random()
    projects = {craft: rng.sample(PROJECTS[craft], len(PROJECTS[craft])) for craft in crafts}

    queries: list[str] = []
    for craft, index in zip(cycle(crafts), range(count)):
        # Every project type is used once before any repeats; exact duplicate queries are dropped.
        round_number = index // len(crafts)
        project = projects[craft][round_number % len(projects[craft])]
        difficulty = rng.choice(DIFFICULTIES)
        # Spreads paid queries evenly within each craft: at 0.5 every craft alternates free, paid, free...
        paid = int((round_number + 1) * paid_share) > int(round_number * paid_share)
        if paid:
            queries.append(f"buy {difficulty} {craft} {project} pattern pdf")
        else:
            queries.append(f"free {difficulty} {craft} {project} pattern")
    return list(dict.fromkeys(queries))
