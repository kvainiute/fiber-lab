"""The shape of a pattern record. The LLM must return exactly this shape.

Pydantic turns these classes into a JSON Schema we can show the model,
and then checks the model's answer against the same classes.
"""

# Literal["a", "b"] means "only these exact strings are allowed".
# Fixed choices make the data filterable later (Stage 5 search, Stage 6 pricing).
from typing import Literal

# BaseModel gives validation; Field adds a description that the LLM reads in the schema.
from pydantic import BaseModel, Field

Craft = Literal["crochet", "knitting", "sewing", "quilting", "embroidery", "other"]

# Standard yarn weight names (Craft Yarn Council), plus two escape hatches,
# so the model never has to guess: "not_applicable" for sewing, "unknown" if not stated.
YarnWeight = Literal[
    "lace", "fingering", "sport", "dk", "worsted", "aran",
    "bulky", "super_bulky", "jumbo", "not_applicable", "unknown",
]

Difficulty = Literal["beginner", "easy", "intermediate", "advanced", "unknown"]

# The sewing counterpart of yarn weight. "woven_any" / "knit_any" cover pages that only say
# "light to medium wovens" or "stretch knits" without naming a fabric.
Fabric = Literal[
    "woven_any", "knit_any", "cotton", "quilting_cotton", "linen", "silk", "wool", "rayon_viscose",
    "polyester", "denim", "canvas", "twill", "corduroy", "velvet", "satin", "chiffon", "double_gauze",
    "flannel", "jersey", "french_terry", "fleece", "ponte", "rib_knit", "swimwear_lycra", "tulle",
    "faux_leather", "felt", "aida", "other",
]


class PatternInfo(BaseModel):
    """What we extract from one pattern page."""

    # A guard rail: category pages and blog indexes are not single patterns,
    # and we want the model to say so instead of inventing a pattern.
    is_pattern_page: bool = Field(
        description="True only if the page describes one specific pattern."
    )
    title: str | None = Field(description="Pattern name as written on the page.")
    designer: str | None = Field(description="Designer or brand name, if stated.")
    craft: Craft
    item_type: str | None = Field(
        description="What gets made, in 1-3 lowercase words, e.g. 'cardigan', 'amigurumi', 'tote bag'."
    )
    difficulty: Difficulty
    yarn_weight: YarnWeight
    # list[float] because many patterns use several sizes (e.g. 4.0 and 5.0 mm).
    hook_or_needle_mm: list[float] = Field(
        description="Hook or needle sizes in millimetres. Empty list if not stated."
    )
    # Defaults keep records saved before these fields existed (and Ravelry ones) loadable.
    fabrics: list[Fabric] = Field(
        default=[],
        description="Fabrics the pattern recommends (sewing, quilting, embroidery). Empty list for yarn crafts or if not stated.",
    )
    fabric_needed_m: float | None = Field(
        default=None,
        description="Fabric needed in metres for the largest size; convert yards (1 yd = 0.9144 m). Null if not stated.",
    )
    notions: list[str] = Field(
        default=[],
        description="Supplies besides the main fabric or yarn, short and lowercase, e.g. 'invisible zipper', '25mm elastic', 'stitch markers'.",
    )
    sizes: str | None = Field(
        default=None,
        description="Size range as stated, e.g. 'XS-4XL', 'baby to adult', '150 x 200 cm'. Null if not stated or one size.",
    )
    is_free: bool | None = Field(description="True if free, False if paid, null if unclear.")
    price: float | None = Field(description="Price as a number without currency symbol, null if free or unclear.")
    currency: str | None = Field(description="Three-letter currency code like 'USD' or 'EUR', null if no price.")
    tags: list[str] = Field(
        description="Up to 8 short lowercase tags a maker would search for, e.g. 'top-down', 'seamless'."
    )
    # "in your own words" matters: we store a description, not copied pattern text.
    summary: str = Field(
        description="One or two neutral sentences describing the finished item, in your own words."
    )


class RavelryExtras(BaseModel):
    """Extra numbers only the Ravelry API has; useful price-model features in Stage 6."""

    ravelry_id: int
    ravelry_url: str
    difficulty_average: float | None
    difficulty_count: int
    rating_average: float | None
    projects_count: int
    favorites_count: int
    yardage: int | None
    sizes_available: str | None
    published: str | None


class SeededPattern(BaseModel):
    """One line in data/patterns.jsonl: the extracted info plus where it came from."""

    source_url: str      # always keep the link, so the app credits and sends traffic to the designer
    fetched_at: str      # ISO timestamp, so you know how fresh the data is
    model: str           # which model extracted it ("ravelry-api" when it came straight from Ravelry)
    info: PatternInfo
    ravelry: RavelryExtras | None = None
    price_source: str | None = None   # "metadata", "llm" or "ravelry-api": how far to trust the price
    image_url: str | None = None      # the designer's own published photo; we link to it, never store a copy
    added_by: str | None = None       # "chat" when the Stage 2 fallback search found it, so those can be audited
    photo_description: str | None = None  # what image_url shows, written by Claude (stage2_assistant/describe_photos.py)
    photo_shows_item: bool | None = None  # False when image_url is a logo, banner or another item
