"""Stage 2: the tools Claude can call in the maker assistant chat."""

import json
import re
import statistics
from dataclasses import dataclass
from functools import cache
from typing import Literal

from pydantic import BaseModel, Field, ValidationError

from fiberlab.config import load_settings
from fiberlab.discover import Found, find_more_patterns
from fiberlab.kinds import KIND_RULES, kind_of
from fiberlab.llm import make_llm_client
from fiberlab.schemas import Craft, Difficulty, Fabric, YarnWeight
from fiberlab.search import load_records, search_patterns

Kind = Literal[tuple(kind for kind, _ in KIND_RULES)]


class SearchInput(BaseModel):
    query: str = Field(description='Catalogue style, e.g. "knitting pattern for a ribbed beanie". Leave out colours.')
    craft: Craft | None = Field(default=None, description="Hard filter. Only when the user names the craft.")
    is_free: bool | None = Field(default=None, description="Hard filter. Only when the user asks for free patterns.")
    max_price: float | None = Field(default=None, description="Hard filter. Only when the user gives a number.")
    difficulty: Difficulty | None = Field(default=None, description="Preference: ranks matches higher.")
    yarn_weight: YarnWeight | None = Field(default=None, description="Preference.")
    fabric: Fabric | None = Field(default=None, description="Preference.")


class FindMoreInput(BaseModel):
    query: str = Field(description='2-5 keywords naming the item, e.g. "crochet shoulder bag fringe". Ravelry matches every word.')
    craft: Craft | None = Field(default=None, description="The craft, if known.")


class ConvertInput(BaseModel):
    text: str
    direction: Literal["us_to_uk", "uk_to_us"]


class YarnInput(BaseModel):
    item_kind: Kind
    yarn_weight: YarnWeight


def search_tool(arguments: SearchInput) -> list[dict]:
    results = search_patterns(k=6, **arguments.model_dump(exclude_none=True))
    found = []
    for result in results:
        meta = result.metadata
        price = "free" if meta.get("is_free") else f"{meta['price']} {meta.get('currency', '')}".strip() if "price" in meta else "unknown"
        found.append({
            "title": result.title,
            "url": result.url,
            "price": price,
            "craft": meta.get("craft"),
            "difficulty": meta.get("difficulty"),
            "sizes": meta.get("sizes"),
            "similarity": round(result.similarity, 2),
            "matches_preferences": result.matched,
            "description": result.text[:400],
            "looks_like": meta.get("looks_like"),
            "image_url": meta.get("image_url"),
        })
    return found


# Order matters only for the reader: replacement happens in one pass, so "sc" -> "dc" can never be
# converted again into "tr" by the next rule.
US_TO_UK = {
    "single crochet": "double crochet",
    "half double crochet": "half treble crochet",
    "double crochet": "treble crochet",
    "treble crochet": "double treble crochet",
    "double treble crochet": "triple treble crochet",
    "sc": "dc",
    "hdc": "htr",
    "dc": "tr",
    "tr": "dtr",
    "dtr": "trtr",
    "sl st": "ss",
    "skip": "miss",
    "yarn over": "yarn round hook",
    "yo": "yrh",
    "gauge": "tension",
}
UK_TO_US = {uk: us for us, uk in US_TO_UK.items()}


def convert_terms(arguments: ConvertInput) -> str:
    table = US_TO_UK if arguments.direction == "us_to_uk" else UK_TO_US
    # Longest terms first, so "half double crochet" wins over "double crochet" at the same position.
    alternatives = "|".join(re.escape(term) for term in sorted(table, key=len, reverse=True))
    # Abbreviations may carry a count or decrease suffix: "sc2tog", "3dc", "dcs".
    pattern = re.compile(rf"\b(\d*)({alternatives})(\d*tog|s)?\b", re.IGNORECASE)

    def replace(match: re.Match) -> str:
        term = match.group(2)
        converted = table[term.lower()]
        if term.isupper():
            converted = converted.upper()
        elif term[0].isupper():
            converted = converted[0].upper() + converted[1:]
        return f"{match.group(1)}{converted}{match.group(3) or ''}"

    return pattern.sub(replace, arguments.text)


@cache
def _llm():
    settings = load_settings()
    return make_llm_client(settings), settings.model


def find_more_tool(arguments: FindMoreInput) -> Found:
    llm, model = _llm()
    return find_more_patterns(llm, model, arguments.query, arguments.craft)


MIN_PATTERNS_FOR_ESTIMATE = 3


def yarn_needed(arguments: YarnInput) -> dict:
    yardages = [
        record.ravelry.yardage
        for record in load_records()
        if record.ravelry and record.ravelry.yardage
        and record.info.yarn_weight == arguments.yarn_weight
        and kind_of(record.info.item_type) == arguments.item_kind
    ]
    if len(yardages) < MIN_PATTERNS_FOR_ESTIMATE:
        return {
            "estimate": None,
            "reason": f"Only {len(yardages)} {arguments.item_kind} patterns in {arguments.yarn_weight} with yardage in our catalogue; too few to estimate.",
        }
    median = statistics.median(yardages)
    return {
        "based_on_patterns": len(yardages),
        "yards_min": min(yardages),
        "yards_median": median,
        "yards_max": max(yardages),
        "metres_median": round(median * 0.9144),
        "note": "From designers' Ravelry listings; these usually give the smallest size, so larger sizes need more.",
    }


TOOLS = [
    {
        "name": "search_patterns",
        "description": "Search our pattern catalogue. Returns up to 6 patterns with title, url, price, a short description "
                       "and similarity (how close the text is to your query: about 0.85+ is usually a close match, "
                       "below about 0.75 usually means nothing close). Only recommend patterns returned by a search tool, "
                       "and always include their url.",
        "input_schema": SearchInput.model_json_schema(),
    },
    {
        "name": "find_more_patterns",
        "description": "Search outside our catalogue (Ravelry for knitting and crochet, plus a web search) when search_patterns "
                       "found nothing that makes the same kind of item, or no tutorial for a technique the user needs "
                       "(query e.g. 'reverse applique mesh tutorial'). Slower; use it only after search_patterns. "
                       "Results marked 'web search, details not checked' are only a title and link: they may be roundups "
                       "or shops selling finished items, so recommend one only if its title and url look like a single "
                       "pattern, and say it is unchecked. 'Etsy listing' results are links to Etsy shops: fine to "
                       "recommend when the title says it is a pattern (PDF, sewing pattern), never a finished item. 'Etsy search "
                       "page' results are Etsy's own search pages: offer one as a place to browse more, not as a pattern. "
                       "'YouTube video' results are judged only by their title: recommend one as a video tutorial, "
                       "mostly for techniques, and say you haven't watched it. "
                       "Found patterns, except Etsy and YouTube links, are added to our catalogue afterwards.",
        "input_schema": FindMoreInput.model_json_schema(),
    },
    {
        "name": "convert_terms",
        "description": "Convert crochet terms in a piece of pattern text between US and UK terminology (sc vs dc etc.). "
                       "Use it whenever the user asks to translate terms; don't convert them yourself.",
        "input_schema": ConvertInput.model_json_schema(),
    },
    {
        "name": "yarn_needed",
        "description": "Estimate yardage for a kind of item from similar patterns in our catalogue. "
                       "Returns a range and median, or no estimate when there is too little data.",
        "input_schema": YarnInput.model_json_schema(),
    },
]

_RUNNERS = {
    "search_patterns": (SearchInput, search_tool),
    "find_more_patterns": (FindMoreInput, find_more_tool),
    "convert_terms": (ConvertInput, convert_terms),
    "yarn_needed": (YarnInput, yarn_needed),
}


@dataclass
class ToolOutcome:
    text: str
    is_error: bool = False
    found: Found | None = None  # set by find_more_patterns, so the app can add the patterns after answering
    candidates: list[dict] | None = None  # patterns a search returned, with image_url, for the visual check


def _for_claude(items: list[dict]) -> str:
    # Claude never needs photo links: it could repeat them as if they were pattern pages.
    return json.dumps([{key: value for key, value in item.items() if key != "image_url"} for item in items], ensure_ascii=False)


def run_tool(name: str, raw_input: dict) -> ToolOutcome:
    if name not in _RUNNERS:
        return ToolOutcome(f"Unknown tool: {name}", is_error=True)
    model, function = _RUNNERS[name]
    try:
        arguments = model.model_validate(raw_input)
    except ValidationError as error:
        return ToolOutcome(f"Invalid input: {error}", is_error=True)
    result = function(arguments)
    if isinstance(result, Found):
        items = result.for_claude()
        return ToolOutcome(_for_claude(items) if items else "Nothing new found outside our catalogue.",
                           found=result, candidates=items)
    if name == "search_patterns":
        return ToolOutcome(_for_claude(result), candidates=result)
    return ToolOutcome(json.dumps(result, ensure_ascii=False))
