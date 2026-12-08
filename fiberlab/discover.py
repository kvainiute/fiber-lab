"""Stage 2 fallback: look for patterns outside our catalogue (Ravelry, web search) and add what we find."""

import fcntl
from concurrent.futures import ThreadPoolExecutor
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Literal
from datetime import datetime, timezone

import anthropic
from anthropic import Anthropic
from pydantic import BaseModel

from fiberlab.extract import extract_page
from fiberlab.fetch import allowed_by_robots, make_client
from fiberlab.ravelry import CRAFTS, fetch_details, make_api_client, to_record
from fiberlab.schemas import SeededPattern
from fiberlab.search import PATTERNS_FILE, add_to_index
from fiberlab.visual import describe_pattern_photo
from fiberlab.llm import answer_structured
from fiberlab.websearch import BLOCKED_SEARCH_DOMAINS, search, worth_classifying

RAVELRY_RESULTS = 5
WEB_RESULTS = 5
ETSY_RESULTS = 3
VIDEO_RESULTS = 3
PAGE_DELAY = 2.0

_write_lock = threading.Lock()


@contextmanager
def patterns_file_lock() -> Iterator[None]:
    """Holds every writer of patterns.jsonl off, across threads and separate processes (chat app, scripts)."""
    with _write_lock, open(PATTERNS_FILE.with_suffix(".lock"), "w") as lock_file:
        fcntl.flock(lock_file, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(lock_file, fcntl.LOCK_UN)


@dataclass
class Found:
    ravelry: list[SeededPattern] = field(default_factory=list)
    web: dict[str, str] = field(default_factory=dict)  # url -> title; pages are extracted later
    links: dict[str, str] = field(default_factory=dict)  # url -> title; Etsy and YouTube, never fetched or stored

    def for_claude(self) -> list[dict]:
        found = [{
            "title": record.info.title,
            "url": record.source_url,
            "source": "ravelry",
            "craft": record.info.craft,
            "item_type": record.info.item_type,
            "difficulty": record.info.difficulty,
            "yarn_weight": record.info.yarn_weight,
            "price": "free" if record.info.is_free else f"{record.info.price} {record.info.currency}" if record.info.price else "unknown",
            "description": record.info.summary,
            "image_url": record.image_url,
        } for record in self.ravelry]
        found += [{"title": title, "url": url, "source": "web search, details not checked"} for url, title in self.web.items()]
        found += [{"title": title, "url": url, "source": link_label(url)} for url, title in self.links.items()]
        return found


def _known() -> tuple[set[str], set[int]]:
    urls, ravelry_ids = set(), set()
    if PATTERNS_FILE.exists():
        for line in PATTERNS_FILE.read_text(encoding="utf-8").splitlines():
            if line.strip():
                record = SeededPattern.model_validate_json(line)
                urls.add(record.source_url)
                if record.ravelry:
                    ravelry_ids.add(record.ravelry.ravelry_id)
    return urls, ravelry_ids


def search_ravelry(query: str, craft: str | None) -> list[SeededPattern]:
    if craft and craft not in CRAFTS:
        return []  # Ravelry only has knitting and crochet
    params = {"query": query, "sort": "best", "page_size": RAVELRY_RESULTS}
    if craft:
        params["craft"] = craft
    with make_api_client() as api:
        data = api.get("/patterns/search.json", params=params).raise_for_status().json()
        details = fetch_details(api, [pattern["id"] for pattern in data["patterns"]], delay=0)
    fetched_at = datetime.now(timezone.utc).isoformat()
    return [to_record(pattern, fetched_at) for pattern in details]


CRAFT_WORDS = {"sewing": "sewing pattern", "knitting": "knitting pattern", "crochet": "crochet pattern",
               "quilting": "quilt pattern", "embroidery": "embroidery pattern"}

KIND_INSTRUCTIONS = """You label web search results for makers looking for patterns. Judge each from its URL and title:
- "pattern": one specific pattern or a free tutorial for making one item.
- "technique": a tutorial teaching a technique (e.g. how to sew shirring).
- "other": a shop or listing selling finished items (clothes, bags, home decor), a roundup of many
  patterns, a category page, or anything else. Clothing shops often use "pattern" for prints: a product
  page with no word like "sewing pattern", "PDF", "tutorial" or "how to" is usually a finished item."""


class ResultKind(BaseModel):
    number: int
    kind: Literal["pattern", "technique", "other"]


class ResultKinds(BaseModel):
    results: list[ResultKind]


def keep_patterns(llm: Anthropic, model: str, results: dict[str, str]) -> dict[str, str]:
    """Drops shops selling finished items, roundups and the like, before anyone is shown them."""
    items = list(results.items())
    lines = "\n".join(f"{number} | {url} | {title}" for number, (url, title) in enumerate(items))
    try:
        kinds, _, _ = answer_structured(llm, model, KIND_INSTRUCTIONS, lines, ResultKinds, max_tokens=4096)
    except ValueError:
        return results  # a cut-off answer: better unfiltered results than none
    keep = {kind.number for kind in kinds.results if kind.kind != "other"}
    return {url: title for number, (url, title) in enumerate(items) if number in keep}


def is_etsy_listing(url: str) -> bool:
    return "etsy.com" in url and "/listing/" in url


def is_etsy_market(url: str) -> bool:
    return "etsy.com/market/" in url


def is_video(url: str) -> bool:
    return any(part in url for part in ("youtube.com/watch", "youtube.com/shorts/", "youtu.be/"))


def link_label(url: str) -> str:
    if is_video(url):
        return "YouTube video: link only, judged by its title, not watched"
    if is_etsy_market(url):
        return "Etsy search page: browse many listings"
    return "Etsy listing: link only, details not checked"


ETSY_MARKET_PAGES = 2


def search_web(llm: Anthropic, model: str, query: str, craft: str | None = None) -> tuple[dict[str, str], dict[str, str]]:
    """Returns (pattern pages we may fetch and add, Etsy and YouTube results to show as links only)."""
    if not any(word in query.lower() for word in ("pattern", "tutorial")):
        query = f"{query} {CRAFT_WORDS.get(craft, 'pattern')}"
    with ThreadPoolExecutor(3) as pool:
        others = pool.submit(search, llm, model, query, blocked_domains=BLOCKED_SEARCH_DOMAINS)
        on_etsy = pool.submit(search, llm, model, f"{query} pdf", allowed_domains=["etsy.com"])
        on_youtube = pool.submit(search, llm, model, query.replace("pattern", "tutorial"), allowed_domains=["youtube.com"])
        results, etsy_results = others.result()[0], on_etsy.result()[0]
        results |= {url: title for url, title in on_youtube.result()[0].items() if is_video(url)}
    # Etsy's search pages ("Sewing Pattern Ruched Top - Etsy") are what the index mostly holds for Etsy.
    etsy = {url: title for url, title in etsy_results.items()
            if is_etsy_market(url) and "pattern" in title.lower() and "?page=" not in url}
    etsy = dict(list(etsy.items())[:ETSY_MARKET_PAGES])
    results |= {url: title for url, title in etsy_results.items() if is_etsy_listing(url)}
    results = {url: title for url, title in results.items() if worth_classifying(url) or is_etsy_listing(url) or is_video(url)}
    if not results:
        return {}, etsy
    web, listings, videos = {}, {}, {}
    with make_client() as http:
        for url, title in keep_patterns(llm, model, results).items():
            if is_video(url):
                if len(videos) < VIDEO_RESULTS:
                    videos[url] = title
            elif is_etsy_listing(url):
                if len(listings) < ETSY_RESULTS:
                    listings[url] = title
            elif len(web) < WEB_RESULTS and allowed_by_robots(url, http):
                web[url] = title
    return web, listings | etsy | videos


def find_more_patterns(llm: Anthropic, model: str, query: str, craft: str | None) -> Found:
    known_urls, known_ids = _known()
    found = Found()
    found.ravelry = [record for record in search_ravelry(query, craft)
                     if record.ravelry.ravelry_id not in known_ids and record.source_url not in known_urls]
    web, found.links = search_web(llm, model, query, craft)
    found.web = {url: title for url, title in web.items() if url not in known_urls}
    return found


def add_patterns(records: list[SeededPattern]) -> int:
    """Appends new records to patterns.jsonl and the search index. Returns how many pattern pages were added."""
    with patterns_file_lock():
        known_urls, known_ids = _known()
        new: dict[str, SeededPattern] = {}
        for record in records:
            if record.source_url in known_urls or (record.ravelry and record.ravelry.ravelry_id in known_ids):
                continue
            record.added_by = "chat"
            new[record.source_url] = record
        with PATTERNS_FILE.open("a", encoding="utf-8") as file:
            for record in new.values():
                file.write(record.model_dump_json() + "\n")
        # Non-pattern pages (roundups, shop indexes) stay in the file so we never pay to extract them again.
        patterns = [record for record in new.values() if record.info.is_pattern_page]
        add_to_index(patterns)
        return len(patterns)


def add_found(found: Found, llm: Anthropic, model: str) -> int:
    """Extracts the web pages (slow: one fetch and one Claude call each) and adds everything."""
    records = list(found.ravelry)
    with make_client() as http:
        for number, url in enumerate(found.web):
            if number:
                time.sleep(PAGE_DELAY)
            if record := extract_page(url, http, llm, model):
                records.append(record)
    for record in records:
        describe_photo(record, llm, model)
    return add_patterns(records)


def describe_photo(record: SeededPattern, llm: Anthropic, model: str) -> None:
    if not record.image_url or not record.info.is_pattern_page:
        return
    try:
        description = describe_pattern_photo(llm, model, record.info.title or "", record.image_url)
    except (anthropic.BadRequestError, ValueError):
        return  # photo not fetchable, or a cut-off answer; the record still works without a description
    record.photo_description = description.description
    record.photo_shows_item = description.shows_item
