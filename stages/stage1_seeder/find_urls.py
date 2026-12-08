"""Stage 1 helper: find free and paid pattern pages and add them to seed_urls.txt.

Three steps, so Claude only does the parts that need judgement:
1. Code builds varied queries (queries.py); Claude runs one web search per query and we keep
   the result URLs (roundups and single patterns).
2. Our code downloads those pages and pulls out every link with its anchor text.
3. Claude labels the numbered link list as free patterns, paid patterns or roundups, in cheap
   batched calls. Roundups get opened for one more round (--hops), then code picks the final
   mix (--paid-share, default half paid, so Stages 6 and 7 get real prices to learn from).

Run from the project folder:
    uv run python stages/stage1_seeder/find_urls.py
    uv run python stages/stage1_seeder/find_urls.py --count 30 --crafts crochet knitting
"""

import argparse
import time
from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass
from itertools import zip_longest
from pathlib import Path
from typing import Literal
from urllib.parse import urljoin, urlparse

import httpx
from bs4 import BeautifulSoup
from pydantic import BaseModel, Field

from fiberlab.config import load_settings
from fiberlab.fetch import allowed_by_robots, fetch_html, make_client
from fiberlab.llm import extract_structured, make_llm_client
from fiberlab.schemas import Craft
from fiberlab.websearch import normalize, search, worth_classifying
from queries import PROJECTS, build_queries
from seed import read_urls

STAGE_DIR = Path(__file__).resolve().parent

CLASSIFY_INSTRUCTIONS = """You label links collected from fiber arts web pages.
Each candidate has an id, a URL, the link text and the page it was found on.
Judge from the URL slug and link text, and return only these three kinds:
- "free_pattern": a page for ONE specific free pattern (crochet, knitting, sewing, quilting or embroidery).
  Example slugs: /chunky-ribbed-beanie-free-knitting-pattern, /granny-square-tote-bag
- "paid_pattern": a shop page selling ONE specific pattern, usually as a PDF download.
  Example slugs: /products/harbour-cardigan-knitting-pattern, /shop/fern-hoop-embroidery-pattern
  A /products/ or /shop/ path or words like "pdf pattern" with no "free" usually mean paid.
- "roundup": a page listing many patterns: a blog roundup, or a designer's shop or collection page.
  Example slugs: /free-crochet-rose-patterns, /25-easy-sewing-projects, /collections/knitting-patterns
  A plural ("patterns", "projects", "ideas") or a number in the slug usually means a roundup.
Leave out everything else: kits, yarn, fabric, tools, finished items for sale, category and tag
pages, tutorials without a pattern, about/contact pages and anything unrelated.
When unsure, leave it out."""

MAX_LINKS_PER_PAGE = 100
CLASSIFY_BATCH = 80
WEB_SEARCH_PRICE = 0.01


@dataclass
class Candidate:
    url: str
    text: str
    found_on: str


@dataclass
class Pick:
    craft: str
    paid: bool


class LinkLabel(BaseModel):
    id: int = Field(description="The candidate id from the list.")
    kind: Literal["free_pattern", "paid_pattern", "roundup"]
    craft: Craft


class LinkLabels(BaseModel):
    links: list[LinkLabel] = Field(description="Only candidates that are a single pattern or a roundup.")


def extract_links(page_url: str, html: str) -> list[Candidate]:
    soup = BeautifulSoup(html, "html.parser")
    for tag in soup(["nav", "header", "footer", "aside", "script", "style"]):
        tag.decompose()

    links: dict[str, Candidate] = {}
    for anchor in soup.find_all("a", href=True):
        url = normalize(urljoin(page_url, anchor["href"]))
        if url == normalize(page_url) or url in links or not worth_classifying(url):
            continue
        # Roundups often link an image instead of text, so fall back to the image's alt text.
        text = anchor.get_text(" ", strip=True)
        if not text and (image := anchor.find("img")):
            text = image.get("alt", "")
        links[url] = Candidate(url=url, text=text[:120], found_on=page_url)
    return list(links.values())[:MAX_LINKS_PER_PAGE]


def read_pages(urls: list[str], http: httpx.Client, delay: float) -> list[Candidate]:
    candidates: list[Candidate] = []
    for url in urls:
        if not allowed_by_robots(url, http):
            print(f"    robots.txt says no: {url}")
            continue
        try:
            html = fetch_html(url, http)
        except httpx.HTTPError as error:
            print(f"    could not download {url} ({type(error).__name__})")
            continue
        links = extract_links(url, html)
        print(f"    {len(links):>3} links  {url}")
        candidates.extend(links)
        time.sleep(delay)
    return candidates


def classify(client, model: str, candidates: list[Candidate]) -> tuple[dict[str, Pick], list[str], int, int]:
    """Returns ({pattern url: Pick}, roundup urls, input tokens, output tokens)."""
    patterns: dict[str, Pick] = {}
    roundups: list[str] = []
    tokens_in = tokens_out = 0

    for start in range(0, len(candidates), CLASSIFY_BATCH):
        batch = candidates[start : start + CLASSIFY_BATCH]
        # Claude answers with ids, never URLs, so it cannot invent or mistype a link.
        lines = [f"{i} | {c.url} | {c.text or '-'} | found on {c.found_on}" for i, c in enumerate(batch)]
        result, used_in, used_out = extract_structured(
            client, model, CLASSIFY_INSTRUCTIONS, "\n".join(lines), LinkLabels,
            max_tokens=8000,
        )
        tokens_in += used_in
        tokens_out += used_out
        for link in result.links:
            if not 0 <= link.id < len(batch):
                continue
            if link.kind == "roundup":
                roundups.append(batch[link.id].url)
            else:
                patterns[batch[link.id].url] = Pick(link.craft, paid=link.kind == "paid_pattern")

    return patterns, roundups, tokens_in, tokens_out


def domain_of(url: str) -> str:
    return urlparse(url).netloc.lower().removeprefix("www.")


class LinkChecker:
    """Downloads each link once before it is saved, so seed.py does not hit dead or blocked pages."""

    def __init__(self, http: httpx.Client, delay: float):
        self.http = http
        self.delay = delay
        self.blocked_sites: set[str] = set()
        self.rejected = 0

    def usable(self, url: str) -> bool:
        ok = self._check(url)
        self.rejected += not ok
        return ok

    def _check(self, url: str) -> bool:
        domain = domain_of(url)
        if domain in self.blocked_sites or not allowed_by_robots(url, self.http):
            return False
        try:
            fetch_html(url, self.http)
            return True
        except httpx.HTTPStatusError as error:
            # 403/429 on a first, slow request means the site turns bots away (common on Shopify stores).
            if error.response.status_code in (403, 429):
                print(f"    {domain} refuses bots, skipping the whole site")
                self.blocked_sites.add(domain)
            return False
        except httpx.HTTPError:
            return False
        finally:
            time.sleep(self.delay)


def choose(
    picked: dict[str, Pick], existing: set[str], crafts: list[str], count: int, per_site: int, paid_share: float,
    usable: Callable[[str], bool],
) -> tuple[list[str], list[str]]:
    """Returns (free urls, paid urls). If one side runs short, the other fills the gap."""
    per_domain: dict[str, int] = defaultdict(int)
    paid_target = round(count * paid_share)
    paid = pick_round_robin(picked, existing, crafts, paid_target, per_site, per_domain, usable, want_paid=True)
    free = pick_round_robin(picked, existing, crafts, count - len(paid), per_site, per_domain, usable, want_paid=False)
    if len(paid) < paid_target:
        return free, paid
    taken = existing | set(paid)
    paid += pick_round_robin(
        picked, taken, crafts, count - len(paid) - len(free), per_site, per_domain, usable, want_paid=True
    )
    return free, paid


def pick_round_robin(
    picked: dict[str, Pick], existing: set[str], crafts: list[str], count: int, per_site: int,
    per_domain: dict[str, int], usable: Callable[[str], bool], want_paid: bool,
) -> list[str]:
    by_craft: dict[str, list[str]] = defaultdict(list)
    for url, pick in picked.items():
        if url not in existing and pick.craft in crafts and pick.paid == want_paid:
            by_craft[pick.craft].append(url)

    chosen: list[str] = []
    # Take one link per craft in turn, so a single craft or site cannot fill the whole list.
    while len(chosen) < count and any(by_craft.values()):
        for craft in crafts:
            while by_craft[craft]:
                url = by_craft[craft].pop(0)
                domain = domain_of(url)
                if per_domain[domain] < per_site and usable(url):
                    per_domain[domain] += 1
                    chosen.append(url)
                    break
            if len(chosen) >= count:
                break
    return chosen


def main() -> None:
    parser = argparse.ArgumentParser(description="Find free and paid pattern pages with Claude's web search.")
    parser.add_argument("--count", type=int, default=20, help="How many new links to add.")
    parser.add_argument("--crafts", nargs="+", choices=list(PROJECTS), default=list(PROJECTS))
    parser.add_argument("--searches", type=int, default=8, help="Number of queries, one paid web search each.")
    parser.add_argument("--max-pages", type=int, default=10, help="Pages to open and read links from, per round.")
    parser.add_argument("--hops", type=int, default=2, help="Rounds of opening pages; round 2+ opens roundups found earlier.")
    parser.add_argument("--per-site", type=int, default=3, help="At most this many links from one site.")
    parser.add_argument("--paid-share", type=float, default=0.5, help="Share of paid patterns, 0 to 1.")
    parser.add_argument("--delay", type=float, default=1.0, help="Seconds to wait between page downloads.")
    parser.add_argument("--urls", type=Path, default=STAGE_DIR / "seed_urls.txt")
    args = parser.parse_args()

    settings = load_settings()
    client = make_llm_client(settings)
    existing = {normalize(url) for url in read_urls(args.urls)}

    queries = build_queries(args.crafts, args.searches, args.paid_share)
    print(f"1/3 Running {len(queries)} searches with {settings.model}...")
    results: dict[str, str] = {}
    per_query: list[list[str]] = []
    searches = search_in = search_out = 0
    for query in queries:
        found, used_searches, used_in, used_out = search(client, settings.model, query)
        searches += used_searches
        search_in += used_in
        search_out += used_out
        new = [url for url in found if url not in results and worth_classifying(url)]
        results.update({url: found[url] for url in new})
        per_query.append(new)
        print(f"    {len(found):>2} results  {query}")

    pending = [Candidate(url, title, "search results") for url, title in results.items()]
    # Take the first result of every query, then the second, and so on, so no single query fills the reading list.
    to_read = [url for group in zip_longest(*per_query) for url in group if url][: args.max_pages]
    seen: set[str] = set(existing)
    opened: set[str] = set()
    picked: dict[str, Pick] = {}
    label_in = label_out = 0

    with make_client() as http:
        for hop in range(1, args.hops + 1):
            print(f"2/3 Round {hop}: reading links from {len(to_read)} pages...")
            pending += read_pages(to_read, http, args.delay)
            opened.update(to_read)

            fresh = []
            for candidate in pending:
                if candidate.url not in seen:
                    seen.add(candidate.url)
                    fresh.append(candidate)
            pending = []

            print(f"3/3 Round {hop}: labelling {len(fresh)} new candidate links...")
            patterns, roundups, used_in, used_out = classify(client, settings.model, fresh)
            label_in += used_in
            label_out += used_out
            picked.update(patterns)
            paid_count = sum(pick.paid for pick in patterns.values())
            print(f"    {len(patterns) - paid_count} free patterns, {paid_count} paid patterns, {len(roundups)} roundups")

            source_of = {candidate.url: candidate.found_on for candidate in fresh}
            by_source: dict[str, list[str]] = defaultdict(list)
            for url in dict.fromkeys(roundups):
                if url not in opened:
                    by_source[source_of[url]].append(url)
            to_read = [url for group in zip_longest(*by_source.values()) for url in group if url][: args.max_pages]
            if not to_read:
                break

        print("Checking that the chosen links download...")
        checker = LinkChecker(http, args.delay)
        free, paid = choose(
            picked, existing, args.crafts, args.count, args.per_site, args.paid_share, checker.usable
        )

    print(f"\nSearch: {searches} searches (${searches * WEB_SEARCH_PRICE:.2f}), {search_in:,} in / {search_out:,} out tokens.")
    print(f"Labelling: {label_in:,} in / {label_out:,} out tokens.")
    print(f"{len(picked)} links look like single patterns, {checker.rejected} failed the download check.")
    print(f"Chosen: {len(free)} free, {len(paid)} paid.")
    if len(paid) < round(args.count * args.paid_share):
        print("Not enough paid patterns found to reach the paid share; try more --searches.")

    if not free and not paid:
        print("Nothing to add.")
        return

    with args.urls.open("a", encoding="utf-8") as file:
        file.write(f"\n# Found by find_urls.py ({', '.join(args.crafts)})\n")
        for label, urls in (("free", free), ("paid (guessed from the link; seed.py records the real price)", paid)):
            if urls:
                file.write(f"# {label}\n")
                for url in urls:
                    file.write(url + "\n")
    print(f"Appended to {args.urls}. Open it, delete anything that looks wrong, then run seed.py.")


if __name__ == "__main__":
    main()
