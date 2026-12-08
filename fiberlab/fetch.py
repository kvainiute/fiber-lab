"""Politely downloads a web page and turns it into clean, short text for the LLM."""

import json
import re

# robotparser reads a site's robots.txt, where owners say what bots may visit.
import urllib.robotparser
from dataclasses import dataclass

# urlparse splits "https://site.com/a/b" into scheme, host and path.
from urllib.parse import urljoin, urlparse

import httpx
from bs4 import BeautifulSoup

# Identify the bot honestly. Site owners can see who is visiting and why.
USER_AGENT = "fiber-lab-bot/0.1 (personal project)"

# LLMs charge per token (about 4 characters each). 12,000 characters is roughly
# 3,000 tokens: enough for a pattern intro, small enough to keep each call cheap.
MAX_CHARS = 12_000

# HTML tags that never contain pattern info: code, styling, menus, footers, forms.
NOISE_TAGS = ["script", "style", "noscript", "nav", "footer", "header", "aside", "form", "iframe", "svg"]

# Remembers each site's robots.txt (parsed rules and raw text) so we download it once per site.
_robots_cache: dict[str, tuple[urllib.robotparser.RobotFileParser, str]] = {}

ANTHROPIC_AGENTS = ("anthropic-ai", "ClaudeBot", "Claude-Web", "Claude-SearchBot", "Claude-User")
OTHER_AI_AGENTS = ("GPTBot", "ChatGPT-User", "OAI-SearchBot", "CCBot", "Google-Extended", "PerplexityBot", "Meta-ExternalAgent")
AI_TERMS = ("artificial intelligence", "machine learning", "large language model", "llm", "data mining",
            "retrieval-augmented", "ai training", "train ai", "ai model")
PROHIBITING_WORDS = ("prohibit", "not permitted", "not allowed", "forbidden", "without permission", "without prior")


def make_client() -> httpx.Client:
    # One shared client reuses connections (faster than opening a new one per page).
    # follow_redirects=True because many pattern links redirect (http to https, old slugs).
    # timeout=20.0 stops a slow site from freezing the whole run.
    return httpx.Client(
        headers={"User-Agent": USER_AGENT},
        follow_redirects=True,
        timeout=20.0,
    )


def _robots(url: str, client: httpx.Client) -> tuple[urllib.robotparser.RobotFileParser, str]:
    parts = urlparse(url)
    site = f"{parts.scheme}://{parts.netloc}"   # e.g. "https://www.example.com"

    if site not in _robots_cache:
        parser = urllib.robotparser.RobotFileParser()
        text = ""
        try:
            response = client.get(f"{site}/robots.txt")
            if response.status_code in (401, 403):
                # Same rule Python's own robotparser uses: a locked robots.txt means "keep out".
                parser.disallow_all = True
            elif response.status_code == 200:
                text = response.text
                parser.parse(text.splitlines())
            else:
                # No robots.txt (404 etc.) means the owner set no rules.
                parser.parse([])
        except httpx.HTTPError:
            # If we cannot even read robots.txt, treat it as "no rules" and let the page fetch decide.
            parser.parse([])
        _robots_cache[site] = (parser, text)

    return _robots_cache[site]


def ai_use_refusal(url: str, client: httpx.Client) -> str | None:
    """Why the site owner does not want this page used by an AI app, or None if robots.txt says nothing against it."""
    parser, text = _robots(url, client)
    for agent in ANTHROPIC_AGENTS:
        if not parser.can_fetch(agent, url):
            return f"robots.txt blocks {agent}"
    comments = " ".join(line.lstrip("#").strip() for line in text.splitlines() if line.strip().startswith("#")).lower()
    # A comment like "# Block Meta AI training crawler" only labels a rule, so require prohibiting words too.
    if any(word in comments for word in PROHIBITING_WORDS):
        for term in AI_TERMS:
            if re.search(rf"\b{re.escape(term)}\b", comments):
                return f'robots.txt comments prohibit AI use ("{term}")'
    return None


def other_ai_agents_blocked(url: str, client: httpx.Client) -> list[str]:
    parser, _ = _robots(url, client)
    return [agent for agent in OTHER_AI_AGENTS if not parser.can_fetch(agent, url)]


def allowed_by_robots(url: str, client: httpx.Client) -> bool:
    # Our app uses pages for AI (extraction, embeddings, RAG), so an owner's "no AI" counts as "keep out".
    parser, _ = _robots(url, client)
    return parser.can_fetch(USER_AGENT, url) and ai_use_refusal(url, client) is None


def fetch_html(url: str, client: httpx.Client) -> str:
    response = client.get(url)
    # raise_for_status turns 404/500 responses into an exception,
    # so a broken link is reported instead of being "extracted" as an error page.
    response.raise_for_status()
    return response.text


def html_to_text(html: str) -> tuple[str, str]:
    """Returns (page title, cleaned visible text)."""
    # "html.parser" is built into Python, so there is nothing extra to install.
    soup = BeautifulSoup(html, "html.parser")

    # Grab the <title> before cleaning; it is often the pattern name.
    title = soup.title.get_text(strip=True) if soup.title else ""

    for tag in soup(NOISE_TAGS):
        tag.decompose()   # decompose() deletes the tag and everything inside it

    # separator="\n" keeps paragraphs on separate lines instead of gluing words together.
    raw = soup.get_text(separator="\n")

    # Strip each line and drop empty ones: web pages are full of blank lines and indentation.
    lines = [line.strip() for line in raw.splitlines()]
    text = "\n".join(line for line in lines if line)

    # Slicing past the end of a string is safe in Python, so short pages are untouched.
    return title, text[:MAX_CHARS]


@dataclass
class PriceTag:
    amount: float
    currency: str | None
    source: str   # where on the page it was found, e.g. "json-ld" or "og:price"


def _to_amount(value) -> float | None:
    try:
        return float(str(value).replace(",", ""))
    except (TypeError, ValueError):
        return None


def _currency(value) -> str | None:
    code = str(value or "").strip().upper()
    return code if len(code) == 3 and code.isalpha() else None


def _walk(node):
    # JSON-LD nests freely (lists, "@graph", offers inside products), so visit every dict.
    if isinstance(node, dict):
        yield node
        for child in node.values():
            yield from _walk(child)
    elif isinstance(node, list):
        for child in node:
            yield from _walk(child)


def _json_ld_nodes(soup: BeautifulSoup):
    for script in soup.find_all("script", type="application/ld+json"):
        try:
            data = json.loads(script.string or "")
        except json.JSONDecodeError:
            continue
        yield from _walk(data)


def _json_ld_price(soup: BeautifulSoup) -> PriceTag | None:
    for node in _json_ld_nodes(soup):
        types = node.get("@type")
        types = types if isinstance(types, list) else [types]
        if not {"Offer", "AggregateOffer"} & set(types):
            continue
        amount = _to_amount(node.get("price", node.get("lowPrice")))
        if amount is not None:
            return PriceTag(amount, _currency(node.get("priceCurrency")), "json-ld")
    return None


def _meta_price(soup: BeautifulSoup) -> PriceTag | None:
    def meta(*names: str) -> str | None:
        for name in names:
            tag = soup.find("meta", attrs={"property": name}) or soup.find("meta", attrs={"itemprop": name})
            if tag and tag.get("content"):
                return tag["content"]
        return None

    amount = _to_amount(meta("og:price:amount", "product:price:amount", "price"))
    if amount is None:
        return None
    return PriceTag(amount, _currency(meta("og:price:currency", "product:price:currency", "priceCurrency")), "meta")


def price_from_metadata(html: str) -> PriceTag | None:
    """The price shops publish for search engines (JSON-LD or meta tags). Exact, unlike reading the text."""
    soup = BeautifulSoup(html, "html.parser")
    return _json_ld_price(soup) or _meta_price(soup)


def _is_logo(url: str) -> bool:
    return "logo" in urlparse(url).path.rsplit("/", 1)[-1].lower()


def image_from_metadata(html: str, page_url: str) -> str | None:
    """The preview photo a page publishes for sharing (og:image, twitter:image or JSON-LD image)."""
    soup = BeautifulSoup(html, "html.parser")
    candidates = []
    for name in ("og:image:secure_url", "og:image", "twitter:image"):
        tag = soup.find("meta", attrs={"property": name}) or soup.find("meta", attrs={"name": name})
        if tag and tag.get("content"):
            candidates.append(tag["content"].strip())
    for node in _json_ld_nodes(soup):
        image = node.get("image")
        if isinstance(image, list):
            image = image[0] if image else None
        if isinstance(image, dict):
            image = image.get("url")
        if isinstance(image, str) and image.strip():
            candidates.append(image.strip())
    # Some sites share their logo instead of a photo of the item.
    image = next((urljoin(page_url, url) for url in candidates if not _is_logo(url)), None)
    # Claude's API only loads https images; sites that link http almost always serve https too.
    return "https://" + image[len("http://"):] if image and image.startswith("http://") else image
