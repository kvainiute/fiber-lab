"""Turn one public pattern page into a record: robots check, fetch, Claude extraction."""

from datetime import datetime, timezone

import httpx
from anthropic import Anthropic

from fiberlab.fetch import (
    PriceTag, allowed_by_robots, fetch_html, html_to_text, image_from_metadata, price_from_metadata,
)
from fiberlab.llm import extract_structured
from fiberlab.schemas import PatternInfo, SeededPattern

INSTRUCTIONS = """You extract facts from fiber arts pattern pages (crochet, knitting, sewing, quilting, embroidery).
Rules:
- Use only information present in the page text. Never guess or invent.
- If a value is not stated, use null, an empty list, or "unknown" as the schema allows.
- Convert US hook letters to millimetres only when the page states the mm size.
- For sewing, quilting and embroidery, list every recommended fabric; use woven_any or knit_any
  when the page only names the fabric group, and other for fabrics not in the list.
- Write the summary in your own words. Do not copy sentences from the page.
- If the page is a category page, shop index or blog list, set is_pattern_page to false."""


def apply_price_tag(info: PatternInfo, tag: PriceTag | None) -> str:
    """Prefers the shop's machine-readable price over the LLM's reading of the text.

    Returns where the final price came from: "metadata" or "llm".
    """
    if tag is None or not info.is_pattern_page:
        return "llm"
    if tag.amount == 0:
        info.is_free, info.price, info.currency = True, None, None
        return "metadata"
    # A free pattern page can still carry a product tag for an optional paid PDF; trust the text there.
    if info.is_free:
        return "llm"
    info.is_free, info.price = False, tag.amount
    info.currency = tag.currency or info.currency
    return "metadata"


def extract_page(url: str, http: httpx.Client, llm: Anthropic, model: str) -> SeededPattern | None:
    """None when robots.txt or an AI-use refusal says no, or the page cannot be downloaded."""
    if not allowed_by_robots(url, http):
        return None
    try:
        html = fetch_html(url, http)
    except httpx.HTTPError:
        return None
    title, text = html_to_text(html)
    content = f"URL: {url}\nPage title: {title}\n\nPage text:\n{text}"
    info, _, _ = extract_structured(llm, model, INSTRUCTIONS, content, PatternInfo)
    price_source = apply_price_tag(info, price_from_metadata(html))
    return SeededPattern(
        source_url=url,
        fetched_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        model=model,
        info=info,
        price_source=price_source,
        image_url=image_from_metadata(html, url),
    )
