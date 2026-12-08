"""Ravelry API: turn pattern data into our records (Stage 1 seeding and the Stage 2 chat)."""

import time
from urllib.parse import urlparse

import httpx

from fiberlab.config import load_ravelry_auth
from fiberlab.fetch import USER_AGENT
from fiberlab.schemas import PatternInfo, RavelryExtras, SeededPattern

API = "https://api.ravelry.com"
CRAFTS = ["knitting", "crochet"]
DETAILS_BATCH = 50

YARN_WEIGHTS = {
    "thread": "lace", "cobweb": "lace", "lace": "lace", "light fingering": "fingering",
    "fingering": "fingering", "sport": "sport", "dk / sport": "dk", "dk": "dk", "worsted": "worsted",
    "aran / worsted": "aran", "aran": "aran", "bulky": "bulky", "super bulky": "super_bulky", "jumbo": "jumbo",
}

# Ravelry's difficulty is an average of user votes on a 1-10 scale; the raw value is kept in RavelryExtras.
DIFFICULTY_BANDS = [(2.0, "beginner"), (4.0, "easy"), (6.0, "intermediate"), (10.0, "advanced")]


def difficulty(average: float | None, votes: int) -> str:
    if not average or votes == 0:
        return "unknown"
    return next(label for limit, label in DIFFICULTY_BANDS if average <= limit)


def item_type(pattern: dict) -> str | None:
    categories = pattern.get("pattern_categories") or []
    if categories:
        return categories[0]["name"].split(",")[0].strip().lower()
    kind = pattern.get("pattern_type")
    return kind["name"].lower() if kind else None


def designer_page(pattern: dict, download: dict) -> str | None:
    """The designer's own page for the pattern, so traffic goes to them; None if Ravelry has none.

    Ravelry's own download links (/dls/, /purchase/) start a download or checkout, so they are skipped,
    and so are bare homepages (no path), which make the user hunt for the pattern.
    """
    for url in (pattern.get("url"), download.get("url") if download.get("type") == "external" else None):
        if url and "ravelry.com" not in url and urlparse(url).path.strip("/"):
            return url
    return None


def photo_url(pattern: dict) -> str | None:
    photos = pattern.get("photos") or []
    return (photos[0].get("medium2_url") or photos[0].get("medium_url")) if photos else None


def to_record(pattern: dict, fetched_at: str) -> SeededPattern:
    ravelry_url = f"https://www.ravelry.com/patterns/library/{pattern['permalink']}"
    download = pattern.get("download_location") or {}
    craft = (pattern.get("craft") or {}).get("permalink")
    weight = (pattern.get("yarn_weight") or {}).get("name", "").lower()
    free = bool(pattern.get("free"))
    price = None if free else pattern.get("price")
    designer = (pattern.get("pattern_author") or {}).get("name")
    kind = item_type(pattern)

    info = PatternInfo(
        is_pattern_page=True,
        title=pattern["name"],
        designer=designer,
        craft=craft if craft in CRAFTS else "other",
        item_type=kind,
        difficulty=difficulty(pattern.get("difficulty_average"), pattern.get("difficulty_count") or 0),
        yarn_weight=YARN_WEIGHTS.get(weight, "unknown"),
        hook_or_needle_mm=sorted({size["metric"] for size in pattern.get("pattern_needle_sizes") or [] if size.get("metric")}),
        is_free=free,
        price=price,
        currency=pattern.get("currency") if price is not None else None,
        tags=[attribute["permalink"] for attribute in pattern.get("pattern_attributes") or []][:8],
        sizes=pattern.get("sizes_available") or None,
        # Built from fields, never copied from the designer's notes: we store metadata, not pattern text.
        summary=f"A {'free' if free else 'paid'} {craft or 'fiber arts'} pattern for a {kind or 'project'}"
        + (f" by {designer}." if designer else "."),
    )
    extras = RavelryExtras(
        ravelry_id=pattern["id"],
        ravelry_url=ravelry_url,
        difficulty_average=pattern.get("difficulty_average") if pattern.get("difficulty_count") else None,
        difficulty_count=pattern.get("difficulty_count") or 0,
        rating_average=pattern.get("rating_average") if pattern.get("rating_count") else None,
        projects_count=pattern.get("projects_count") or 0,
        favorites_count=pattern.get("favorites_count") or 0,
        yardage=pattern.get("yardage"),
        sizes_available=pattern.get("sizes_available") or None,
        published=pattern.get("published"),
    )
    return SeededPattern(
        source_url=designer_page(pattern, download) or ravelry_url,
        fetched_at=fetched_at,
        model="ravelry-api",
        info=info,
        ravelry=extras,
        price_source="ravelry-api",
        image_url=photo_url(pattern),
    )


def make_api_client() -> httpx.Client:
    return httpx.Client(base_url=API, auth=load_ravelry_auth(), headers={"User-Agent": USER_AGENT}, timeout=30)


def fetch_details(api: httpx.Client, ids: list[int], delay: float) -> list[dict]:
    details: list[dict] = []
    for start in range(0, len(ids), DETAILS_BATCH):
        batch = ids[start : start + DETAILS_BATCH]
        data = api.get("/patterns.json", params={"ids": " ".join(map(str, batch))}).raise_for_status().json()
        details += [data["patterns"][str(pattern_id)] for pattern_id in batch if str(pattern_id) in data["patterns"]]
        time.sleep(delay)
    return details
