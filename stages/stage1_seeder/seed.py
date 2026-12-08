"""Stage 1: Pattern seeder.

Reads pattern links from seed_urls.txt, downloads each page politely,
asks the LLM to extract structured info, and appends one JSON line per
pattern to data/patterns.jsonl.

Run from the project folder:
    uv run python stages/stage1_seeder/seed.py --dry-run   (no API calls, shows cleaned text)
    uv run python stages/stage1_seeder/seed.py             (real run)
"""

# argparse turns command-line flags like --dry-run into Python values.
import argparse
import time

# datetime/timezone give an unambiguous timestamp (UTC) for "fetched_at".
from datetime import datetime, timezone

# Path joins folders with "/" and handles paths cleanly, instead of gluing strings together by hand.
from pathlib import Path

import httpx

from fiberlab.config import load_settings
from fiberlab.fetch import (
    allowed_by_robots, fetch_html, html_to_text, image_from_metadata, make_client, price_from_metadata,
)
from fiberlab.extract import INSTRUCTIONS, apply_price_tag
from fiberlab.llm import extract_structured, make_llm_client
from fiberlab.schemas import PatternInfo, SeededPattern

# __file__ is this script's path. parents[0] is stage1_seeder, parents[2] is the project root.
# Building paths from here means the script works no matter which folder you run it from.
STAGE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = Path(__file__).resolve().parents[2]

def read_urls(path: Path) -> list[str]:
    # encoding="utf-8" is explicit so links with non-English characters always read correctly.
    lines = path.read_text(encoding="utf-8").splitlines()
    # Skip blank lines and comment lines starting with "#", so the file can contain notes.
    return [line.strip() for line in lines if line.strip() and not line.strip().startswith("#")]


def already_seeded(out_path: Path) -> set[str]:
    # Re-running the script should not pay again for pages you already processed.
    if not out_path.exists():
        return set()
    done = set()
    for line in out_path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            # model_validate_json reads the line back into a SeededPattern object.
            done.add(SeededPattern.model_validate_json(line).source_url)
    return done


def main() -> None:
    parser = argparse.ArgumentParser(description="Seed pattern metadata from public pattern pages.")
    parser.add_argument("--urls", type=Path, default=STAGE_DIR / "seed_urls.txt")
    parser.add_argument("--out", type=Path, default=PROJECT_ROOT / "data" / "patterns.jsonl")
    # store_true means: the flag is False unless you type it.
    parser.add_argument("--dry-run", action="store_true", help="Fetch and clean pages, but skip the LLM.")
    # A pause between requests so we never hammer someone's small blog.
    parser.add_argument("--delay", type=float, default=2.0, help="Seconds to wait between pages.")
    parser.add_argument("--limit", type=int, default=None, help="Process at most N new pages.")
    args = parser.parse_args()

    urls = read_urls(args.urls)
    done = already_seeded(args.out)
    todo = [url for url in urls if url not in done]
    if args.limit is not None:
        todo = todo[: args.limit]

    print(f"{len(urls)} links in file, {len(done)} already seeded, {len(todo)} to process.")
    if not todo:
        return

    # Only load the API key when we will really call the LLM, so --dry-run works without one.
    settings = None if args.dry_run else load_settings()
    llm = None if settings is None else make_llm_client(settings)

    # parents=True creates missing folders; exist_ok=True means "fine if it already exists".
    args.out.parent.mkdir(parents=True, exist_ok=True)

    total_in = 0
    total_out = 0

    # "with" closes the HTTP client properly even if something crashes midway.
    with make_client() as http:
        # enumerate(..., start=1) gives a human-friendly counter: 1, 2, 3...
        for number, url in enumerate(todo, start=1):
            print(f"\n[{number}/{len(todo)}] {url}")

            if not allowed_by_robots(url, http):
                print("  skipped: robots.txt asks bots not to visit this page")
                continue

            try:
                html = fetch_html(url, http)
            except httpx.HTTPError as error:
                # One broken link should not stop the other 19 pages.
                print(f"  skipped: could not download ({error})")
                continue

            title, text = html_to_text(html)
            price_tag = price_from_metadata(html)
            # :, inserts thousands separators, so 11873 prints as 11,873.
            print(f"  page title: {title!r}, {len(text):,} characters of text")
            if price_tag:
                print(f"  price metadata: {price_tag.amount} {price_tag.currency or '(no currency)'} from {price_tag.source}")

            if args.dry_run:
                # Show the start of the cleaned text so you can judge the cleaning before paying for calls.
                print("  --- first 600 characters the LLM would see ---")
                print("  " + text[:600].replace("\n", "\n  "))
            else:
                content = f"URL: {url}\nPage title: {title}\n\nPage text:\n{text}"
                info, tokens_in, tokens_out = extract_structured(
                    llm, settings.model, INSTRUCTIONS, content, PatternInfo
                )
                total_in += tokens_in
                total_out += tokens_out
                llm_price = (info.is_free, info.price, info.currency)
                price_source = apply_price_tag(info, price_tag)
                if price_source == "metadata" and llm_price != (info.is_free, info.price, info.currency):
                    print(f"  price corrected from metadata: {llm_price[1]} {llm_price[2]} -> {info.price} {info.currency}")

                record = SeededPattern(
                    source_url=url,
                    # isoformat(timespec="seconds") gives e.g. "2026-12-06T10:15:00+00:00".
                    fetched_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
                    model=settings.model,
                    info=info,
                    price_source=price_source,
                    image_url=image_from_metadata(html, url),
                )

                # Mode "a" appends, so each finished page is saved immediately.
                # If the run crashes on page 15, pages 1 to 14 are already safe on disk.
                with args.out.open("a", encoding="utf-8") as file:
                    file.write(record.model_dump_json() + "\n")

                label = "PATTERN" if info.is_pattern_page else "NOT A PATTERN"
                print(f"  {label}: {info.title} | {info.craft} | {info.difficulty} | {info.yarn_weight}")
                print(f"  tokens: {tokens_in:,} in, {tokens_out:,} out")

            # Be polite: wait before the next request (skip the wait after the last page).
            if number < len(todo):
                time.sleep(args.delay)

    if not args.dry_run:
        print(f"\nDone. Total tokens: {total_in:,} in, {total_out:,} out. Saved to {args.out}")


# This block runs only when the file is executed directly, not when it is imported.
if __name__ == "__main__":
    main()
