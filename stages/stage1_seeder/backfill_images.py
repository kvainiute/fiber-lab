"""Stage 1 add-on: fill in image_url for records seeded before the field existed.

Ravelry records get the first pattern photo from the API; web records get the page's
og:image (or JSON-LD image). Only links are stored, never the photos themselves.

Run from the project folder:
    uv run python stages/stage1_seeder/backfill_images.py
"""

import argparse
import time
from pathlib import Path

import httpx

from fiberlab.config import load_ravelry_auth
from fiberlab.fetch import USER_AGENT, allowed_by_robots, fetch_html, image_from_metadata, make_client
from fiberlab.schemas import SeededPattern
from fiberlab.ravelry import API, DETAILS_BATCH, photo_url

PROJECT_ROOT = Path(__file__).resolve().parents[2]

parser = argparse.ArgumentParser(description="Fill in image_url for existing pattern records.")
parser.add_argument("--file", type=Path, default=PROJECT_ROOT / "data" / "patterns.jsonl")
parser.add_argument("--delay", type=float, default=1.0, help="Seconds to wait between requests.")
args = parser.parse_args()

lines = [line for line in args.file.read_text(encoding="utf-8").splitlines() if line.strip()]
records = [SeededPattern.model_validate_json(line) for line in lines]
todo = [record for record in records if record.image_url is None and record.info.is_pattern_page]
ravelry = [record for record in todo if record.ravelry]
web = [record for record in todo if not record.ravelry]
print(f"{len(todo)} records without an image: {len(ravelry)} Ravelry, {len(web)} web pages.")

with httpx.Client(base_url=API, auth=load_ravelry_auth(), headers={"User-Agent": USER_AGENT}, timeout=30) as api:
    for start in range(0, len(ravelry), DETAILS_BATCH):
        batch = ravelry[start : start + DETAILS_BATCH]
        ids = " ".join(str(record.ravelry.ravelry_id) for record in batch)
        details = api.get("/patterns.json", params={"ids": ids}).raise_for_status().json()["patterns"]
        for record in batch:
            pattern = details.get(str(record.ravelry.ravelry_id))
            record.image_url = photo_url(pattern) if pattern else None
        time.sleep(args.delay)

failed = []
with make_client() as http:
    for number, record in enumerate(web, start=1):
        try:
            if not allowed_by_robots(record.source_url, http):
                failed.append((record.source_url, "robots.txt"))
                continue
            record.image_url = image_from_metadata(fetch_html(record.source_url, http), record.source_url)
            if record.image_url is None:
                failed.append((record.source_url, "no image tag"))
        except httpx.HTTPError as error:
            failed.append((record.source_url, type(error).__name__))
        if number % 20 == 0:
            print(f"  {number}/{len(web)} web pages")
        time.sleep(args.delay)

args.file.write_text("".join(record.model_dump_json() + "\n" for record in records), encoding="utf-8")
found = sum(record.image_url is not None for record in records)
print(f"\n{found} of {len(records)} records now have an image_url.")
for url, reason in failed:
    print(f"  no image ({reason}): {url}")
