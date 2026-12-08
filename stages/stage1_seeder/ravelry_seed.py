"""Stage 1: seed knitting and crochet patterns straight from the Ravelry API.

No LLM calls: Ravelry already has structured fields (price, yarn weight, needle sizes),
so we map them onto the same PatternInfo shape seed.py produces and append to data/patterns.jsonl.
Ravelry covers yarn crafts only; sewing and embroidery still come from find_urls.py + seed.py.

Run from the project folder:
    uv run python stages/stage1_seeder/ravelry_seed.py --count 20
    uv run python stages/stage1_seeder/ravelry_seed.py --count 300 --paid-share 0.5
"""

import argparse
import time
from datetime import datetime, timezone
from pathlib import Path

import httpx

from fiberlab.ravelry import CRAFTS, fetch_details, make_api_client, to_record
from fiberlab.schemas import SeededPattern
from seed import already_seeded

PROJECT_ROOT = Path(__file__).resolve().parents[2]
PAGE_SIZE = 100
MAX_PAGES_PER_BUCKET = 20

def split(total: int, parts: int, index: int) -> int:
    return total // parts + (index < total % parts)


def search_ids(api: httpx.Client, craft: str, paid: bool, want: int, skip: set[int], sort: str, delay: float) -> list[int]:
    ids: list[int] = []
    for page in range(1, MAX_PAGES_PER_BUCKET + 1):
        params = {"craft": craft, "availability": "-free" if paid else "free", "sort": sort,
                  "page": page, "page_size": PAGE_SIZE}
        data = api.get("/patterns/search.json", params=params).raise_for_status().json()
        for pattern in data["patterns"]:
            if pattern["id"] not in skip and pattern["id"] not in ids:
                ids.append(pattern["id"])
        time.sleep(delay)
        # Ask for extra ids: some paid patterns have no price and get dropped later.
        if len(ids) >= want * 2 or page >= data["paginator"]["last_page"]:
            break
    return ids


def main() -> None:
    parser = argparse.ArgumentParser(description="Seed knitting and crochet patterns from the Ravelry API.")
    parser.add_argument("--count", type=int, default=100, help="How many new patterns to add.")
    parser.add_argument("--paid-share", type=float, default=0.5, help="Share of paid patterns, 0 to 1.")
    parser.add_argument("--crafts", nargs="+", choices=CRAFTS, default=CRAFTS)
    parser.add_argument("--sort", default="popularity", help="Ravelry search sort: popularity (rated, established patterns) or best.")
    parser.add_argument("--delay", type=float, default=1.0, help="Seconds to wait between API calls.")
    parser.add_argument("--out", type=Path, default=PROJECT_ROOT / "data" / "patterns.jsonl")
    args = parser.parse_args()

    existing = [SeededPattern.model_validate_json(line) for line in args.out.read_text(encoding="utf-8").splitlines()
                if line.strip()] if args.out.exists() else []
    seen_ids = {record.ravelry.ravelry_id for record in existing if record.ravelry}
    seen_urls = already_seeded(args.out)

    paid_total = round(args.count * args.paid_share)
    buckets = []
    for index, craft in enumerate(args.crafts):
        free_want = split(args.count - paid_total, len(args.crafts), index)
        buckets += [(craft, False, free_want), (craft, True, split(paid_total, len(args.crafts), index))]

    args.out.parent.mkdir(parents=True, exist_ok=True)
    fetched_at = datetime.now(timezone.utc).isoformat()
    added = {"free": 0, "paid": 0}

    with make_api_client() as api:
        for craft, paid, want in buckets:
            if want == 0:
                continue
            label = "paid" if paid else "free"
            print(f"{craft}, {label}: looking for {want}...")
            ids = search_ids(api, craft, paid, want, seen_ids, args.sort, args.delay)
            records = []
            for pattern in fetch_details(api, ids, args.delay):
                record = to_record(pattern, fetched_at)
                if paid and record.info.price is None:
                    continue
                if record.source_url in seen_urls:
                    continue
                seen_urls.add(record.source_url)
                seen_ids.add(pattern["id"])
                records.append(record)
                if len(records) == want:
                    break
            with args.out.open("a", encoding="utf-8") as file:
                for record in records:
                    file.write(record.model_dump_json() + "\n")
            added[label] += len(records)
            print(f"  added {len(records)}")

    print(f"\nDone: {added['free']} free and {added['paid']} paid patterns appended to {args.out}.")


if __name__ == "__main__":
    main()
