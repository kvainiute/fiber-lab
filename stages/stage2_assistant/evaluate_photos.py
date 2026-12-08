"""Stage 2: measure photo search on the catalogue's own pattern photos.

For each sampled pattern, Claude tags its photo, we search with those tags and check:
- exact: the pattern itself is in the top k (only meaningful for distinctive items)
- same kind @1: the top result is the same kind of item (hat, bag, blanket...)
- same kind @k: share of the top k that are the same kind
- craft @1: the top result is the same craft

Run from the project folder (one Claude call per photo, about $0.02 for 30):
    uv run python stages/stage2_assistant/evaluate_photos.py
"""

import argparse
import random

import anthropic

from fiberlab.config import load_settings
from fiberlab.kinds import kind_of
from fiberlab.llm import make_llm_client
from fiberlab.photo import tag_photo
from fiberlab.search import load_records, search_patterns

parser = argparse.ArgumentParser(description="Evaluate photo search on pattern photos.")
parser.add_argument("--count", type=int, default=30, help="How many pattern photos to test.")
parser.add_argument("--seed", type=int, default=42, help="Same seed, same sample, so runs are comparable.")
parser.add_argument("-k", type=int, default=5)
args = parser.parse_args()

settings = load_settings()
client = make_llm_client(settings)
catalogue = load_records(baseline_only=True)
kinds = {record.source_url: kind_of(record.info.item_type) for record in catalogue}
crafts = {record.source_url: record.info.craft for record in catalogue}
with_photo = sorted((record for record in catalogue if record.image_url), key=lambda record: record.source_url)
sample = random.Random(args.seed).sample(with_photo, args.count)

exact = kind_at_1 = craft_at_1 = tested = kind_cases = unusable = 0
kind_shares = []
tokens_in = tokens_out = 0
for record in sample:
    try:
        tags, used_in, used_out = tag_photo(client, settings.model, record.image_url)
    except anthropic.BadRequestError as error:
        unusable += 1
        print(f"SKIP  {record.info.title[:50]}: {error.message[:70]}")
        continue
    tested += 1
    tokens_in += used_in
    tokens_out += used_out
    results = search_patterns(k=args.k, baseline_only=True, **tags.search_arguments())
    urls = [result.url for result in results]
    kind = kinds[record.source_url]
    rank = urls.index(record.source_url) + 1 if record.source_url in urls else None
    exact += rank is not None
    craft_at_1 += bool(urls) and crafts[urls[0]] == record.info.craft
    if kind != "other":
        kind_cases += 1
        kind_at_1 += bool(urls) and kinds[urls[0]] == kind
        available = sum(1 for url, other_kind in kinds.items() if other_kind == kind)
        kind_shares.append(sum(kinds[url] == kind for url in urls) / min(args.k, available))
    top_kind = kinds[urls[0]] if urls else "-"
    status = f"rank {rank}" if rank else "      "
    print(f"{status:7} {kind:22} top: {top_kind:22} | {record.info.title[:40]}")
    if top_kind != kind:
        print(f"        tagged: {tags.craft}{'' if tags.craft_certain else '?'} {tags.item_type} -> {tags.search_query}")

print(
    f"\n{tested} photos tested, {unusable} not loadable."
    f"\nExact (own pattern in top {args.k}): {exact}/{tested} = {exact / tested:.0%}"
    f"\nSame kind @1: {kind_at_1}/{kind_cases} = {kind_at_1 / kind_cases:.0%}"
    f"   Same kind @{args.k}: {sum(kind_shares) / len(kind_shares):.2f}"
    f"   Craft @1: {craft_at_1}/{tested} = {craft_at_1 / tested:.0%}"
    f"\nTokens: {tokens_in} in, {tokens_out} out"
)
