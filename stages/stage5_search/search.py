"""Stage 5: search the pattern index from the command line.

Run from the project folder:
    uv run python stages/stage5_search/search.py "chunky beginner cardigan"
    uv run python stages/stage5_search/search.py "summer top" --craft sewing --fabric linen
"""

import argparse

from fiberlab.search import search_patterns

parser = argparse.ArgumentParser(description="Search the pattern index.")
parser.add_argument("query")
parser.add_argument("-k", type=int, default=5, help="How many results to show.")
parser.add_argument("--craft")
parser.add_argument("--difficulty")
parser.add_argument("--yarn-weight")
parser.add_argument("--fabric")
parser.add_argument("--free", action="store_true", help="Only free patterns.")
parser.add_argument("--paid", action="store_true", help="Only paid patterns.")
parser.add_argument("--max-price", type=float)
args = parser.parse_args()

is_free = True if args.free else False if args.paid else None
results = search_patterns(
    args.query, k=args.k, craft=args.craft, difficulty=args.difficulty, yarn_weight=args.yarn_weight,
    fabric=args.fabric, is_free=is_free, max_price=args.max_price,
)
for number, result in enumerate(results, start=1):
    meta = result.metadata
    price = "free" if meta.get("is_free") else f"{meta.get('price', '?')} {meta.get('currency', '')}".strip()
    bonus = f" (+{', '.join(result.matched)})" if result.matched else ""
    print(f"{number}. {result.score:.2f}{bonus}  {result.title}  [{meta['craft']}, {meta['difficulty']}, {price}]")
    print(f"   {result.url}")
