"""Stage 5: measure search quality on eval_queries.jsonl (hit rate, MRR and precision in the top k).

Each line: {"query": "...", "expected": ["url", ...], "filters": {"craft": "knitting"}}
"expected" should list every pattern that counts as a correct answer; "filters" is optional.

Run from the project folder:
    uv run python stages/stage5_search/evaluate.py
"""

import argparse
import json
from pathlib import Path

from fiberlab.config import load_settings
from fiberlab.llm import make_llm_client
from fiberlab.schemas import PatternInfo
from fiberlab.search import load_records, search_patterns
from fiberlab.understand import understand_question

parser = argparse.ArgumentParser(description="Evaluate search quality.")
parser.add_argument("--queries", type=Path, default=Path(__file__).resolve().parent / "eval_queries.jsonl")
parser.add_argument("-k", type=int, default=5, help="A query is a hit if a correct pattern is in the top k.")
parser.add_argument("--understand", action="store_true",
                    help="Let Claude turn each query into a search plan; a case's filters override it, like flags in ask.py.")
parser.add_argument("--bonus", type=float, default=None, help="Preference bonus to test (default: the one in search.py).")
args = parser.parse_args()



def passes_hard_filters(info: PatternInfo, search_arguments: dict) -> bool:
    if "craft" in search_arguments and info.craft != search_arguments["craft"]:
        return False
    if "is_free" in search_arguments and info.is_free != search_arguments["is_free"]:
        return False
    if "max_price" in search_arguments and (info.price is None or info.price > search_arguments["max_price"]):
        return False
    return True


patterns = {record.source_url: record.info for record in load_records(baseline_only=True)}
cases = [json.loads(line) for line in args.queries.read_text(encoding="utf-8").splitlines() if line.strip()]
hits = 0
reciprocal_ranks = []
precisions = []
extra = {} if args.bonus is None else {"bonus": args.bonus}
if args.understand:
    settings = load_settings()
    client = make_llm_client(settings)

for case in cases:
    if args.understand:
        plan, _, _ = understand_question(client, settings.model, case["query"])
        search_arguments = plan.search_arguments() | case.get("filters", {})
    else:
        search_arguments = {"query": case["query"], **case.get("filters", {})}
    results = search_patterns(k=args.k, baseline_only=True, **search_arguments, **extra)
    urls = [result.url for result in results]
    rank = next((position for position, url in enumerate(urls, start=1) if url in case["expected"]), None)
    hits += rank is not None
    # MRR rewards finding the answer early: rank 1 scores 1, rank 2 scores 0.5, a miss scores 0.
    reciprocal_ranks.append(1 / rank if rank else 0)
    # Precision: relevant results in the top k, out of the expected patterns that pass the hard filters (max k).
    relevant = sum(url in case["expected"] for url in urls)
    reachable = [url for url in case["expected"] if passes_hard_filters(patterns[url], search_arguments)]
    best_possible = min(args.k, len(reachable))
    precisions.append(relevant / best_possible if best_possible else 1.0)
    status = f"hit @{rank}" if rank else "MISS  "
    print(f"{status}  precision {relevant}/{best_possible}  {case['query']}")
    if args.understand:
        print(f"         plan: {search_arguments}")
    if not rank:
        print(f"         got: {results[0].title if results else '(nothing)'}")

print(
    f"\nHit rate @{args.k}: {hits}/{len(cases)} = {hits / len(cases):.0%}   MRR: {sum(reciprocal_ranks) / len(cases):.2f}"
    f"   Precision @{args.k}: {sum(precisions) / len(cases):.2f}"
)
