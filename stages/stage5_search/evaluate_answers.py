"""Stage 5: measure RAG answers on eval_queries.jsonl (one Claude call per query, a few cents a run).

Recall: when an expected pattern was among the retrieved ones, did Claude pick it?
Pick precision: share of Claude's picks that are in the expected list.

Run from the project folder:
    uv run python stages/stage5_search/evaluate_answers.py
"""

import argparse
import json
from pathlib import Path

from fiberlab.config import load_settings
from fiberlab.llm import make_llm_client
from fiberlab.rag import INSTRUCTIONS, answer_question
from fiberlab.search import search_patterns
from fiberlab.understand import understand_question

parser = argparse.ArgumentParser(description="Evaluate RAG answers.")
parser.add_argument("--queries", type=Path, default=Path(__file__).resolve().parent / "eval_queries.jsonl")
parser.add_argument("-k", type=int, default=8, help="How many search results Claude chooses from.")
parser.add_argument("--understand", action="store_true",
                    help="Let Claude plan each search first; a case's filters override the plan, like flags in ask.py.")
parser.add_argument("--instructions", type=Path, help="Try a different system prompt from a text file.")
parser.add_argument("--show-wrong", action="store_true", help="List picks that are not in the expected list.")
args = parser.parse_args()

settings = load_settings()
client = make_llm_client(settings)
instructions = args.instructions.read_text(encoding="utf-8") if args.instructions else INSTRUCTIONS
cases = [json.loads(line) for line in args.queries.read_text(encoding="utf-8").splitlines() if line.strip()]

recall_hits = recall_cases = 0
good_picks = all_picks = empty_answers = 0
tokens_in = tokens_out = 0

for case in cases:
    expected = set(case["expected"])
    if args.understand:
        plan, plan_in, plan_out = understand_question(client, settings.model, case["query"])
        tokens_in += plan_in
        tokens_out += plan_out
        search_arguments = plan.search_arguments() | case.get("filters", {})
    else:
        search_arguments = {"query": case["query"], **case.get("filters", {})}
    results = search_patterns(k=args.k, baseline_only=True, **search_arguments)
    answer = answer_question(client, settings.model, case["query"], results, instructions)
    tokens_in += answer.tokens_in
    tokens_out += answer.tokens_out

    retrieved_good = {result.url for result in results} & expected
    picked = [recommendation.url for recommendation in answer.recommendations]
    picked_good = [url for url in picked if url in expected]
    good_picks += len(picked_good)
    all_picks += len(picked)
    empty_answers += not picked

    if not retrieved_good:
        status = "no-retrieval"
    else:
        recall_cases += 1
        recall_hits += bool(picked_good)
        status = "ok          " if picked_good else "MISSED      "
    print(f"{status} {len(picked_good)}/{len(picked)} good picks  {case['query']}")
    if status.startswith("MISSED"):
        titles = [result.title for result in results if result.url in retrieved_good]
        print(f"             skipped: {', '.join(titles)}")
    if args.show_wrong:
        for recommendation in answer.recommendations:
            if recommendation.url not in expected:
                print(f"             not expected: {recommendation.title}  {recommendation.url}")

print(
    f"\nRecall (picked a retrieved correct pattern): {recall_hits}/{recall_cases} = {recall_hits / recall_cases:.0%}"
    f"\nPick precision: {good_picks}/{all_picks} = {good_picks / max(all_picks, 1):.0%}"
    f"   Empty answers: {empty_answers}   Tokens: {tokens_in} in, {tokens_out} out"
)
