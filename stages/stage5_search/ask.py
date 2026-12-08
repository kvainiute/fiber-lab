"""Stage 5: ask a question, get pattern recommendations with links.

Claude plans the search (query + filters), our index retrieves, Claude answers from the results.
Flags override the plan, e.g. to force a craft.

Run from the project folder:
    uv run python stages/stage5_search/ask.py "something to keep my neck warm, I knit"
    uv run python stages/stage5_search/ask.py "summer top" --craft sewing --fabric linen
"""

import argparse

from fiberlab.config import load_settings
from fiberlab.llm import make_llm_client
from fiberlab.rag import answer_question
from fiberlab.search import search_patterns
from fiberlab.understand import understand_question

parser = argparse.ArgumentParser(description="Ask for pattern recommendations.")
parser.add_argument("question")
parser.add_argument("-k", type=int, default=8, help="How many search results Claude gets to choose from.")
parser.add_argument("--craft")
parser.add_argument("--difficulty")
parser.add_argument("--yarn-weight")
parser.add_argument("--fabric")
parser.add_argument("--free", action="store_true")
parser.add_argument("--max-price", type=float)
args = parser.parse_args()

settings = load_settings()
client = make_llm_client(settings)

plan, plan_in, plan_out = understand_question(client, settings.model, args.question)
overrides = {
    "craft": args.craft, "difficulty": args.difficulty, "yarn_weight": args.yarn_weight,
    "fabric": args.fabric, "is_free": True if args.free else None, "max_price": args.max_price,
}
search_arguments = plan.search_arguments() | {key: value for key, value in overrides.items() if value is not None}
print(f"Search plan: {search_arguments}\n")

results = search_patterns(k=args.k, **search_arguments)
answer = answer_question(client, settings.model, args.question, results)

for number, recommendation in enumerate(answer.recommendations, start=1):
    print(f"{number}. {recommendation.title}\n   {recommendation.why_it_fits}\n   {recommendation.url}")
if not answer.recommendations:
    print("No good matches in the catalogue.")
if answer.note:
    print(f"\nNote: {answer.note}")
if answer.dropped:
    print(f"\n(Ignored picks that were not in the list: {answer.dropped})")
print(f"\n[{plan_in + answer.tokens_in} tokens in, {plan_out + answer.tokens_out} out]")
