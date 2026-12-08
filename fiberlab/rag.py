"""Stage 5 RAG: answer a maker's question using only patterns the search retrieved."""

from anthropic import Anthropic
from pydantic import BaseModel, Field

from fiberlab.llm import answer_structured
from fiberlab.search import SearchResult

MAX_PICKS = 4

INSTRUCTIONS = """You help makers (knitting, crochet, sewing, quilting, embroidery) find patterns.
You get a question and a numbered list of patterns from our catalogue.
Rules:
- Recommend only patterns from the list. Never mention any other pattern or link.
- Pick at most 4, best first. A pick must do what the user actually wants: think about the need behind
  the words, not the exact words. Leave out a pattern that is a different kind of item, or that misses an
  explicit detail of the question (a motif, a recipient, a size), even if that means one pick or none.
- For each pick, say in one sentence why it fits the question, using facts from the list.
- `note`: at most two short sentences, only when the question asks for something the list can't fully
  satisfy (a fabric, size, price, difficulty, or no item of that kind at all). Otherwise leave it empty.
  Name patterns by title, never by list number: the user never sees the numbers.
  Don't repeat what the picks already say.
"""


class Pick(BaseModel):
    number: int = Field(description="The pattern's number in the list.")
    why_it_fits: str = Field(description="One sentence, based only on facts from the list.")


class Answer(BaseModel):
    picks: list[Pick] = Field(description="Best first. Empty if nothing fits.")
    note: str | None = Field(default=None, description="Gaps or caveats, if any.")


class Recommendation(BaseModel):
    title: str
    url: str
    why_it_fits: str


class RagAnswer(BaseModel):
    recommendations: list[Recommendation]
    note: str | None
    dropped: list[int]
    tokens_in: int
    tokens_out: int


def describe(number: int, result: SearchResult) -> str:
    meta = result.metadata
    price = "free" if meta.get("is_free") else f"{meta['price']} {meta.get('currency', '')}".strip() if "price" in meta else "price unknown"
    lines = [f"[{number}] {result.title} ({price})", f"    {result.text}"]
    if "sizes" in meta:
        lines.append(f"    Sizes: {meta['sizes']}")
    return "\n".join(lines)


def answer_question(
    client: Anthropic, model: str, question: str, results: list[SearchResult], instructions: str = INSTRUCTIONS
) -> RagAnswer:
    catalogue = "\n".join(describe(number, result) for number, result in enumerate(results, start=1))
    content = f"Question: {question}\n\nPatterns:\n{catalogue}"
    answer, tokens_in, tokens_out = answer_structured(client, model, instructions, content, Answer)

    recommendations, dropped = [], []
    for pick in answer.picks[:MAX_PICKS]:
        if not 1 <= pick.number <= len(results):
            dropped.append(pick.number)
            continue
        result = results[pick.number - 1]
        recommendations.append(Recommendation(title=result.title, url=result.url, why_it_fits=pick.why_it_fits))
    return RagAnswer(recommendations=recommendations, note=answer.note, dropped=dropped,
                     tokens_in=tokens_in, tokens_out=tokens_out)
