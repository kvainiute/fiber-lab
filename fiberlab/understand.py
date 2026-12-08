"""Stage 5 query understanding: turn a maker's question into search_patterns() arguments."""

from anthropic import Anthropic
from pydantic import BaseModel, Field

from fiberlab.llm import answer_structured
from fiberlab.schemas import Craft, Difficulty, Fabric, YarnWeight

INSTRUCTIONS = """You turn a maker's request into a search plan for a pattern catalogue.

`query`: rewrite the request in the style of our catalogue entries, which read like
"knitting pattern for a scarf. Difficulty: beginner. Tags: ...". Name the concrete item(s) that would
satisfy the need ("keep my neck warm" -> "pattern for a scarf, cowl or neck warmer"). Keep every detail
the user gave (motifs, recipient, style, construction); leave out price words.

Hard filters remove everything that doesn't match, so set them ONLY when the user says so explicitly:
- craft: only if the craft is named or unmistakable from the words (knit, crochet, sew, quilt, embroider).
- is_free: true only if they ask for free patterns.
- max_price: only if they give a number.
Preferences only reorder results, so set them when the request suggests them:
- difficulty ("first", "never made", "simple" -> beginner), yarn_weight, fabric, needle_mm.
Leave a field empty when in doubt.
"""


class SearchPlan(BaseModel):
    query: str
    craft: Craft | None = Field(default=None, description="Hard filter.")
    is_free: bool | None = Field(default=None, description="Hard filter.")
    max_price: float | None = Field(default=None, description="Hard filter, in the user's currency.")
    difficulty: Difficulty | None = Field(default=None, description="Preference.")
    yarn_weight: YarnWeight | None = Field(default=None, description="Preference.")
    fabric: Fabric | None = Field(default=None, description="Preference.")
    needle_mm: float | None = Field(default=None, description="Preference: hook or needle size in mm.")

    def search_arguments(self) -> dict:
        return self.model_dump(exclude_none=True)


def understand_question(client: Anthropic, model: str, question: str) -> tuple[SearchPlan, int, int]:
    return answer_structured(client, model, INSTRUCTIONS, question, SearchPlan, max_tokens=1024)
