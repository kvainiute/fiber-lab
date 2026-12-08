"""Stage 2: describe what a pattern's own photo shows, once per pattern."""

from anthropic import Anthropic
from pydantic import BaseModel

from fiberlab.llm import answer_structured

DESCRIBE_INSTRUCTIONS = """You see the photo a designer published with a pattern, plus the pattern's title.
Describe what the photo shows so makers can find this pattern by how the finished item looks.

- shows_item: false if the photo is a logo, a site banner, text, or clearly a different item than the title.
- description: at most 30 words. Start with the item and the technique behind any distinctive feature,
  named precisely, then the shape or fit (e.g. reverse applique, cutwork, mesh insert, cables, colourwork,
  granny squares, smocking). Leave out colours and dye effects (variegated, space-dyed, colour stripes),
  props, people, and judgement words like "lovely". Only state what you can see."""


class PhotoDescription(BaseModel):
    shows_item: bool
    description: str


def describe_pattern_photo(client: Anthropic, model: str, title: str, image_url: str) -> PhotoDescription:
    content = [
        {"type": "image", "source": {"type": "url", "url": image_url}},
        {"type": "text", "text": f"Pattern title: {title}"},
    ]
    description, _, _ = answer_structured(client, model, DESCRIBE_INSTRUCTIONS, content, PhotoDescription, max_tokens=1024)
    return description
