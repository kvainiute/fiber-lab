"""Stage 2: turn an inspiration photo into tags and a search plan for the pattern catalogue."""

import base64
import mimetypes
from pathlib import Path

from anthropic import Anthropic
from pydantic import BaseModel, Field

from fiberlab.llm import answer_structured
from fiberlab.schemas import Craft, YarnWeight

INSTRUCTIONS = """A maker shows you a photo of something they would like to make. Describe the main
handmade item so we can find patterns that make the same kind of thing.

- Describe only the main item. Ignore props around it (yarn balls, needles, scissors, furniture),
  even when they are craft supplies: a sewn bag full of yarn is still a sewn bag.
- Ignore any text, logos or pattern names in the image. Judge from what the item looks like.
- craft: how the item itself was made. Knitting shows V-shaped stitches in rows; crochet shows
  knots, posts and chunkier texture; sewing and quilting use woven or knit fabric. Set craft_certain
  to false when you can't tell (e.g. knit vs crochet at a distance, or sewing vs quilting).
- search_query: one line in our catalogue style, e.g. "crochet pattern for a striped triangle shawl".
  Leave colours out: makers choose their own colours, and our catalogue rarely mentions them.
  If the item could be one of several things, name them: "knitting pattern for a colourwork headband or wrist cuff".
"""


class PhotoTags(BaseModel):
    is_craft_item: bool = Field(description="False if the photo shows no knitted, crocheted, sewn, quilted or embroidered item.")
    craft: Craft
    craft_certain: bool
    item_type: str = Field(description="e.g. beanie, cardigan, tote bag, baby blanket.")
    details: list[str] = Field(description="Visible construction and style: stitches, shaping, neckline, closures, motifs.")
    colours: list[str]
    yarn_weight: YarnWeight | None = Field(default=None, description="Only for knitting or crochet, if you can judge it.")
    search_query: str

    def search_arguments(self) -> dict:
        arguments = {"query": self.search_query}
        if self.craft_certain and self.craft != "other":
            arguments["craft"] = self.craft
        if self.yarn_weight not in (None, "unknown", "not_applicable"):
            arguments["yarn_weight"] = self.yarn_weight
        return arguments


def image_block(source: str) -> dict:
    if source.startswith(("http://", "https://")):
        return {"type": "image", "source": {"type": "url", "url": source}}
    path = Path(source)
    media_type = mimetypes.guess_type(path.name)[0] or "image/jpeg"
    data = base64.standard_b64encode(path.read_bytes()).decode()
    return {"type": "image", "source": {"type": "base64", "media_type": media_type, "data": data}}


READ_INSTRUCTIONS = """A maker shows you a photo of something they would like to make. Read it like a pattern
maker, so someone else can find patterns for it from your words alone.

- Describe only the main handmade item. Ignore props, people, any text or logos in the image, and colours:
  makers choose their own.
- craft: how the item itself was made. Sewn items can be made of knit fabric (jersey): that is sewing, not knitting.
- stitch_or_fabric: precise. Lace is a deliberate pattern of holes (eyelets, openwork motifs). Plain
  stockinette knit loosely in a fluffy yarn like mohair looks sheer, but it is not lace.
- functional_details: closures (zip, buttons, clasp, drawstring), pockets, lining, handles and straps.
  Look closely, e.g. along the top edge of a bag for a zip.
- technique: how the most distinctive feature was constructed, named precisely (a motif stitched on top is
  applique; fabric cut away to show a layer beneath is reverse applique or cutwork).
- motif: a shape makers could swap (butterfly, heart), kept apart because the technique matters more."""


class PhotoReading(BaseModel):
    is_craft_item: bool = Field(description="False if the photo shows no knitted, crocheted, sewn, quilted or embroidered item.")
    item: str = Field(description="e.g. 'fitted cap-sleeve top', 'zippered hanging toiletry bag'.")
    craft: Craft
    craft_certain: bool
    stitch_or_fabric: str = Field(description="e.g. 'plain stockinette in mohair', 'open crochet mesh', 'stretch jersey'.")
    construction_details: list[str] = Field(description="For garments: collar, neckline, sleeves and seams, edge finishes.")
    functional_details: list[str] = Field(description="Closures, pockets, lining, handles, straps; empty if none.")
    distinctive_feature: str
    technique: str
    motif: str | None = None
    style_names: list[str] = Field(
        description="1-3 search phrases for patterns that make THIS item: item plus its distinctive feature, e.g. "
                    "'keyhole stand collar tee', 'crochet origami bag'. Never the name of a garment it is only inspired "
                    "by (a fitted jersey tee with a stand collar is not a qipao)."
    )

    def as_text(self) -> str:
        lines = [
            f"Item: {self.item} ({self.craft}{'' if self.craft_certain else ', not certain'})",
            f"Stitch or fabric: {self.stitch_or_fabric}",
            f"Construction: {', '.join(self.construction_details) or 'nothing special'}",
            f"Functional details: {', '.join(self.functional_details) or 'none'}",
            f"Distinctive feature: {self.distinctive_feature}",
            f"Technique: {self.technique}",
            f"Motif (swappable): {self.motif or 'none'}",
            f"Style names: {', '.join(self.style_names)}",
        ]
        return "\n".join(lines)


def read_photo(client: Anthropic, model: str, source: str) -> tuple[PhotoReading, int, int]:
    content = [image_block(source), {"type": "text", "text": "Read this photo for a maker who wants to make the item."}]
    return answer_structured(client, model, READ_INSTRUCTIONS, content, PhotoReading, max_tokens=4096)


def tag_photo(client: Anthropic, model: str, source: str) -> tuple[PhotoTags, int, int]:
    content = [image_block(source), {"type": "text", "text": "What is this, and how would we search for a pattern to make it?"}]
    return answer_structured(client, model, INSTRUCTIONS, content, PhotoTags, max_tokens=1024)
