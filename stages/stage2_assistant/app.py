"""Stage 2: maker assistant chat with photo upload and tools.

Run from the project folder, then open the link it prints:
    uv run python stages/stage2_assistant/app.py
"""

import json
import re
import threading
from concurrent.futures import ThreadPoolExecutor

import anthropic
import gradio as gr

from fiberlab.config import load_settings
from fiberlab.llm import make_llm_client
from fiberlab.discover import add_found
from fiberlab.photo import PhotoReading, image_block, read_photo
from fiberlab.tools import TOOLS, ToolOutcome, run_tool

SYSTEM = """You are a friendly assistant for makers who knit, crochet, sew, quilt and embroider.
Answer briefly and practically. If you are not sure about something, say so.

Patterns: use the search_patterns tool to find patterns in our catalogue. If nothing it returns makes the
same kind of item, don't stop or ask: call find_more_patterns for the whole item, using the style names and
key details ("mandarin collar keyhole top", "qipao top"; at most 2 calls); if that finds no close match
either, call it once more for the technique (e.g. "shirring tutorial"). Only recommend patterns a search
tool returned. Every pattern, tutorial or video you name needs its url right next to it. You know results
only from their text, not their photos: never say one looks like the user's photo. Say honestly when
nothing fits or a match is only partly similar. Never invent patterns or links.

Photos: a photo shows something the user would like to make. Each photo comes with a "Photo reading"
written by a model that sees fine detail better than you, plus results we already found outside our
catalogue for its style names. Trust the reading over your own impression of the photo (stitch, closures,
construction), and sum up what it found in one or two sentences: the item, how it was made, and the
details that decide which pattern fits (distinctive feature, technique, closures).
Recommend only patterns whose title or description shows both the same kind of item and its distinctive
feature (for a fitted knit tee with a keyhole and stand collar: a keyhole top with a stand collar, not any
top called "qipao"). Give fewer picks rather than weak ones: if only one fits, give one. Lead with whole-item
matches, even unchecked ones from the outside results (say they are unchecked); then at most two partial
matches, each saying what it lacks; a plan to combine parts only if no whole-item match exists. Don't
repeat the style-name searches, though you may search for a technique.
Ignore colours: makers pick their own. Then search for patterns that make the same kind of thing; if the item could be one of several things,
name them in the query. The technique matters more than the motif: search for the item and the technique
("t-shirt with mesh cut-out insert"), not the motif ("butterfly"), because makers swap motifs easily; a
heart-shaped cut-out tee is a better match than a butterfly stitched on top. If nothing is close, build the
answer from parts: a base pattern for the item plus a pattern or tutorial for the technique (search for the
technique too), and explain how they combine.

Crochet terms: use the convert_terms tool for US/UK conversions instead of converting yourself.
Yarn amounts: use the yarn_needed tool and pass on its range and caveats; don't invent numbers."""

MAX_TOOL_ROUNDS = 6
URL_PATTERN = re.compile(r"https?://[^\s)\]>\"'<]+")

settings = load_settings()
client = make_llm_client(settings)


def content_blocks(content) -> list[dict]:
    """Gradio history content (str, file dicts or a list of both) as Claude content blocks."""
    items = content if isinstance(content, list) else [content]
    blocks = []
    for item in items:
        if isinstance(item, str):
            blocks.append({"type": "text", "text": item})
        elif isinstance(item, dict) and item.get("type") == "text":
            blocks.append({"type": "text", "text": item["text"]})
        elif isinstance(item, dict) and (item.get("type") == "file" or "path" in item):
            path = item["file"]["path"] if item.get("type") == "file" else item["path"]
            blocks.append(image_block(path))
    return blocks


def to_claude_messages(message: dict, history: list[dict]) -> list[dict]:
    messages: list[dict] = []
    for turn in history:
        if turn.get("metadata"):
            continue  # tool-call notes shown in the UI, not part of the conversation
        blocks = content_blocks(turn["content"])
        if not blocks:
            continue
        if messages and messages[-1]["role"] == turn["role"]:
            messages[-1]["content"] += blocks
        else:
            messages.append({"role": turn["role"], "content": blocks})
    current = [image_block(f["path"] if isinstance(f, dict) else f) for f in message.get("files", [])]
    current.append({"type": "text", "text": message.get("text") or "What could I make like this?"})
    messages.append({"role": "user", "content": current})
    return messages


MAX_STYLE_SEARCHES = 2


def read_photos(message: dict) -> list[PhotoReading]:
    readings = []
    for file in message.get("files", []):
        try:
            reading, _, _ = read_photo(client, settings.photo_model, file["path"] if isinstance(file, dict) else file)
        except (anthropic.APIError, ValueError) as error:
            print(f"Photo reading skipped: {error!r}"[:300])
            continue
        if reading.is_craft_item:
            readings.append(reading)
    return readings


def search_style_names(reading: PhotoReading) -> dict[str, ToolOutcome]:
    """Searches outside the catalogue for the reading's style names, in parallel.

    Done in code: the chat model kept searching generic phrases instead of names like "qipao top".
    """
    craft = {"craft": reading.craft} if reading.craft_certain and reading.craft != "other" else {}
    names = reading.style_names[:MAX_STYLE_SEARCHES]
    with ThreadPoolExecutor(len(names) or 1) as pool:
        outcomes = pool.map(lambda name: run_tool("find_more_patterns", {"query": name, **craft}), names)
    return dict(zip(names, outcomes))


def describe_call(name: str, arguments: dict) -> str:
    return f"{name}({', '.join(f'{key}={value!r}' for key, value in arguments.items())})"


def respond(message: dict, history: list[dict]):
    messages = to_claude_messages(message, history)
    bubbles: list[gr.ChatMessage] = []
    answer = gr.ChatMessage(role="assistant", content="")
    returned_urls: set[str] = set()
    found = []
    for reading in read_photos(message):
        bubbles.append(gr.ChatMessage(role="assistant", content=reading.as_text(), metadata={"title": "Photo reading"}))
        yield bubbles
        searches = search_style_names(reading)
        outside = {}
        for name, outcome in searches.items():
            if outcome.found:
                found.append(outcome.found)
            returned_urls.update(item["url"] for item in outcome.candidates or [])
            outside[name] = json.loads(outcome.text) if outcome.candidates else outcome.text
        outside_text = json.dumps(outside, ensure_ascii=False)
        bubbles.append(gr.ChatMessage(
            role="assistant", content=outside_text[:1500],
            metadata={"title": f"Searched outside our catalogue for: {', '.join(searches)}"},
        ))
        yield bubbles
        context = f"Photo reading:\n{reading.as_text()}\n\nAlready found outside our catalogue, by style name:\n{outside_text}"
        messages[-1]["content"].insert(-1, {"type": "text", "text": context})

    for _ in range(MAX_TOOL_ROUNDS):
        answer = gr.ChatMessage(role="assistant", content="")
        bubbles.append(answer)
        with client.messages.stream(
            model=settings.model, max_tokens=4096, system=SYSTEM, messages=messages, tools=TOOLS,
        ) as stream:
            for text in stream.text_stream:
                answer.content += text
                yield bubbles
            final = stream.get_final_message()

        if final.stop_reason == "refusal":
            answer.content += "\n\n(Claude declined to continue.)"
            yield bubbles
            return
        tool_calls = [block for block in final.content if block.type == "tool_use"]
        if final.stop_reason != "tool_use" or not tool_calls:
            break
        if not answer.content:
            bubbles.remove(answer)

        messages.append({"role": "assistant", "content": final.content})
        results = []
        for call in tool_calls:
            outcome = run_tool(call.name, call.input)
            if outcome.found:
                found.append(outcome.found)
            if outcome.candidates:
                returned_urls.update(item["url"] for item in outcome.candidates)
            note = outcome.text if len(outcome.text) < 1500 else outcome.text[:1500] + " …"
            bubbles.append(gr.ChatMessage(
                role="assistant", content=note,
                metadata={"title": f"{'Tool error' if outcome.is_error else 'Used tool'}: {describe_call(call.name, call.input)}"},
            ))
            results.append({"type": "tool_result", "tool_use_id": call.id, "content": outcome.text, "is_error": outcome.is_error})
            yield bubbles
        messages.append({"role": "user", "content": results})
    else:
        answer.content += "\n\n(Stopped after too many tool calls.)"

    # Same rule as Stage 5: a pattern link must come from a search result, never from Claude's memory.
    unverified = [url.rstrip(".,;:") for url in URL_PATTERN.findall(answer.content)]
    unverified = [url for url in unverified if url not in returned_urls]
    if unverified:
        answer.content += "\n\n⚠️ Not from our catalogue, check before trusting: " + ", ".join(unverified)
    yield bubbles

    # Runs after the answer is shown: web pages need a fetch and a Claude extraction each.
    for result in found:
        threading.Thread(target=add_in_background, args=(result,), daemon=True).start()


def add_in_background(result) -> None:
    try:
        added = add_found(result, client, settings.model)
        print(f"Added {added} patterns from a fallback search to the catalogue.")
    except Exception as error:
        print(f"Could not add fallback search results: {error!r}")


demo = gr.ChatInterface(
    respond,
    multimodal=True,
    title="Fiber Lab maker assistant",
    description="Upload a photo of something you'd like to make, or ask about patterns, crochet terms and yarn amounts.",
)

if __name__ == "__main__":
    demo.launch()
