"""Talks to Claude and guarantees the answer has the shape we asked for."""

# TypeVar lets one function work for any Pydantic class and still tell your editor
# the exact return type (PatternInfo in Stage 1, other shapes in later stages).
from typing import TypeVar

# Anthropic is the official client for the Claude API.
from anthropic import Anthropic
from pydantic import BaseModel, ValidationError

from fiberlab.config import Settings

T = TypeVar("T", bound=BaseModel)

# The name of the pretend "tool" Claude must call. See the explanation in extract_structured.
RESULT_TOOL = "save_result"


def make_llm_client(settings: Settings) -> Anthropic:
    # The client keeps the key and reuses connections across calls.
    # max_retries=3 makes the SDK retry automatically on rate limits or brief outages.
    # The default 10-minute timeout lets a stalled stream freeze the chat; 2 minutes without data is plenty.
    return Anthropic(api_key=settings.api_key, max_retries=3, timeout=120.0)


def extract_structured(
    client: Anthropic,
    model: str,
    instructions: str,
    content: str,
    schema: type[T],
    max_attempts: int = 2,
    max_tokens: int = 2048,
) -> tuple[T, int, int]:
    """Asks Claude for data matching `schema`.

    Returns (validated object, input tokens, output tokens). Tokens are returned
    so you can watch cost from day one; Stage 4 builds on this.

    The trick: we offer Claude a single tool whose input schema IS our data shape,
    and force Claude to call it. Tool inputs always come back as parsed JSON that
    follows the schema, so we get structured output without parsing free text.
    This same mechanism is what Stage 2 uses for real tools (search, calculators).
    """
    tool = {
        "name": RESULT_TOOL,
        "description": "Save the extracted information.",
        # model_json_schema() turns the Pydantic class into a JSON Schema, field
        # descriptions included, so Claude sees exactly what each field means.
        "input_schema": schema.model_json_schema(),
    }

    # Claude's conversation is a list of turns. We start with one user turn.
    messages: list[dict] = [{"role": "user", "content": content}]

    tokens_in = 0
    tokens_out = 0

    for attempt in range(1, max_attempts + 1):
        response = client.messages.create(
            model=model,
            # max_tokens is required by the Claude API. A pattern record is small, so the
            # 2,048 default leaves room; callers returning long lists pass a bigger value.
            max_tokens=max_tokens,
            # The system prompt holds the rules; the user turn holds the page.
            system=instructions,
            messages=messages,
            tools=[tool],
            # Forcing this exact tool means Claude cannot reply with chatty text instead.
            tool_choice={"type": "tool", "name": RESULT_TOOL},
        )

        tokens_in += response.usage.input_tokens
        tokens_out += response.usage.output_tokens

        # response.content is a list of blocks (text, tool_use, ...). Find the tool call.
        tool_call = next(block for block in response.content if block.type == "tool_use")

        try:
            # tool_call.input is already a Python dict; model_validate checks types,
            # allowed values (e.g. difficulty must be one of our Literal options) and required fields.
            return schema.model_validate(tool_call.input), tokens_in, tokens_out
        except ValidationError as error:
            if attempt == max_attempts:
                raise
            # Self-repair: send back Claude's own answer plus the exact validation errors,
            # marked as a failed tool call, and ask again. One retry fixes most mistakes.
            messages.append({"role": "assistant", "content": response.content})
            messages.append({
                "role": "user",
                "content": [{
                    "type": "tool_result",
                    "tool_use_id": tool_call.id,   # links the error to the call it is about
                    "is_error": True,
                    "content": f"Validation failed:\n{error}\nCall {RESULT_TOOL} again with corrected values.",
                }],
            })

    # Unreachable, but keeps type checkers happy.
    raise RuntimeError("extract_structured ran out of attempts")


def answer_structured(
    client: Anthropic,
    model: str,
    instructions: str,
    content: str | list[dict],
    schema: type[T],
    max_tokens: int = 2048,
) -> tuple[T, int, int]:
    """Like extract_structured, but uses structured outputs (output_format) instead of a forced tool.

    Newer models such as Sonnet 5.5 reject a forced tool_choice; structured outputs work on all current ones.
    """
    response = client.messages.parse(
        model=model,
        max_tokens=max_tokens,
        system=instructions,
        messages=[{"role": "user", "content": content}],
        output_format=schema,
    )
    if response.parsed_output is None:
        # e.g. thinking used up max_tokens before any answer, or a refusal.
        raise ValueError(f"No structured output (stop_reason={response.stop_reason})")
    return response.parsed_output, response.usage.input_tokens, response.usage.output_tokens
