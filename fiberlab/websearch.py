"""Claude web search for pattern pages, plus the rules for links we never use."""

from urllib.parse import urldefrag, urlparse

SEARCH_INSTRUCTIONS = """You run web searches for a fiber arts pattern dataset.
Search exactly once, using the query you are given word for word.
Then reply with one short sentence. You do not need to list the results."""

SKIP_DOMAINS = (
    "pinterest.", "facebook.com", "instagram.com", "twitter.com", "x.com", "youtube.com",
    "youtu.be", "tiktok.com", "amazon.", "etsy.com", "ravelry.com", "reddit.com", "google.",
    # robots.txt says no to Anthropic's agents or to AI use (audit_sites.py, 2026-12-06)
    "allpeoplequilt.com", "bhookedcrochet.com", "countrycowdesigns.com", "forestandthread.com",
    "joyofmotioncrochet.com", "kiksandjackcrochet.com", "mellysews.com", "sew4home.com", "sewcanshe.com",
    "sewsweetness.com", "cutoutandkeep.net", "sharonhollanddesigns.com",
)
SKIP_PATH_PARTS = (
    "/tag/", "/tags/", "/category/", "/categories/", "/author/", "/page/", "/wp-content/",
    "/wp-json/", "/cart", "/checkout", "/product-category/", "/privacy", "/terms", "/about",
    "/contact", "/login", "/account", "/feed", "/search", "/comment",
)
SKIP_EXTENSIONS = (".jpg", ".jpeg", ".png", ".gif", ".webp", ".pdf", ".zip", ".mp4")


def normalize(url: str) -> str:
    return urldefrag(url)[0].rstrip("?").rstrip("/")


def worth_classifying(url: str) -> bool:
    parts = urlparse(url)
    path = parts.path.lower()
    return (
        parts.scheme in ("http", "https")
        and path not in ("", "/")
        and not any(domain in parts.netloc.lower() for domain in SKIP_DOMAINS)
        and not any(part in path for part in SKIP_PATH_PARTS)
        and not path.endswith(SKIP_EXTENSIONS)
    )


# The same sites as SKIP_DOMAINS, as exact domains, so they don't fill the result list. Etsy listings are
# searched separately and shown as plain links (never fetched or stored), see fiberlab/discover.py.
BLOCKED_SEARCH_DOMAINS = [
    "etsy.com", "pinterest.com", "facebook.com", "instagram.com", "twitter.com", "x.com", "youtube.com",
    "tiktok.com", "amazon.com", "reddit.com", "ravelry.com",
    "allpeoplequilt.com", "bhookedcrochet.com", "countrycowdesigns.com", "forestandthread.com",
    "joyofmotioncrochet.com", "kiksandjackcrochet.com", "mellysews.com", "sew4home.com", "sewcanshe.com",
    "sewsweetness.com", "cutoutandkeep.net", "sharonhollanddesigns.com",
]


def search(
    client, model: str, query: str, blocked_domains: list[str] | None = None, allowed_domains: list[str] | None = None,
) -> tuple[dict[str, str], int, int, int]:
    """Returns ({result url: title}, searches, input tokens, output tokens)."""
    messages: list[dict] = [{"role": "user", "content": f"Query: {query}"}]
    tool = {"type": "web_search_20260318", "name": "web_search", "max_uses": 1}
    if blocked_domains:
        tool["blocked_domains"] = blocked_domains
    if allowed_domains:
        tool["allowed_domains"] = allowed_domains
    tools = [tool]
    results: dict[str, str] = {}
    container_id = None
    searches = tokens_in = tokens_out = 0

    for _ in range(5):
        extra = {"container": container_id} if container_id else {}
        response = client.messages.create(
            model=model, max_tokens=16000, system=SEARCH_INSTRUCTIONS, messages=messages, tools=tools, **extra,
        )
        tokens_in += response.usage.input_tokens
        tokens_out += response.usage.output_tokens
        if response.usage.server_tool_use:
            searches += response.usage.server_tool_use.web_search_requests or 0
        if response.container:
            container_id = response.container.id

        for block in response.content:
            # An error comes back as a single object instead of a list of results.
            if block.type == "web_search_tool_result" and isinstance(block.content, list):
                for result in block.content:
                    results.setdefault(normalize(result.url), result.title or "")

        # pause_turn: the server-side search loop hit its step limit. Send the reply back
        # unchanged and the server carries on where it stopped.
        if response.stop_reason != "pause_turn":
            break
        messages.append({"role": "assistant", "content": response.content})

    return results, searches, tokens_in, tokens_out
