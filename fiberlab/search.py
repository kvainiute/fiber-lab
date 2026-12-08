"""Semantic search over data/patterns.jsonl (Stage 5). Stage 2 imports this for its search tool."""

from dataclasses import dataclass
from functools import cache
from pathlib import Path

import chromadb
from chromadb.api.client import SharedSystemClient
from chromadb.errors import InternalError, NotFoundError
from sentence_transformers import SentenceTransformer

from fiberlab.schemas import SeededPattern

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PATTERNS_FILE = PROJECT_ROOT / "data" / "patterns.jsonl"
INDEX_DIR = PROJECT_ROOT / "data" / "chroma"
COLLECTION = "patterns"
MODEL_NAME = "BAAI/bge-small-en-v1.5"

FABRIC_WORDS = {"woven_any": "any woven fabric", "knit_any": "any knit fabric"}
SKIP_VALUES = {"unknown", "not_applicable", "other"}


def readable(value: str) -> str:
    return FABRIC_WORDS.get(value, value.replace("_", " "))


def pattern_text(record: SeededPattern) -> str:
    info = record.info
    parts = [
        f"{info.title}." if info.title else "",
        f"{info.craft} pattern for a {info.item_type or 'project'}.",
    ]
    if info.difficulty not in SKIP_VALUES:
        parts.append(f"Difficulty: {info.difficulty}.")
    if info.yarn_weight not in SKIP_VALUES:
        parts.append(f"Yarn weight: {readable(info.yarn_weight)}.")
    fabrics = [readable(fabric) for fabric in info.fabrics if fabric not in SKIP_VALUES]
    if fabrics:
        parts.append(f"Fabrics: {', '.join(fabrics)}.")
    if info.tags:
        parts.append(f"Tags: {', '.join(tag.replace('-', ' ') for tag in info.tags)}.")
    # Ravelry summaries are a template ("A paid ... by <designer>") that would leak price and designer.
    if record.model != "ravelry-api":
        parts.append(info.summary)
    return " ".join(part for part in parts if part)


def pattern_metadata(record: SeededPattern) -> dict:
    info = record.info
    metadata = {
        "craft": info.craft,
        "difficulty": info.difficulty,
        "yarn_weight": info.yarn_weight,
        "fabrics": info.fabrics,
        "is_free": info.is_free,
        "price": info.price,
        "currency": info.currency,
        "needle_mm": info.hook_or_needle_mm,
        "title": info.title,
        "sizes": info.sizes,
        "source_url": record.source_url,
        "added_by": record.added_by or "seed",
        # A logo or banner would only mislead the visual check, so it never sees one.
        "image_url": record.image_url if record.photo_shows_item is not False else None,
        # Kept out of the embedded text: construction words (ribbed, neckline) blur what the item is.
        "looks_like": record.photo_description if record.photo_shows_item else None,
    }
    # Chroma rejects None and empty lists, so missing values are left out instead.
    return {key: value for key, value in metadata.items() if value not in (None, [])}


@cache
def embedding_model() -> SentenceTransformer:
    return SentenceTransformer(MODEL_NAME)


def load_records(path: Path = PATTERNS_FILE, baseline_only: bool = False) -> list[SeededPattern]:
    lines = path.read_text(encoding="utf-8").splitlines()
    records = [SeededPattern.model_validate_json(line) for line in lines if line.strip()]
    return [record for record in records
            if record.info.is_pattern_page and not (baseline_only and record.added_by)]


def build_index(records: list[SeededPattern], index_dir: Path = INDEX_DIR) -> int:
    client = chromadb.PersistentClient(path=str(index_dir))
    try:
        client.delete_collection(COLLECTION)
    except NotFoundError:
        pass
    client.create_collection(COLLECTION, metadata={"hnsw:space": "cosine"})
    return add_to_index(records, index_dir)


def add_to_index(records: list[SeededPattern], index_dir: Path = INDEX_DIR) -> int:
    """Embeds records into the existing collection; a URL already in it is overwritten, not duplicated."""
    collection = chromadb.PersistentClient(path=str(index_dir)).get_collection(COLLECTION)
    if not records:
        return collection.count()
    texts = [pattern_text(record) for record in records]
    vectors = embedding_model().encode(texts, normalize_embeddings=True)
    collection.upsert(
        ids=[record.source_url for record in records],
        documents=texts,
        embeddings=vectors.tolist(),
        metadatas=[pattern_metadata(record) for record in records],
    )
    return collection.count()


@dataclass
class SearchResult:
    title: str
    url: str
    score: float          # final score used for ranking: similarity + preference bonuses
    similarity: float     # how close the text is to the query, before bonuses
    matched: list[str]    # which preferences this result matched, e.g. ["fabric"]
    text: str
    metadata: dict


# Added to the similarity for each preference a result matches. Small on purpose: it reorders
# results that are about equally relevant, but cannot lift a weak match above a clearly better one.
PREFERENCE_BONUS = 0.03
CANDIDATES = 30


def matched_preferences(metadata: dict, difficulty, yarn_weight, fabric, needle_mm) -> list[str]:
    checks = {
        "difficulty": difficulty is not None and metadata.get("difficulty") == difficulty,
        "yarn_weight": yarn_weight is not None and metadata.get("yarn_weight") == yarn_weight,
        "fabric": fabric is not None and fabric in metadata.get("fabrics", []),
        "needle_mm": needle_mm is not None and needle_mm in metadata.get("needle_mm", []),
    }
    return [name for name, ok in checks.items() if ok]


def search_patterns(
    query: str,
    k: int = 10,
    craft: str | None = None,
    is_free: bool | None = None,
    max_price: float | None = None,
    difficulty: str | None = None,
    yarn_weight: str | None = None,
    fabric: str | None = None,
    needle_mm: float | None = None,
    bonus: float = PREFERENCE_BONUS,
    baseline_only: bool = False,
    index_dir: Path = INDEX_DIR,
) -> list[SearchResult]:
    """craft, is_free and max_price are hard filters; difficulty, yarn_weight, fabric and needle_mm are preferences."""
    conditions = []
    # Evals pass baseline_only, so patterns the chat adds later cannot change their scores.
    if baseline_only:
        conditions.append({"added_by": "seed"})
    if craft is not None:
        conditions.append({"craft": craft})
    if is_free is not None:
        conditions.append({"is_free": is_free})
    if max_price is not None:
        # Only records that have a price match this, so free patterns drop out unless asked for separately.
        conditions.append({"price": {"$lte": max_price}})
    # Chroma wants no filter, a single condition, or several wrapped in $and.
    where = None if not conditions else conditions[0] if len(conditions) == 1 else {"$and": conditions}

    vector = embedding_model().encode([query], normalize_embeddings=True)
    # Fetch more than k, so preference bonuses can pull a slightly lower match into the top k.
    try:
        collection = chromadb.PersistentClient(path=str(index_dir)).get_collection(COLLECTION)
        found = collection.query(query_embeddings=vector.tolist(), n_results=max(k, CANDIDATES), where=where)
    except InternalError:
        # Another process (the chat app adding patterns) changed the index: reopen it and try again.
        SharedSystemClient.clear_system_cache()
        collection = chromadb.PersistentClient(path=str(index_dir)).get_collection(COLLECTION)
        found = collection.query(query_embeddings=vector.tolist(), n_results=max(k, CANDIDATES), where=where)

    results = []
    for pattern_id, distance, document, metadata in zip(
        found["ids"][0], found["distances"][0], found["documents"][0], found["metadatas"][0]
    ):
        # Chroma returns cosine distance (0 = identical); 1 - distance gives the similarity we discussed.
        similarity = 1 - distance
        matched = matched_preferences(metadata, difficulty, yarn_weight, fabric, needle_mm)
        results.append(SearchResult(
            title=metadata.get("title", ""),
            url=pattern_id,
            score=similarity + bonus * len(matched),
            similarity=similarity,
            matched=matched,
            text=document,
            metadata=metadata,
        ))
    results.sort(key=lambda result: result.score, reverse=True)
    return results[:k]
