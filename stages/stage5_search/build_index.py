"""Stage 5: embed every pattern in data/patterns.jsonl and store it in Chroma (rebuilt from scratch).

Run from the project folder:
    uv run python stages/stage5_search/build_index.py
"""

import time

from fiberlab.search import INDEX_DIR, build_index, load_records

start = time.perf_counter()
records = load_records()
count = build_index(records)
print(f"Indexed {count} patterns into {INDEX_DIR} in {time.perf_counter() - start:.1f}s.")
