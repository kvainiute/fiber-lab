"""Stage 2: describe each pattern's own photo once, so search and the visual check know what it shows.

Run from the project folder, then rebuild the index:
    uv run python stages/stage2_assistant/describe_photos.py
    uv run python stages/stage5_search/build_index.py
"""

import argparse

from fiberlab.config import load_settings
from fiberlab.discover import describe_photo, patterns_file_lock
from fiberlab.llm import make_llm_client
from fiberlab.schemas import SeededPattern
from fiberlab.search import PATTERNS_FILE

parser = argparse.ArgumentParser(description="Describe pattern photos with Claude.")
parser.add_argument("--limit", type=int, default=None, help="Describe at most N photos.")
args = parser.parse_args()

settings = load_settings()
client = make_llm_client(settings)
records = [SeededPattern.model_validate_json(line) for line in PATTERNS_FILE.read_text(encoding="utf-8").splitlines() if line.strip()]
todo = [record for record in records
        if record.image_url and record.info.is_pattern_page and record.photo_description is None][: args.limit]
print(f"{len(todo)} photos to describe.")

def save() -> None:
    """Re-reads the file under the lock and only fills in descriptions, so records the chat added meanwhile survive."""
    described = {record.source_url: record for record in records if record.photo_description is not None}
    with patterns_file_lock():
        current = [SeededPattern.model_validate_json(line)
                   for line in PATTERNS_FILE.read_text(encoding="utf-8").splitlines() if line.strip()]
        for record in current:
            if record.photo_description is None and (done := described.get(record.source_url)):
                record.photo_description, record.photo_shows_item = done.photo_description, done.photo_shows_item
        PATTERNS_FILE.write_text("".join(record.model_dump_json() + "\n" for record in current), encoding="utf-8")


for number, record in enumerate(todo, start=1):
    describe_photo(record, client, settings.model)
    flag = "" if record.photo_shows_item is not False else "  [photo does not show the item]"
    print(f"[{number}/{len(todo)}] {record.info.title}: {record.photo_description or 'no description'}{flag}", flush=True)
    if number % 20 == 0:
        save()
save()
