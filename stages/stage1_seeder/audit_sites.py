"""Stage 1 check: which sites in data/patterns.jsonl say no to AI use in their robots.txt.

Reports only; nothing is deleted. Ravelry records are skipped (they come from the API under its license).

Run from the project folder:
    uv run python stages/stage1_seeder/audit_sites.py
"""

import time
from collections import defaultdict
from pathlib import Path
from urllib.parse import urlparse

from fiberlab.fetch import ai_use_refusal, make_client, other_ai_agents_blocked
from fiberlab.schemas import SeededPattern

PROJECT_ROOT = Path(__file__).resolve().parents[2]

lines = (PROJECT_ROOT / "data" / "patterns.jsonl").read_text(encoding="utf-8").splitlines()
records = [SeededPattern.model_validate_json(line) for line in lines if line.strip()]
by_site: dict[str, list[SeededPattern]] = defaultdict(list)
for record in records:
    if record.model != "ravelry-api":
        by_site[urlparse(record.source_url).netloc].append(record)

refused, other_only, clear = [], [], []
with make_client() as http:
    for site, site_records in sorted(by_site.items()):
        url = site_records[0].source_url
        reason = ai_use_refusal(url, http)
        others = other_ai_agents_blocked(url, http)
        entry = (site, len(site_records), reason, others)
        (refused if reason else other_only if others else clear).append(entry)
        time.sleep(0.5)

print(f"{len(by_site)} sites, {sum(len(r) for r in by_site.values())} records\n")
print(f"REFUSE AI USE ({len(refused)} sites, {sum(e[1] for e in refused)} records):")
for site, count, reason, _ in refused:
    print(f"  {site:45} {count:3} records  {reason}")
print(f"\nBlock other AI bots only, Anthropic allowed ({len(other_only)} sites, {sum(e[1] for e in other_only)} records):")
for site, count, _, others in other_only:
    print(f"  {site:45} {count:3} records  {', '.join(others)}")
print(f"\nNo AI restrictions found: {len(clear)} sites, {sum(e[1] for e in clear)} records")
