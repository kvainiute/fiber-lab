"""Stage 2: run outside inspiration photos through the real chat and grade the answers.

Each case in photo_chat_cases.jsonl lists what a good answer must and must not do; a judge model checks
the final answer against that list. Nothing found during the run is added to the catalogue.

Run from the project folder:
    uv run python stages/stage2_assistant/evaluate_chat_photos.py --runs 2
    uv run python stages/stage2_assistant/evaluate_chat_photos.py --only keyhole-stand-collar-top
"""

import argparse
import importlib.util
import json
import time
from datetime import datetime
from pathlib import Path

from pydantic import BaseModel, Field

from fiberlab.llm import answer_structured
from fiberlab.search import PROJECT_ROOT

STAGE_DIR = Path(__file__).resolve().parent
RESULTS_DIR = PROJECT_ROOT / "data" / "eval_runs"

JUDGE_INSTRUCTIONS = """You grade an assistant's answer to a maker who uploaded a photo of something they want
to make. You get a short description of the photo, the answer, and a list of checks. Grade each check
strictly from the answer text: a pattern counts only if the answer recommends it with a link, and a
description counts only if the answer actually says it. A must_not check passes when the answer does NOT
do that thing."""


class CheckResult(BaseModel):
    number: int
    passed: bool
    reason: str = Field(description="One short sentence.")


class Grade(BaseModel):
    checks: list[CheckResult]


def load_app():
    spec = importlib.util.spec_from_file_location("app", STAGE_DIR / "app.py")
    app = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(app)
    app.add_in_background = lambda result: None  # keep the catalogue unchanged between runs
    return app


def run_chat(app, photo: Path) -> tuple[str, list[str], float]:
    start = time.perf_counter()
    bubbles = list(app.respond({"text": "", "files": [str(photo)]}, []))[-1]
    seconds = time.perf_counter() - start
    tools = [bubble.metadata["title"] for bubble in bubbles if bubble.metadata]
    answer = "\n\n".join(bubble.content for bubble in bubbles if not bubble.metadata)
    return answer, tools, seconds


def grade(app, judge_model: str, case: dict, answer: str) -> list[dict]:
    checks = [("must", text) for text in case["must"]] + [("must_not", text) for text in case["must_not"]]
    lines = "\n".join(f"{number}. [{kind}] {text}" for number, (kind, text) in enumerate(checks, start=1))
    content = f"Photo: {case['shows']}\n\nAnswer:\n{answer}\n\nChecks:\n{lines}"
    result, _, _ = answer_structured(app.client, judge_model, JUDGE_INSTRUCTIONS, content, Grade, max_tokens=4096)
    by_number = {check.number: check for check in result.checks}
    return [
        {"kind": kind, "check": text, "passed": by_number[number].passed if number in by_number else False,
         "reason": by_number[number].reason if number in by_number else "not graded"}
        for number, (kind, text) in enumerate(checks, start=1)
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description="Grade the chat's answers to outside inspiration photos.")
    parser.add_argument("--cases", type=Path, default=STAGE_DIR / "photo_chat_cases.jsonl")
    parser.add_argument("--runs", type=int, default=1, help="Runs per photo; answers vary, so 2+ to compare changes.")
    parser.add_argument("--only", nargs="+", help="Case ids to run.")
    parser.add_argument("--judge-model", default="claude-sonnet-5-5")
    args = parser.parse_args()

    cases = [json.loads(line) for line in args.cases.read_text(encoding="utf-8").splitlines() if line.strip()]
    if args.only:
        cases = [case for case in cases if case["id"] in args.only]
    app = load_app()

    records = []
    for case in cases:
        for run in range(1, args.runs + 1):
            try:
                answer, tools, seconds = run_chat(app, PROJECT_ROOT / case["photo"])
            except Exception as error:
                # One stalled or failed request shouldn't throw away the other runs.
                print(f"\n{case['id']} (run {run}): ERROR {error!r}"[:300], flush=True)
                continue
            checks = grade(app, args.judge_model, case, answer)
            passed = sum(check["passed"] for check in checks)
            print(f"\n{case['id']} (run {run}): {passed}/{len(checks)} checks, {seconds:.0f}s, {len(tools)} tool calls", flush=True)
            for check in checks:
                if not check["passed"]:
                    print(f"   FAIL [{check['kind']}] {check['check']}\n        {check['reason']}")
            records.append({"case": case["id"], "run": run, "seconds": seconds, "tools": tools,
                            "answer": answer, "checks": checks})

    total = sum(len(record["checks"]) for record in records)
    passed = sum(check["passed"] for record in records for check in record["checks"])
    perfect = sum(all(check["passed"] for check in record["checks"]) for record in records)
    print(f"\nChecks passed: {passed}/{total} = {passed / total:.0%}   "
          f"Answers with every check passed: {perfect}/{len(records)}   "
          f"Mean time: {sum(record['seconds'] for record in records) / len(records):.0f}s")

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out = RESULTS_DIR / f"chat_photos_{datetime.now():%Y%m%d_%H%M}.json"
    out.write_text(json.dumps(records, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"Answers and grades saved to {out}")


if __name__ == "__main__":
    main()
