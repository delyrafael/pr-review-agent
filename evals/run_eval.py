"""Run the reviewer on the planted-problem cases and report recall and precision.

    python evals/run_eval.py              # with the verifier
    python evals/run_eval.py --compare    # with and without it, side by side
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from dotenv import load_dotenv

from pr_review_agent.graph import build_graph
from pr_review_agent.llm import build_llm
from pr_review_agent.scoring import CaseScore, score_case, totals

HERE = Path(__file__).parent


def run_case(graph, name: str, case: dict) -> tuple[str, CaseScore, list]:
    text = (HERE / "cases" / f"{name}.diff").read_text(encoding="utf-8")
    out = graph.invoke({"source": {"kind": "diff", "text": text, "title": case["title"]},
                        "options": {}})
    comments = out.get("comments", [])
    errors = [s["error"] for s in out.get("stats", []) if s.get("error")]
    return name, score_case(comments, case["expected"]), errors


def run_suite(llm, cases: dict, verify: bool, workers: int) -> tuple[dict, list[tuple]]:
    graph = build_graph(llm, verify=verify)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        results = list(pool.map(lambda item: run_case(graph, *item), cases.items()))
    return totals([s for _, s, _ in results]), results


def fmt(t: dict) -> str:
    return (f"| {t['hits']}/{t['expected']} | {t['recall']:.0%} | {t['findings']} "
            f"| {t['false_alarms']} | {t['precision']:.0%} |")


def main() -> int:
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(encoding="utf-8")
    load_dotenv()
    ap = argparse.ArgumentParser()
    ap.add_argument("--compare", action="store_true", help="also run without the verifier")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", default=str(HERE / "results.md"))
    args = ap.parse_args()

    cases = json.loads((HERE / "expected.json").read_text(encoding="utf-8"))
    llm = build_llm()
    model = os.getenv("LLM_MODEL")
    runs = [("verifier on", True)] + ([("verifier off", False)] if args.compare else [])

    lines = [
        f"Model: `{model}` · {len(cases)} cases · {time.strftime('%Y-%m-%d')}",
        "",
        "| Run | Planted problems found | Recall | Findings | False alarms | Precision |",
        "|---|---|---|---|---|---|",
    ]
    details: list[str] = []
    for label, verify in runs:
        started = time.perf_counter()
        t, results = run_suite(llm, cases, verify, args.workers)
        elapsed = time.perf_counter() - started
        lines.append(f"| {label} {fmt(t)}")
        print(f"{label}: recall {t['recall']:.0%}, precision {t['precision']:.0%}, "
              f"{t['false_alarms']} false alarm(s), {elapsed:.0f}s", file=sys.stderr)
        details += ["", f"### {label}", ""]
        for name, s, errors in results:
            note = []
            if s.missed:
                note.append("missed " + ", ".join(f"{m['category']}@{m['line']}" for m in s.missed))
            if s.extra:
                note.append("extra " + "; ".join(f"{c.path}:{c.line} {c.title}" for c in s.extra))
            if errors:
                note.append("errors: " + "; ".join(errors))
            details.append(f"- `{name}`: {s.hits}/{s.expected} found, {s.findings} finding(s)"
                           + (f" ({' · '.join(note)})" if note else ""))

    report = "\n".join(lines + details) + "\n"
    Path(args.out).write_text(report, encoding="utf-8")
    print(report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
