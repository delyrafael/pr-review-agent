"""Score review findings against planted problems (used by evals/run_eval.py)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from .models import ReviewComment

LINE_TOLERANCE = 3


@dataclass
class CaseScore:
    expected: int
    hits: int          # planted problems that were found
    findings: int      # findings posted
    matched: int       # findings that point at a planted problem
    missed: list[dict[str, Any]]
    extra: list[ReviewComment]

    @property
    def false_alarms(self) -> int:
        return self.findings - self.matched


def _matches(c: ReviewComment, e: dict[str, Any]) -> bool:
    return (c.path == e["path"] and abs(c.line - e["line"]) <= LINE_TOLERANCE
            and e["category"] in c.categories)


def score_case(comments: list[ReviewComment], expected: list[dict[str, Any]]) -> CaseScore:
    missed = [e for e in expected if not any(_matches(c, e) for c in comments)]
    extra = [c for c in comments if not any(_matches(c, e) for e in expected)]
    return CaseScore(
        expected=len(expected),
        hits=len(expected) - len(missed),
        findings=len(comments),
        matched=len(comments) - len(extra),
        missed=missed,
        extra=extra,
    )


def totals(scores: list[CaseScore]) -> dict[str, float]:
    expected = sum(s.expected for s in scores)
    hits = sum(s.hits for s in scores)
    findings = sum(s.findings for s in scores)
    matched = sum(s.matched for s in scores)
    return {
        "expected": expected,
        "hits": hits,
        "findings": findings,
        "false_alarms": findings - matched,
        "recall": hits / expected if expected else 1.0,
        "precision": matched / findings if findings else 1.0,
    }
