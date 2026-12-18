"""The eval cases must be internally consistent, and the scorer must count correctly."""

import json
from pathlib import Path

from pr_review_agent.diff import parse_diff
from pr_review_agent.models import ReviewComment
from pr_review_agent.scoring import score_case, totals

EVALS = Path(__file__).parent.parent / "evals"
CASES = json.loads((EVALS / "expected.json").read_text(encoding="utf-8"))


def test_every_planted_problem_is_on_an_added_line():
    for name, case in CASES.items():
        files = {f.path: f for f in parse_diff((EVALS / "cases" / f"{name}.diff").read_text("utf-8"))}
        assert files, name
        for e in case["expected"]:
            assert e["line"] in files[e["path"]].added_lines(), (name, e)


def comment(path, line, cat):
    return ReviewComment(path=path, line=line, severity="high", title="t", explanation="e",
                         confidence=1, categories=[cat])


def test_scoring():
    expected = [{"path": "a.py", "line": 10, "category": "bug"}]
    s = score_case([comment("a.py", 12, "bug"), comment("a.py", 30, "bug")], expected)
    assert (s.hits, s.matched, s.false_alarms) == (1, 1, 1)
    wrong_cat = score_case([comment("a.py", 10, "security")], expected)
    assert wrong_cat.hits == 0
    t = totals([s, score_case([], [])])
    assert t["recall"] == 1.0 and t["precision"] == 0.5
