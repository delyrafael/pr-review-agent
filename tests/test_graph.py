"""Graph behaviour with a scripted model: no network, no API key."""

from __future__ import annotations

import threading
from typing import Any

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from pr_review_agent.diff import parse_diff
from pr_review_agent.graph import build_graph, merge_duplicates
from pr_review_agent.models import (
    DraftFindings,
    Finding,
    Overview,
    ReviewComment,
    Verdict,
    Verification,
)

DIFF = """\
diff --git a/app/users.py b/app/users.py
new file mode 100644
--- /dev/null
+++ b/app/users.py
@@ -0,0 +1,4 @@
+def find_user(conn, username):
+    query = f"SELECT * FROM users WHERE name = '{username}'"
+    conn.execute(query)
+    return conn.fetchone()
"""


def finding(**kw: Any) -> Finding:
    base = dict(path="app/users.py", line=2, severity="high", title="t", explanation="e",
                confidence=0.9)
    return Finding(**{**base, **kw})


class FakeLLM:
    """Answers structured-output calls from a script keyed by schema and reviewer."""

    def __init__(self, drafts: dict[str, list[Finding]] | None = None,
                 drop: set[tuple[str, int]] | None = None, fail: set[str] | None = None):
        self.drafts = drafts or {}
        self.drop = drop or set()
        self.fail = fail or set()
        self.calls: list[tuple[str, str]] = []
        self._lock = threading.Lock()

    def with_structured_output(self, schema: type, **_: Any):
        llm = self

        class Bound:
            def invoke(self, messages):
                return llm.answer(schema, messages[0].content, messages[1].content)

        return Bound()

    def answer(self, schema: type, system: str, user: str):
        dim = next((d for d, name in (("bug", "correctness"), ("security", "security"),
                                      ("maintainability", "maintainability"))
                    if f"{name} reviewer" in system), "summary")
        with self._lock:
            self.calls.append((schema.__name__, dim))
        if dim in self.fail:
            raise RuntimeError("model unavailable")
        if schema is DraftFindings:
            return DraftFindings(findings=self.drafts.get(dim, []))
        if schema is Verification:
            verdicts = []
            for i, line in enumerate(user.split("Candidates:\n", 1)[1].split("\n\nDiff:")[0]
                                     .split("\n\n")):
                path_line = line.split(" ", 1)[1].split(" ", 1)[0]
                lineno = int(path_line.rsplit(":", 1)[1])
                verdicts.append(Verdict(index=i, keep=(dim, lineno) not in self.drop, reason="r"))
            return Verification(verdicts=verdicts)
        if schema is Overview:
            return Overview(overview="Adds a user lookup with an injectable query.")
        raise AssertionError(schema)


class FakeGitHub:
    def __init__(self):
        self.posted: list[dict] = []

    def get_pr(self, repo, number):
        return {"title": "Add user lookup", "body": "", "head_sha": "abc123"}

    def get_files(self, repo, number):
        return parse_diff(DIFF)

    def post_review(self, repo, number, *, commit_id, body, comments):
        self.posted.append({"commit_id": commit_id, "body": body, "comments": comments})
        return f"https://github.com/{repo}/pull/{number}#review"


def run(llm, **opts):
    graph = build_graph(llm)
    return graph.invoke({"source": {"kind": "diff", "text": DIFF, "title": "Add user lookup"},
                         "options": opts})


def test_reviewers_run_in_parallel_and_findings_are_grounded():
    llm = FakeLLM(drafts={
        "security": [
            finding(title="SQL injection", severity="critical"),
            finding(path="app/missing.py", title="wrong file"),     # not in the diff
            finding(line=40, title="line outside the diff"),       # not in any hunk
            finding(line=3, title="unsure", confidence=0.2),       # below threshold
        ],
        "bug": [finding(path="./users.py", line=4, severity="medium",
                        title="fetchone on connection")],          # suffix path is fixed
    })
    out = run(llm)
    titles = [c.title for c in out["comments"]]
    assert titles == ["SQL injection", "fetchone on connection"]
    assert out["comments"][1].path == "app/users.py"
    assert out["summary"].risk == "high"
    assert {d for _, d in llm.calls if d != "summary"} == {"bug", "security", "maintainability"}
    assert "SQL injection" in out["markdown"]


def test_verifier_removes_false_alarms():
    llm = FakeLLM(drafts={"bug": [finding(line=2), finding(line=4, title="other")]},
                  drop={("bug", 2)})
    out = run(llm, dimensions=["bug"])
    assert [c.line for c in out["comments"]] == [4]


def test_no_verify_skips_the_second_pass():
    llm = FakeLLM(drafts={"bug": [finding()]}, drop={("bug", 2)})
    graph = build_graph(llm, verify=False)
    out = graph.invoke({"source": {"kind": "diff", "text": DIFF}, "options": {"dimensions": ["bug"]}})
    assert len(out["comments"]) == 1
    assert ("Verification", "bug") not in llm.calls


def test_failing_reviewer_is_reported_not_fatal():
    llm = FakeLLM(drafts={"security": [finding(title="SQL injection")]}, fail={"bug"})
    out = run(llm)
    assert [c.title for c in out["comments"]] == ["SQL injection"]
    errors = {s["dimension"]: s["error"] for s in out["stats"]}
    assert "model unavailable" in errors["bug"]


def test_empty_diff_skips_reviewers():
    llm = FakeLLM()
    out = build_graph(llm).invoke({"source": {"kind": "diff", "text": ""}, "options": {}})
    assert out["comments"] == []
    assert out["summary"].risk == "low"
    assert llm.calls == []


def test_duplicates_across_reviewers_are_merged():
    a = ReviewComment(**finding(title="SQL injection", severity="critical").model_dump(),
                      categories=["security"])
    b = ReviewComment(**finding(line=3, title="Unsafe query", severity="medium").model_dump(),
                      categories=["bug"])
    c = ReviewComment(**finding(path="other.py", title="x").model_dump(), categories=["bug"])
    merged = merge_duplicates([b, c, a])
    assert len(merged) == 2
    assert merged[0].title == "SQL injection"
    assert merged[0].categories == ["security", "bug"]
    assert "Unsafe query" in merged[0].explanation


def test_posting_waits_for_approval():
    llm = FakeLLM(drafts={"security": [finding(title="SQL injection")]})
    gh = FakeGitHub()
    graph = build_graph(llm, gh, checkpointer=InMemorySaver())
    config = {"configurable": {"thread_id": "t1"}}
    graph.invoke({"source": {"kind": "github", "repo": "o/r", "number": 7},
                  "options": {"post": True}}, config)
    state = graph.get_state(config)
    assert state.interrupts and state.interrupts[0].value["inline_comments"] == 1
    assert gh.posted == []

    out = graph.invoke(Command(resume=True), config)
    assert out["review_url"] == "https://github.com/o/r/pull/7#review"
    posted = gh.posted[0]
    assert posted["commit_id"] == "abc123"
    assert posted["comments"][0]["path"] == "app/users.py"
    assert posted["comments"][0]["line"] == 2
    assert posted["comments"][0]["side"] == "RIGHT"


def test_rejected_review_is_not_posted():
    llm = FakeLLM(drafts={"security": [finding()]})
    gh = FakeGitHub()
    graph = build_graph(llm, gh, checkpointer=InMemorySaver())
    config = {"configurable": {"thread_id": "t2"}}
    graph.invoke({"source": {"kind": "github", "repo": "o/r", "number": 7},
                  "options": {"post": True}}, config)
    out = graph.invoke(Command(resume=False), config)
    assert gh.posted == [] and out.get("review_url") is None


def test_overflow_findings_go_in_the_review_body():
    llm = FakeLLM(drafts={"security": [finding(line=1, title="one"), finding(line=4, title="two")]})
    gh = FakeGitHub()
    graph = build_graph(llm, gh)
    graph.invoke({"source": {"kind": "github", "repo": "o/r", "number": 7},
                  "options": {"post": True, "auto_approve": True, "max_inline": 1,
                              "dimensions": ["security"]}})
    posted = gh.posted[0]
    assert len(posted["comments"]) == 1
    assert "1 more finding(s) not posted inline" in posted["body"]
