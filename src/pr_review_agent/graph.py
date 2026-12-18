"""The review graph.

    load ─┬─ Send ─> reviewer[bug]             ─┐
          ├─ Send ─> reviewer[security]        ─┼─> aggregate -> summarize -> render ─┬─> END
          └─ Send ─> reviewer[maintainability] ─┘                                    └─> approve (interrupt) -> publish

Each reviewer is a subgraph: draft -> ground -> verify -> finish. One reviewer runs per
(dimension, batch of files), so large pull requests fan out further.
"""

from __future__ import annotations

import operator
from typing import Annotated, Any, Protocol, TypedDict

from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.graph import END, START, StateGraph
from langgraph.types import Send, interrupt

from . import prompts
from .diff import FileDiff, batch_files, parse_diff, skip_reason
from .models import (
    DraftFindings,
    Finding,
    Overview,
    ReviewComment,
    ReviewSummary,
    Verification,
)
from .render import render_inline, render_markdown, render_review_body

DIMENSIONS = ("bug", "security", "maintainability")
SEVERITY_RANK = {"critical": 0, "high": 1, "medium": 2, "low": 3}


class GitHub(Protocol):
    def get_pr(self, repo: str, number: int) -> dict[str, Any]: ...
    def get_files(self, repo: str, number: int) -> list[FileDiff]: ...
    def post_review(self, repo: str, number: int, *, commit_id: str, body: str,
                    comments: list[dict[str, Any]]) -> str: ...


# ---------------------------------------------------------------- reviewer subgraph

class ReviewerInput(TypedDict):
    dimension: str
    files: list[FileDiff]
    pr_title: str
    pr_body: str
    language: str


class ReviewerOutput(TypedDict):
    candidates: list[ReviewComment]
    stats: list[dict[str, Any]]


class ReviewerState(ReviewerInput, total=False):
    draft: list[Finding]
    grounded: list[Finding]
    grounded_count: int
    error: str | None
    candidates: list[ReviewComment]
    stats: list[dict[str, Any]]


def _structured(llm: Any, schema: type, system: str, user: str) -> Any:
    bound = llm.with_structured_output(schema, method="function_calling")
    return bound.invoke([SystemMessage(system), HumanMessage(user)])


def _short_error(exc: Exception) -> str:
    return f"{type(exc).__name__}: {exc}"[:300]


def _match_path(given: str, known: set[str]) -> str | None:
    """Map the path the model wrote onto a real file in the batch."""
    if given in known:
        return given
    cleaned = given.strip().lstrip("./")
    for prefix in ("a/", "b/"):
        if cleaned.startswith(prefix) and cleaned[2:] in known:
            return cleaned[2:]
    if cleaned in known:
        return cleaned
    hits = [k for k in known if k.endswith("/" + cleaned) or cleaned.endswith("/" + k)]
    return hits[0] if len(hits) == 1 else None


def _nearest(line: int, valid: set[int], within: int) -> int | None:
    best = min(valid, key=lambda v: (abs(v - line), v), default=None)
    if best is None or abs(best - line) > within:
        return None
    return best


def build_reviewer(llm: Any, *, verify: bool = True, min_confidence: float = 0.5):
    def draft(state: ReviewerState) -> dict:
        system = prompts.reviewer_system(state["dimension"], state.get("language", "English"))
        user = prompts.reviewer_user(state.get("pr_title", ""), state.get("pr_body", ""),
                                     state["files"])
        try:
            out = _structured(llm, DraftFindings, system, user)
        except Exception as exc:  # one failed reviewer must not sink the whole review
            return {"draft": [], "error": _short_error(exc)}
        return {"draft": list(out.findings), "error": None}

    def ground(state: ReviewerState) -> dict:
        """Drop findings that cite a file or line the diff does not contain."""
        lines = {f.path: f.commentable_lines() for f in state["files"]}
        known = set(lines)
        kept: list[Finding] = []
        for f in state.get("draft", []):
            if f.confidence < min_confidence:
                continue
            path = _match_path(f.path, known)
            if path is None:
                continue
            line = f.line if f.line in lines[path] else _nearest(f.line, lines[path], within=2)
            if line is None:
                continue
            kept.append(f.model_copy(update={"path": path, "line": line}))
        return {"grounded": kept, "grounded_count": len(kept)}

    def after_ground(state: ReviewerState) -> str:
        return "verify" if verify and state.get("grounded") else "finish"

    def verify_node(state: ReviewerState) -> dict:
        """A second, skeptical pass that removes false alarms."""
        candidates = state["grounded"]
        system = prompts.verifier_system(state["dimension"], state.get("language", "English"))
        user = prompts.verifier_user(candidates, state["files"])
        try:
            out = _structured(llm, Verification, system, user)
        except Exception as exc:
            return {"error": _short_error(exc)}  # keep the grounded findings unverified
        verdicts = {v.index: v for v in out.verdicts}
        kept: list[Finding] = []
        for i, c in enumerate(candidates):
            v = verdicts.get(i)
            if v is not None and not v.keep:
                continue
            if v is not None and v.severity:
                c = c.model_copy(update={"severity": v.severity})
            kept.append(c)
        return {"grounded": kept}

    def finish(state: ReviewerState) -> dict:
        dim = state["dimension"]
        comments = [
            ReviewComment(**f.model_dump(), categories=[dim]) for f in state.get("grounded", [])
        ]
        stat = {
            "dimension": dim,
            "files": [f.path for f in state["files"]],
            "drafted": len(state.get("draft", [])),
            "grounded": state.get("grounded_count", 0),
            "kept": len(comments),
            "error": state.get("error"),
        }
        return {"candidates": comments, "stats": [stat]}

    g = StateGraph(ReviewerState, input_schema=ReviewerInput, output_schema=ReviewerOutput)
    g.add_node("draft", draft)
    g.add_node("ground", ground)
    g.add_node("verify", verify_node)
    g.add_node("finish", finish)
    g.add_edge(START, "draft")
    g.add_edge("draft", "ground")
    g.add_conditional_edges("ground", after_ground, ["verify", "finish"])
    g.add_edge("verify", "finish")
    g.add_edge("finish", END)
    return g.compile()


# ---------------------------------------------------------------- main graph

class ReviewState(TypedDict, total=False):
    source: dict[str, Any]
    options: dict[str, Any]
    pr: dict[str, Any]
    files: list[FileDiff]
    skipped: list[dict[str, str]]
    batches: list[list[FileDiff]]
    candidates: Annotated[list[ReviewComment], operator.add]
    stats: Annotated[list[dict[str, Any]], operator.add]
    comments: list[ReviewComment]
    summary: ReviewSummary
    markdown: str
    approved: bool
    review_url: str | None


def _rank(c: ReviewComment) -> tuple:
    return (SEVERITY_RANK[c.severity], -c.confidence, c.path, c.line)


def merge_duplicates(candidates: list[ReviewComment]) -> list[ReviewComment]:
    """Fold findings on the same spot from different reviewers into one comment."""
    merged: list[ReviewComment] = []
    for c in sorted(candidates, key=_rank):
        dup = next(
            (m for m in merged if m.path == c.path and abs(m.line - c.line) <= 1), None
        )
        if dup is None:
            merged.append(c.model_copy())
            continue
        cats = list(dict.fromkeys([*dup.categories, *c.categories]))
        update: dict[str, Any] = {"categories": cats}
        if c.title.strip().lower() != dup.title.strip().lower():
            update["explanation"] = f"{dup.explanation}\n\nAlso flagged ({c.categories[0]}): {c.title}"
        merged[merged.index(dup)] = dup.model_copy(update=update)
    return merged


def risk_of(comments: list[ReviewComment]) -> str:
    severities = {c.severity for c in comments}
    if severities & {"critical", "high"}:
        return "high"
    if "medium" in severities:
        return "medium"
    return "low"


def build_graph(llm: Any, github: GitHub | None = None, checkpointer: Any = None, *,
                verify: bool = True, max_batch_chars: int = 24_000,
                max_total_chars: int = 300_000):
    reviewer = build_reviewer(llm, verify=verify)

    def load(state: ReviewState) -> dict:
        src = state["source"]
        if src["kind"] == "github":
            if github is None:
                raise ValueError("a GitHub client is needed to review a pull request")
            pr = github.get_pr(src["repo"], src["number"])
            files = github.get_files(src["repo"], src["number"])
        else:
            pr = {"title": src.get("title", ""), "body": src.get("body", "")}
            files = parse_diff(src["text"])
        reviewable: list[FileDiff] = []
        skipped: list[dict[str, str]] = []
        total = 0
        for f in files:
            reason = skip_reason(f)
            size = len(f.render())
            if reason is None and total + size > max_total_chars:
                reason = "over the review size budget"
            if reason:
                skipped.append({"path": f.path, "reason": reason})
                continue
            total += size
            reviewable.append(f)
        return {"pr": pr, "files": reviewable, "skipped": skipped,
                "batches": batch_files(reviewable, max_batch_chars)}

    def fan_out(state: ReviewState):
        if not state.get("batches"):
            return "aggregate"
        opts = state.get("options", {})
        pr = state.get("pr", {})
        return [
            Send("reviewer", {
                "dimension": dim,
                "files": batch,
                "pr_title": pr.get("title", ""),
                "pr_body": pr.get("body", ""),
                "language": opts.get("language", "English"),
            })
            for dim in opts.get("dimensions") or DIMENSIONS
            for batch in state["batches"]
        ]

    def aggregate(state: ReviewState) -> dict:
        return {"comments": merge_duplicates(state.get("candidates", []))}

    def summarize(state: ReviewState) -> dict:
        comments = state.get("comments", [])
        risk = risk_of(comments)
        if not comments:
            return {"summary": ReviewSummary(
                overview="No problems found in the reviewed changes.", risk=risk)}
        pr = state.get("pr", {})
        lang = state.get("options", {}).get("language", "English")
        try:
            out = _structured(
                llm, Overview, prompts.summary_system(lang),
                prompts.summary_user(pr.get("title", ""), pr.get("body", ""),
                                     [f.path for f in state.get("files", [])], comments),
            )
            overview = out.overview
        except Exception:
            overview = f"{len(comments)} finding(s); start with: {comments[0].title}"
        return {"summary": ReviewSummary(overview=overview, risk=risk)}

    def render(state: ReviewState) -> dict:
        return {"markdown": render_markdown(
            state.get("pr", {}), state["summary"], state.get("comments", []),
            state.get("skipped", []), state.get("stats", []))}

    def after_render(state: ReviewState) -> str:
        return "approve" if state.get("options", {}).get("post") else END

    def approve(state: ReviewState) -> dict:
        """Human in the loop: nothing is posted to GitHub until someone says yes."""
        opts = state.get("options", {})
        if opts.get("auto_approve"):
            return {"approved": True}
        decision = interrupt({
            "question": "Post this review to the pull request?",
            "inline_comments": min(len(state.get("comments", [])), opts.get("max_inline", 15)),
            "markdown": state.get("markdown", ""),
        })
        return {"approved": bool(decision)}

    def after_approve(state: ReviewState) -> str:
        return "publish" if state.get("approved") else END

    def publish(state: ReviewState) -> dict:
        src = state["source"]
        if src["kind"] != "github" or github is None:
            return {"review_url": None}
        comments = state.get("comments", [])
        limit = state.get("options", {}).get("max_inline", 15)
        inline, overflow = comments[:limit], comments[limit:]
        url = github.post_review(
            src["repo"], src["number"],
            commit_id=state["pr"]["head_sha"],
            body=render_review_body(state["summary"], comments, overflow,
                                    state.get("skipped", [])),
            comments=[{"path": c.path, "line": c.line, "side": "RIGHT",
                       "body": render_inline(c)} for c in inline],
        )
        return {"review_url": url}

    g = StateGraph(ReviewState)
    g.add_node("load", load)
    g.add_node("reviewer", reviewer)
    g.add_node("aggregate", aggregate)
    g.add_node("summarize", summarize)
    g.add_node("render", render)
    g.add_node("approve", approve)
    g.add_node("publish", publish)
    g.add_edge(START, "load")
    g.add_conditional_edges("load", fan_out, ["reviewer", "aggregate"])
    g.add_edge("reviewer", "aggregate")
    g.add_edge("aggregate", "summarize")
    g.add_edge("summarize", "render")
    g.add_conditional_edges("render", after_render, ["approve", END])
    g.add_conditional_edges("approve", after_approve, ["publish", END])
    g.add_edge("publish", END)
    return g.compile(checkpointer=checkpointer)
