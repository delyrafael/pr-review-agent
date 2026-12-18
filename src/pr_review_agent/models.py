"""Structured outputs the reviewers return, and the comments the graph posts."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

Severity = Literal["critical", "high", "medium", "low"]
Category = Literal["bug", "security", "maintainability"]
Risk = Literal["low", "medium", "high"]


class Finding(BaseModel):
    """One problem in the changed code."""

    path: str = Field(description="File path exactly as shown in the '=== path ===' header")
    line: int = Field(description="New-file line number from the left column of the diff")
    severity: Severity
    title: str = Field(description="One short sentence naming the problem")
    explanation: str = Field(description="Why it is a problem and when it breaks, 1-3 sentences")
    suggestion: str | None = Field(
        default=None, description="A concrete fix; may include a short code snippet"
    )
    confidence: float = Field(ge=0.0, le=1.0, description="How sure you are the problem is real")


class DraftFindings(BaseModel):
    """All problems found in this part of the diff. Empty when there are none."""

    findings: list[Finding] = Field(default_factory=list)


class Verdict(BaseModel):
    index: int = Field(description="The candidate's index, as given in brackets")
    keep: bool
    reason: str = Field(description="One sentence")
    severity: Severity | None = Field(
        default=None, description="Corrected severity, only if the original is clearly wrong"
    )


class Verification(BaseModel):
    """One verdict per candidate finding."""

    verdicts: list[Verdict] = Field(default_factory=list)


class Overview(BaseModel):
    overview: str = Field(description="2-4 sentences: what the PR changes and what to fix first")


class ReviewSummary(BaseModel):
    overview: str
    risk: Risk


class ReviewComment(Finding):
    categories: list[Category]
