"""Minimal GitHub REST client: read a pull request, post a review."""

from __future__ import annotations

import os
import re
import shutil
import subprocess
from typing import Any

import httpx

from .diff import FileDiff, parse_patch

_PR_URL = re.compile(r"github\.com/([\w.-]+/[\w.-]+)/pull/(\d+)")
_PR_REF = re.compile(r"^([\w.-]+/[\w.-]+)#(\d+)$")
MAX_FILE_PAGES = 30  # GitHub lists at most 3000 files per pull request


def parse_pr_ref(ref: str) -> tuple[str, int]:
    """Accept `owner/repo#123` or a pull request URL."""
    ref = ref.strip()
    m = _PR_REF.match(ref) or _PR_URL.search(ref)
    if not m:
        raise ValueError(f"not a pull request reference: {ref!r} (use owner/repo#123 or a URL)")
    return m[1], int(m[2])


def _default_token() -> str | None:
    token = os.getenv("GITHUB_TOKEN") or os.getenv("GH_TOKEN")
    if token:
        return token
    if shutil.which("gh"):
        try:
            out = subprocess.run(["gh", "auth", "token"], capture_output=True, text=True,
                                 timeout=10, check=False)
            return out.stdout.strip() or None
        except (OSError, subprocess.SubprocessError):
            return None
    return None


class GitHubError(RuntimeError):
    pass


class GitHubClient:
    def __init__(self, token: str | None = None, base_url: str = "https://api.github.com",
                 transport: httpx.BaseTransport | None = None):
        token = token if token is not None else _default_token()
        headers = {
            "Accept": "application/vnd.github+json",
            "X-GitHub-Api-Version": "2022-11-28",
            "User-Agent": "pr-review-agent",
        }
        if token:
            headers["Authorization"] = f"Bearer {token}"
        self._http = httpx.Client(base_url=base_url, headers=headers, timeout=30,
                                  transport=transport)

    def _request(self, method: str, url: str, **kwargs: Any) -> Any:
        r = self._http.request(method, url, **kwargs)
        if r.status_code >= 400:
            try:
                message = r.json().get("message", r.text)
            except ValueError:
                message = r.text
            raise GitHubError(f"GitHub {method} {url} failed ({r.status_code}): {message}")
        return r.json()

    def get_pr(self, repo: str, number: int) -> dict[str, Any]:
        data = self._request("GET", f"/repos/{repo}/pulls/{number}")
        return {
            "repo": repo,
            "number": number,
            "title": data.get("title") or "",
            "body": data.get("body") or "",
            "url": data.get("html_url"),
            "author": (data.get("user") or {}).get("login"),
            "head_sha": data["head"]["sha"],
        }

    def get_files(self, repo: str, number: int) -> list[FileDiff]:
        files: list[FileDiff] = []
        for page in range(1, MAX_FILE_PAGES + 1):
            batch = self._request("GET", f"/repos/{repo}/pulls/{number}/files",
                                  params={"per_page": 100, "page": page})
            for f in batch:
                status = f.get("status", "modified")
                patch = f.get("patch")
                if patch is None:
                    files.append(FileDiff(path=f["filename"], status=status,
                                          skip_note="no patch from GitHub (binary or too large)"))
                    continue
                files.append(parse_patch(f["filename"], patch, status=status,
                                         old_path=f.get("previous_filename")))
            if len(batch) < 100:
                break
        return files

    def post_review(self, repo: str, number: int, *, commit_id: str, body: str,
                    comments: list[dict[str, Any]]) -> str:
        data = self._request("POST", f"/repos/{repo}/pulls/{number}/reviews", json={
            "commit_id": commit_id,
            "body": body,
            "event": "COMMENT",
            "comments": comments,
        })
        return data.get("html_url", "")
