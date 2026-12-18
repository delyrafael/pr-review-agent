import json

import httpx
import pytest

from pr_review_agent.github import GitHubClient, GitHubError, parse_pr_ref


def test_parse_pr_ref():
    assert parse_pr_ref("octo/hello-world#12") == ("octo/hello-world", 12)
    assert parse_pr_ref("https://github.com/octo/hello.world/pull/3/files") == ("octo/hello.world", 3)
    with pytest.raises(ValueError):
        parse_pr_ref("octo/hello-world")


def make_client(handler):
    return GitHubClient(token="t", transport=httpx.MockTransport(handler))


def test_reads_pr_and_paginated_files():
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.headers["Authorization"] == "Bearer t"
        if request.url.path == "/repos/o/r/pulls/5":
            return httpx.Response(200, json={"title": "T", "body": None, "html_url": "u",
                                             "user": {"login": "me"}, "head": {"sha": "s"}})
        page = int(request.url.params["page"])
        if page == 1:
            files = [{"filename": f"f{i}.py", "status": "modified",
                      "patch": "@@ -1 +1 @@\n-a\n+b"} for i in range(100)]
            return httpx.Response(200, json=files)
        return httpx.Response(200, json=[{"filename": "logo.png", "status": "added"}])

    gh = make_client(handler)
    assert gh.get_pr("o/r", 5)["head_sha"] == "s"
    files = gh.get_files("o/r", 5)
    assert len(files) == 101
    assert files[0].added_lines() == {1}
    assert files[-1].skip_note


def test_post_review_and_errors():
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "POST":
            seen.update(json.loads(request.content))
            return httpx.Response(200, json={"html_url": "https://github.com/o/r/pull/5#r1"})
        return httpx.Response(404, json={"message": "Not Found"})

    gh = make_client(handler)
    url = gh.post_review("o/r", 5, commit_id="s", body="b",
                         comments=[{"path": "a.py", "line": 1, "side": "RIGHT", "body": "x"}])
    assert url.endswith("#r1")
    assert seen["event"] == "COMMENT" and seen["comments"][0]["line"] == 1
    with pytest.raises(GitHubError, match="404"):
        gh.get_pr("o/r", 5)
