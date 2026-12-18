"""Command line: `pr-review owner/repo#123` or `pr-review --diff changes.patch`."""

from __future__ import annotations

import argparse
import json
import os
import sys
import uuid
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from .github import GitHubClient, GitHubError, parse_pr_ref
from .graph import DIMENSIONS, build_graph
from .llm import ConfigError, build_llm


def _log(msg: str, quiet: bool) -> None:
    if not quiet:
        print(msg, file=sys.stderr, flush=True)


def _progress(node: str, update: dict[str, Any] | None) -> str | None:
    update = update or {}
    if node == "load":
        return (f"load: {len(update.get('files', []))} file(s) to review, "
                f"{len(update.get('skipped', []))} skipped, "
                f"{len(update.get('batches', []))} batch(es)")
    if node == "reviewer":
        for s in update.get("stats", []):
            err = f", error: {s['error']}" if s.get("error") else ""
            return (f"reviewer[{s['dimension']}]: {len(s['files'])} file(s), drafted "
                    f"{s['drafted']}, grounded {s['grounded']}, kept {s['kept']}{err}")
    if node == "aggregate":
        return f"aggregate: {len(update.get('comments', []))} finding(s) after merging"
    if node == "summarize" and update.get("summary"):
        return f"summarize: risk {update['summary'].risk}"
    if node == "publish":
        return f"publish: {update.get('review_url') or 'nothing posted'}"
    return None


def _run(graph: Any, payload: Any, config: dict, quiet: bool) -> None:
    for chunk in graph.stream(payload, config, stream_mode="updates"):
        for node, update in chunk.items():
            if node.startswith("__"):
                continue
            line = _progress(node, update)
            if line:
                _log(line, quiet)


def _ask(question: str) -> bool:
    if not sys.stdin.isatty():
        print(f"{question} No terminal to ask; not posting (pass --yes to post).",
              file=sys.stderr)
        return False
    return input(f"{question} [y/N] ").strip().lower() in {"y", "yes"}


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    load_dotenv()
    ap = argparse.ArgumentParser(prog="pr-review", description=__doc__)
    ap.add_argument("pr", nargs="?", help="owner/repo#123 or a pull request URL")
    ap.add_argument("--diff", help="review a local unified diff file instead ('-' = stdin)")
    ap.add_argument("--title", default="", help="title to show for a local diff")
    ap.add_argument("--dimensions", default=",".join(DIMENSIONS),
                    help=f"comma-separated subset of {', '.join(DIMENSIONS)}")
    ap.add_argument("--language", default=os.getenv("REVIEW_LANGUAGE", "English"),
                    help="language for the review text (default English)")
    ap.add_argument("--no-verify", action="store_true", help="skip the verifier pass")
    ap.add_argument("--post", action="store_true", help="post the review to the pull request")
    ap.add_argument("--yes", action="store_true", help="post without asking first")
    ap.add_argument("--max-inline", type=int, default=15, help="inline comments to post")
    ap.add_argument("--out", help="also write the markdown report to this file")
    ap.add_argument("--json", dest="json_out", help="write findings as JSON to this file")
    ap.add_argument("--quiet", action="store_true", help="no progress lines on stderr")
    args = ap.parse_args(argv)

    if bool(args.pr) == bool(args.diff):
        ap.error("give either a pull request or --diff")
    if args.post and not args.pr:
        ap.error("--post needs a pull request")
    dims = [d.strip() for d in args.dimensions.split(",") if d.strip()]
    unknown = set(dims) - set(DIMENSIONS)
    if unknown or not dims:
        ap.error(f"unknown dimension(s): {', '.join(sorted(unknown)) or '(none)'}")

    try:
        llm = build_llm()
        if args.pr:
            repo, number = parse_pr_ref(args.pr)
            source: dict[str, Any] = {"kind": "github", "repo": repo, "number": number}
            github = GitHubClient()
        else:
            text = sys.stdin.read() if args.diff == "-" else Path(args.diff).read_text("utf-8")
            source = {"kind": "diff", "text": text, "title": args.title}
            github = None
    except (ConfigError, ValueError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    graph = build_graph(llm, github, checkpointer=InMemorySaver(), verify=not args.no_verify)
    config = {"configurable": {"thread_id": str(uuid.uuid4())}}
    inputs = {"source": source, "options": {
        "dimensions": dims, "language": args.language, "post": args.post,
        "auto_approve": args.yes, "max_inline": args.max_inline,
    }}

    try:
        _run(graph, inputs, config, args.quiet)
        values = graph.get_state(config).values
        print(values.get("markdown", ""))
        snapshot = graph.get_state(config)
        if snapshot.interrupts:
            info = snapshot.interrupts[0].value
            ok = _ask(f"Post {info['inline_comments']} inline comment(s) to "
                      f"{source['repo']}#{source['number']}?")
            _run(graph, Command(resume=ok), config, args.quiet)
            values = graph.get_state(config).values
    except GitHubError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    if args.out:
        Path(args.out).write_text(values.get("markdown", ""), encoding="utf-8")
    if args.json_out:
        Path(args.json_out).write_text(json.dumps(
            [c.model_dump() for c in values.get("comments", [])], indent=2), encoding="utf-8")
    if values.get("review_url"):
        print(f"Review posted: {values['review_url']}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
