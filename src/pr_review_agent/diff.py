"""Parse unified diffs into files, hunks and the line numbers reviewers can cite."""

from __future__ import annotations

import re
from dataclasses import dataclass, field, replace
from fnmatch import fnmatch

_HUNK = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@(.*)$")

SKIP_GLOBS = (
    "*.lock", "*-lock.json", "*-lock.yaml", "go.sum", "*.min.js", "*.min.css", "*.map",
    "*.png", "*.jpg", "*.jpeg", "*.gif", "*.ico", "*.pdf", "*.woff", "*.woff2", "*.ttf",
    "*.svg", "*.snap",
)
SKIP_DIRS = ("node_modules/", "vendor/", "dist/", "build/", ".venv/", "__snapshots__/")


@dataclass(frozen=True)
class DiffLine:
    kind: str  # "+" added, "-" removed, " " unchanged
    text: str
    old_no: int | None
    new_no: int | None


@dataclass
class Hunk:
    header: str
    lines: list[DiffLine] = field(default_factory=list)


@dataclass
class FileDiff:
    path: str
    status: str = "modified"
    old_path: str | None = None
    binary: bool = False
    skip_note: str | None = None
    hunks: list[Hunk] = field(default_factory=list)

    def added_lines(self) -> set[int]:
        return {
            ln.new_no for h in self.hunks for ln in h.lines
            if ln.kind == "+" and ln.new_no is not None
        }

    def commentable_lines(self) -> set[int]:
        """New-file lines GitHub accepts inline comments on: added and unchanged lines in hunks."""
        return {
            ln.new_no for h in self.hunks for ln in h.lines
            if ln.kind != "-" and ln.new_no is not None
        }

    def render(self) -> str:
        """The diff as the model sees it: new-file line number, marker, code."""
        title = self.path
        if self.old_path and self.old_path != self.path:
            title = f"{self.old_path} -> {self.path}"
        out = [f"=== {title} ({self.status}) ==="]
        for h in self.hunks:
            out.append(h.header)
            for ln in h.lines:
                num = "" if ln.new_no is None else str(ln.new_no)
                out.append(f"{num:>5} {ln.kind} {ln.text}")
        return "\n".join(out)


def parse_diff(text: str) -> list[FileDiff]:
    """Parse `git diff` output (or a plain unified diff) into files."""
    parser = _Parser()
    parser.feed(text.splitlines())
    return parser.files


def parse_patch(path: str, patch: str, status: str = "modified",
                old_path: str | None = None) -> FileDiff:
    """Parse one file's hunks, as the GitHub pull request files API returns them."""
    seed = FileDiff(path=path, status=status, old_path=old_path)
    _Parser(seed).feed(patch.splitlines())
    return seed


class _Parser:
    def __init__(self, seed: FileDiff | None = None):
        self.files: list[FileDiff] = [seed] if seed else []
        self.cur = seed
        self.hunk: Hunk | None = None
        self.old_left = self.new_left = 0
        self.old_no = self.new_no = 0

    def feed(self, lines: list[str]) -> None:
        for raw in lines:
            in_hunk = self.old_left > 0 or self.new_left > 0
            # A hunk whose header overstates its length must not swallow the next file.
            if in_hunk and not raw.startswith("diff --git "):
                self._hunk_line(raw)
            else:
                self.old_left = self.new_left = 0
                self._header_line(raw)

    def _start(self, path: str) -> None:
        self.cur = FileDiff(path=path)
        self.files.append(self.cur)
        self.hunk = None

    def _hunk_line(self, raw: str) -> None:
        if raw.startswith("\\"):  # "\ No newline at end of file"
            return
        if raw and raw[0] in "+- ":
            kind, text = raw[0], raw[1:]
        else:  # some tools strip the space from empty unchanged lines
            kind, text = " ", raw
        assert self.hunk is not None
        if kind == "+":
            self.hunk.lines.append(DiffLine("+", text, None, self.new_no))
            self.new_no += 1
            self.new_left -= 1
        elif kind == "-":
            self.hunk.lines.append(DiffLine("-", text, self.old_no, None))
            self.old_no += 1
            self.old_left -= 1
        else:
            self.hunk.lines.append(DiffLine(" ", text, self.old_no, self.new_no))
            self.old_no += 1
            self.new_no += 1
            self.old_left -= 1
            self.new_left -= 1

    def _header_line(self, raw: str) -> None:
        if raw.startswith("diff --git "):
            self._start(_git_header_path(raw))
            return
        m = _HUNK.match(raw)
        if m:
            if self.cur is None:
                self._start("unknown")
            assert self.cur is not None
            self.hunk = Hunk(header=raw)
            self.cur.hunks.append(self.hunk)
            self.old_no, self.new_no = int(m[1]), int(m[3])
            self.old_left = int(m[2]) if m[2] is not None else 1
            self.new_left = int(m[4]) if m[4] is not None else 1
            return
        if raw.startswith("--- "):
            if self.cur is None or self.cur.hunks:  # plain unified diff without git headers
                self._start("unknown")
            assert self.cur is not None
            old = _strip_path(raw[4:])
            if old is None:
                self.cur.status = "added"
            else:
                self.cur.old_path = old
            return
        if self.cur is None:
            return
        if raw.startswith("+++ "):
            new = _strip_path(raw[4:])
            if new is None:
                self.cur.status = "removed"
                if self.cur.path == "unknown" and self.cur.old_path:
                    self.cur.path = self.cur.old_path
            else:
                self.cur.path = new
        elif raw.startswith("new file mode"):
            self.cur.status = "added"
        elif raw.startswith("deleted file mode"):
            self.cur.status = "removed"
        elif raw.startswith("rename from "):
            self.cur.old_path = raw[len("rename from "):].strip()
            self.cur.status = "renamed"
        elif raw.startswith("rename to "):
            self.cur.path = raw[len("rename to "):].strip()
        elif raw.startswith("Binary files ") or raw.startswith("GIT binary patch"):
            self.cur.binary = True


def _git_header_path(raw: str) -> str:
    rest = raw[len("diff --git "):].strip().strip('"')
    if " b/" in rest:
        return rest.rsplit(" b/", 1)[1].strip('"')
    return rest.split()[-1]


def _strip_path(value: str) -> str | None:
    path = value.split("\t")[0].strip().strip('"')
    if path == "/dev/null":
        return None
    if path.startswith(("a/", "b/")):
        path = path[2:]
    return path


def skip_reason(f: FileDiff) -> str | None:
    """Why a file is not worth sending to the reviewers, or None to review it."""
    if f.skip_note:
        return f.skip_note
    if f.binary:
        return "binary file"
    if f.status == "removed":
        return "file deleted"
    if not f.hunks:
        return "no textual changes"
    name = f.path.rsplit("/", 1)[-1]
    if any(fnmatch(name, g) for g in SKIP_GLOBS):
        return "generated or lock file"
    padded = "/" + f.path
    if any("/" + d in padded for d in SKIP_DIRS):
        return "vendored or build output"
    if not f.added_lines():
        return "only deletions"
    return None


def batch_files(files: list[FileDiff], max_chars: int = 24_000) -> list[list[FileDiff]]:
    """Group files into batches that fit one reviewer prompt; split big files by hunk."""
    batches: list[list[FileDiff]] = []
    cur: list[FileDiff] = []
    size = 0
    for f in files:
        for part in _split(f, max_chars):
            n = len(part.render())
            if cur and size + n > max_chars:
                batches.append(cur)
                cur, size = [], 0
            cur.append(part)
            size += n
    if cur:
        batches.append(cur)
    return batches


def _split(f: FileDiff, max_chars: int) -> list[FileDiff]:
    if len(f.render()) <= max_chars:
        return [f]
    parts: list[FileDiff] = []
    hunks: list[Hunk] = []
    size = 0
    for h in f.hunks:
        n = len(h.header) + sum(len(ln.text) + 9 for ln in h.lines)
        if hunks and size + n > max_chars:
            parts.append(replace(f, hunks=hunks))
            hunks, size = [], 0
        hunks.append(h)
        size += n
    if hunks:
        parts.append(replace(f, hunks=hunks))
    return parts
