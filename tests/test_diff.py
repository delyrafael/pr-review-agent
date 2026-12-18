from pr_review_agent.diff import (
    FileDiff,
    batch_files,
    parse_diff,
    parse_patch,
    skip_reason,
)

MODIFIED = """\
diff --git a/utils/pagination.py b/utils/pagination.py
index 3b1c2d4..9e8f7a6 100644
--- a/utils/pagination.py
+++ b/utils/pagination.py
@@ -1,5 +1,6 @@
 def paginate(items, page, per_page):
-    start = (page - 1) * per_page
+    start = page * per_page
+    # page is 1-based
 -- a removed-looking line that is really context
     end = start + per_page
     return items[start:end]
\\ No newline at end of file
diff --git a/new.py b/new.py
new file mode 100644
--- /dev/null
+++ b/new.py
@@ -0,0 +1,2 @@
+x = 1
+y = 2
diff --git a/gone.py b/gone.py
deleted file mode 100644
--- a/gone.py
+++ /dev/null
@@ -1 +0,0 @@
-print("bye")
diff --git a/old name.py b/new name.py
similarity index 90%
rename from old name.py
rename to new name.py
diff --git a/logo.png b/logo.png
Binary files a/logo.png and b/logo.png differ
"""


def test_parses_every_file_and_status():
    files = {f.path: f for f in parse_diff(MODIFIED)}
    assert list(files) == ["utils/pagination.py", "new.py", "gone.py", "new name.py", "logo.png"]
    assert files["new.py"].status == "added"
    assert files["gone.py"].status == "removed"
    assert files["new name.py"].status == "renamed"
    assert files["new name.py"].old_path == "old name.py"
    assert files["logo.png"].binary


def test_line_numbers_follow_the_new_file():
    f = parse_diff(MODIFIED)[0]
    assert f.added_lines() == {2, 3}
    assert f.commentable_lines() == {1, 2, 3, 4, 5, 6}
    lines = f.hunks[0].lines
    # " -- a removed..." starts with a space, so it is an unchanged line, not a removal
    assert lines[4].kind == " " and lines[4].new_no == 4


def test_render_shows_numbers_and_markers():
    text = parse_diff(MODIFIED)[0].render()
    assert "=== utils/pagination.py (modified) ===" in text
    assert "    2 +     start = page * per_page" in text
    assert "      -     start = (page - 1) * per_page" in text


def test_overlong_hunk_header_does_not_swallow_next_file():
    text = "diff --git a/a.py b/a.py\n--- a/a.py\n+++ b/a.py\n@@ -1,1 +1,9 @@\n+x\n" \
           "diff --git a/b.py b/b.py\n--- a/b.py\n+++ b/b.py\n@@ -0,0 +1 @@\n+y\n"
    assert [f.path for f in parse_diff(text)] == ["a.py", "b.py"]


def test_plain_unified_diff_without_git_headers():
    text = "--- a/x.py\n+++ b/x.py\n@@ -1 +1 @@\n-a\n+b\n--- a/y.py\n+++ b/y.py\n@@ -1 +1 @@\n-c\n+d\n"
    files = parse_diff(text)
    assert [f.path for f in files] == ["x.py", "y.py"]
    assert files[1].added_lines() == {1}


def test_github_patch():
    f = parse_patch("src/app.py", "@@ -10,2 +10,3 @@ def run():\n     a = 1\n+    b = 2\n     return a")
    assert f.added_lines() == {11}
    assert f.commentable_lines() == {10, 11, 12}


def test_skip_reasons():
    files = {f.path: f for f in parse_diff(MODIFIED)}
    assert skip_reason(files["utils/pagination.py"]) is None
    assert skip_reason(files["gone.py"]) == "file deleted"
    assert skip_reason(files["logo.png"]) == "binary file"
    assert skip_reason(files["new name.py"]) == "no textual changes"
    lock = parse_patch("web/package-lock.json", "@@ -1 +1 @@\n-a\n+b")
    assert skip_reason(lock) == "generated or lock file"
    vendored = parse_patch("node_modules/x/index.js", "@@ -1 +1 @@\n-a\n+b")
    assert skip_reason(vendored) == "vendored or build output"
    assert skip_reason(FileDiff("big.py", skip_note="too large")) == "too large"


def test_batching_splits_big_files_by_hunk():
    hunks = "\n".join(f"@@ -{i * 10},1 +{i * 10},1 @@\n-{'a' * 50}\n+{'b' * 50}" for i in range(1, 9))
    big = parse_patch("big.py", hunks)
    small = parse_patch("small.py", "@@ -1 +1 @@\n-a\n+b")
    batches = batch_files([big, small], max_chars=300)
    assert len(batches) > 1
    assert all(sum(len(f.render()) for f in b) <= 300 for b in batches)
    covered = sorted(n for b in batches for f in b if f.path == "big.py" for n in f.added_lines())
    assert covered == sorted(big.added_lines())
