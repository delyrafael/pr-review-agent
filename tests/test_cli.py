import json

from test_graph import DIFF, FakeLLM, finding

from pr_review_agent import cli


def test_cli_reviews_a_local_diff(tmp_path, monkeypatch, capsys):
    llm = FakeLLM(drafts={"security": [finding(title="SQL injection", severity="critical")]})
    monkeypatch.setattr(cli, "build_llm", lambda: llm)
    patch = tmp_path / "change.diff"
    patch.write_text(DIFF, encoding="utf-8")
    out_md, out_json = tmp_path / "review.md", tmp_path / "findings.json"

    code = cli.main(["--diff", str(patch), "--title", "Add user lookup",
                     "--out", str(out_md), "--json", str(out_json)])

    assert code == 0
    captured = capsys.readouterr()
    assert "## AI review: Add user lookup" in captured.out
    assert "reviewer[security]" in captured.err
    assert "SQL injection" in out_md.read_text(encoding="utf-8")
    assert json.loads(out_json.read_text(encoding="utf-8"))[0]["categories"] == ["security"]


def test_cli_rejects_bad_arguments(capsys):
    for argv in ([], ["o/r#1", "--diff", "x"], ["--diff", "x", "--post"],
                 ["o/r#1", "--dimensions", "speed"]):
        try:
            cli.main(argv)
        except SystemExit as exc:
            assert exc.code == 2
        else:
            raise AssertionError(argv)
