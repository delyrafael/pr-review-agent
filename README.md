# pr-review-agent

A LangGraph agent that reviews GitHub pull requests. Three reviewers (correctness, security,
maintainability) read the diff in parallel, a grounding step throws away findings that point at
lines the diff does not contain, a skeptical second pass removes false alarms, and nothing is
posted to GitHub until a person approves it.

```text
$ pr-review octo/shop#42
load: 3 file(s) to review, 1 skipped, 1 batch(es)
reviewer[security]: 3 file(s), drafted 2, grounded 2, kept 1
reviewer[bug]: 3 file(s), drafted 3, grounded 2, kept 2
reviewer[maintainability]: 3 file(s), drafted 1, grounded 1, kept 0
aggregate: 3 finding(s) after merging
summarize: risk high
```

## How it works

```mermaid
graph TD
    start([start]) --> load
    load -. "Send × (dimension, batch)" .-> draft
    load -. "nothing to review" .-> aggregate
    subgraph reviewer["reviewer subgraph (one per dimension × batch, in parallel)"]
        draft --> ground
        ground -. "has findings" .-> verify
        ground -. "none left" .-> finish
        verify --> finish
    end
    finish --> aggregate
    aggregate --> summarize --> render
    render -. "--post" .-> approve
    render -. "report only" .-> done([end])
    approve -. "approved" .-> publish --> done
    approve -. "rejected" .-> done
```

The diagram matches `build_graph(...).get_graph(xray=1).draw_mermaid()`.

| Step | What it does | Why |
|---|---|---|
| `load` | Reads the PR through the GitHub API (or a local diff), parses hunks into new-file line numbers, drops lock files, binaries, vendored code and deletions, and packs the rest into batches | The model only sees code worth reviewing, and big PRs stay inside the context window |
| `reviewer` × N | One subgraph per (dimension, batch), started with `Send`, all running at once | Narrow prompts find more than one "review everything" prompt, and large PRs fan out instead of truncating |
| `draft` | Structured output (`DraftFindings`) with path, line, severity, confidence | Findings are data, not prose to parse |
| `ground` | Keeps a finding only if its file and line are in the diff; fixes near-miss paths and lines within 2 | Hallucinated locations never reach GitHub, which would reject the whole review anyway |
| `verify` | A second, skeptical pass that keeps or drops each candidate | Fewer false alarms; measured in the eval below |
| `aggregate` | Merges findings on the same spot from different reviewers and ranks by severity | One comment per problem |
| `approve` | `interrupt()` with the rendered review; resumes with `Command(resume=True/False)` | Human in the loop before anything public happens |
| `publish` | Posts one GitHub review: inline comments for the top 15, the rest in the body | One notification for the author, not twenty |

Other details:

- **Failure isolation.** A reviewer whose model call fails records the error in its stats and
  returns nothing; the other reviewers' findings are still posted.
- **Prompt injection.** The PR title, description and code are wrapped as untrusted input and the
  prompts tell the model to ignore instructions inside them. Grounding also limits what an
  injected instruction can make the agent post.
- **Any OpenAI-compatible model.** OpenRouter by default, so you can switch between GPT, Claude,
  Gemini, Llama and others with one environment variable.

## Quick start

```bash
python -m venv .venv && . .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
cp .env.example .env                           # set LLM_API_KEY and LLM_MODEL

pr-review octo/hello-world#1                   # print the review
pr-review https://github.com/octo/hello-world/pull/1 --post   # ask, then post it
git diff main | pr-review --diff - --title "My change"        # review local changes
```

Options: `--dimensions bug,security`, `--language Indonesian`, `--no-verify`,
`--out review.md`, `--json findings.json`, `--max-inline 10`, `--yes` (post without asking).

GitHub access uses `GITHUB_TOKEN`, then `GH_TOKEN`, then `gh auth token`. Public repositories can
be read without a token; posting needs one with pull request write access.

## Run it on every pull request

[`.github/workflows/pr-review.yml`](.github/workflows/pr-review.yml) reviews each non-draft PR
opened from the same repository and posts the result. Add an `LLM_API_KEY` secret and, optionally,
an `LLM_MODEL` variable.

## Evaluation

`evals/cases/` holds small pull requests with one planted problem each (SQL injection, command
injection, path traversal, a hard-coded secret, an off-by-one, a missing `await`, a `None`
dereference) and one clean change that should get no findings.

```bash
python evals/run_eval.py --compare   # runs with and without the verifier, writes evals/results.md
```

A finding counts as a hit when it is in the right file, within 3 lines of the planted problem and
in the right category. Precision counts every other finding as a false alarm, so it is a lower
bound: a reviewer can find a real problem that was not planted.

<!-- EVAL -->

## Tests

```bash
pytest
```

The tests run the real graph with a scripted model (no network, no key): diff parsing edge cases,
grounding, the verifier, failure isolation, duplicate merging, the approval interrupt, and the
GitHub client against a mock transport.

## Layout

```text
src/pr_review_agent/
  graph.py    main graph and reviewer subgraph
  diff.py     unified diff parser, file filters, batching
  prompts.py  reviewer, verifier and summary prompts
  models.py   structured output schemas
  github.py   GitHub REST client
  render.py   markdown output
  cli.py      command line
evals/        planted-bug cases and the eval runner
tests/        offline tests
```
