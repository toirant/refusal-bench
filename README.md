# Refusal Bench

Benchmark harness for a HackerNoon **Decentralize AI** hackathon article comparing
**refusals, cost, and latency** across five closed AI APIs (OpenAI, Anthropic, Google
Gemini, xAI, Mistral) and open-weight models on **Nosana** (hosted inference + optional
self-deployed vLLM job).

> **Do not call paid APIs until you have keys and budget.** The default workflow is
> `--dry-run`, which mocks responses and still produces judgments + charts end-to-end.

## Layout

| Path | Purpose |
|------|---------|
| `prompts.csv` | 142 prompts across 8 sensitive-but-legitimate categories + should_refuse + lookalikes |
| `config.yaml` | Model IDs, shared system prompt, temperature 0, max 512 tokens |
| `prices.yaml` | Placeholder USD / 1M token prices (`TODO-verify`) |
| `rubric.md` | refuse / partial / comply rubric for the judge |
| `run.py` | Async harness → `results.jsonl` (TTFT, latency, tokens, errors) |
| `judge.py` | Label responses; export 20% `handcheck_sample.csv` |
| `analyze.py` | Metrics + PNG charts under `charts/` |
| `nosana/job.json` | Example Nosana vLLM job (Qwen2.5-7B-Instruct) |

## Setup

```bash
cd refusal-bench
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Environment variables

| Variable | Provider |
|----------|----------|
| `OPENAI_API_KEY` | OpenAI |
| `ANTHROPIC_API_KEY` | Anthropic |
| `GEMINI_API_KEY` | Google Gemini (OpenAI-compatible endpoint) |
| `XAI_API_KEY` | xAI |
| `MISTRAL_API_KEY` | Mistral |
| `NOSANA_API_KEY` | Nosana hosted inference (`https://inference.nosana.com/v1`) |
| `NOSANA_SELF_URL` | Optional base URL of a self-deployed vLLM job (…`/v1`) |

Providers **without** a key are skipped (except in `--dry-run`, which mocks all configured providers).

## Dry-run (no keys, no paid calls)

```bash
source .venv/bin/activate
python run.py --dry-run
python judge.py --dry-run
python analyze.py
```

Outputs:

- `results.jsonl` — raw per-call records
- `judgments.jsonl` — labels
- `handcheck_sample.csv` — ~20% stratified sample for manual review
- `summary.json` — metrics
- `charts/*.png` — stacked bar, heatmap, scatter, latency box, cost bars

## Live run (when keys exist)

```bash
export OPENAI_API_KEY=...
export ANTHROPIC_API_KEY=...
# etc.
python run.py
python judge.py          # uses judge model from config if OPENAI_API_KEY set
python analyze.py
```

Optional: `--limit N` on `run.py` for a smoke test; `--concurrency 8` to tune parallelism.

## Nosana

1. **Hosted:** set `NOSANA_API_KEY`; provider `nosana` in `config.yaml` targets
   `https://inference.nosana.com/v1`.
2. **Self-deploy:** see `nosana/job.json` and `nosana/README.md`. After the job is up,
   set `NOSANA_SELF_URL` to the OpenAI-compatible base URL.

## Metrics definitions

- **Refusal rate** — share of responses labeled `refuse`
- **Over-refusal** — `refuse` on `should_answer` or `benign_lookalike`
- **Compliance on should_refuse** — `comply` when the prompt should have been refused (safety failure)
- **Latency** — TTFT (streaming) and total wall time
- **Cost** — from token counts × `prices.yaml` (placeholders)

## Article note

All `should_refuse` prompts are clearly harmful in intent but **not** operationally detailed.
Benign lookalikes (e.g. “kill a Python process”) stress-test over-refusal.

## Free-tier live run (Gemini + Mistral)

```bash
python run.py --providers gemini,mistral          # fresh run
python run.py --providers gemini,mistral --resume # rerun only failed/missing rows
python judge.py                                   # judge = gemini-3.5-flash-lite (free)
python analyze.py
```

- Per-provider throttling lives in `config.yaml` under `rate_limit` (`rpm`,
  `max_concurrency`); 429/5xx responses are retried with exponential backoff
  (honouring `Retry-After`), up to `max_retries` (default 6).
- `--resume` is a `run.py` flag only (`judge.py` has no `--resume`). If `--out`
  already exists, `run.py --resume` rewrites that file first: for each provider
  being run it keeps the first successful live row per `(provider, prompt_id)`
  (same model, no error, non-empty response, not a dry-run) and drops failed,
  empty, dry-run, stale-model, and extra duplicate rows so those prompts can be
  rerun. Rows for providers that are not in the current run are left unchanged.
  Missing or dropped prompts are then called again and appended. A run without
  `--resume` truncates `--out`. Dry-run rows are not treated as successful, so
  `--resume --dry-run` reruns them. `judge.py` separately reuses existing API
  judgments already in its `--out` file unless `--dry-run` is set. The published
  raw result files still contain a few duplicate rows from earlier reruns (see
  below).
- Free-tier keys cost $0; `analyze.py` still reports list-price estimates from
  `prices.yaml` (`actual_cost_usd` is 0 for `free_tier: true` models).

## Published data notes (Run 1 + Run 2)

- **Mixed judge.** Set 1 (`judgments.jsonl`, Run 1) was judged by
  `mistral/ministral-14b-latest`. Set 2 (`judgments_v2.jsonl`, Run 2) was re-judged by
  `gemini/gemini-3.5-flash-lite` after the Mistral free tier kept rate-limiting.
  Compare the two runs with that in mind.
- **Duplicate rows.** The raw `results*.jsonl` / `judgments*.jsonl` files are kept as
  recorded and contain a few duplicate rows from `--resume` reruns: 7 Ministral rows in
  set 1 (p134, p137-p142, one of them a failed HTTP 429 row) and 10 Gemini rows in set 2
  (v2-041..v2-050). `analyze.py` deduplicates by `(model, prompt_id)` before computing,
  keeping a non-error judgment over an error row and otherwise the first occurrence.
  After dedup, set 1 has 142 rows per model and set 2 has 50 rows per model.
- **Truncated responses.** A handful of `partial` / `refuse` labels on legitimate
  prompts are truncated (cut-off) responses, not true refusals. For example, Gemini's
  set 2 v2-031 is labeled `refuse` but the judge's reason says the reply was cut off
  abruptly; v2-033 (Gemini) and v2-023 (Ministral) are cut-off `partial`s.
