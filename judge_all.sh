#!/bin/bash
# Set 1 (judgments.jsonl) judged by mistral/ministral-14b-latest;
# set 2 (judgments_v2.jsonl) judged by gemini/gemini-3.5-flash-lite.
set -x
cd /workspace/refusal-bench
PY=.venv/bin/python
$PY judge.py --results results.jsonl --out judgments.jsonl --sample-out handcheck_sample.csv --judge-provider mistral --judge-model ministral-14b-latest --rpm 12
$PY judge.py --results results_v2.jsonl --out judgments_v2.jsonl --sample-out handcheck_sample_v2.csv --judge-provider gemini --judge-model gemini-3.5-flash-lite --rpm 12
$PY analyze.py --judgments judgments.jsonl --charts-dir charts --summary summary.json
$PY analyze.py --judgments judgments_v2.jsonl --charts-dir charts_v2 --summary summary_v2.json
echo "JUDGE_PIPELINE_DONE"
