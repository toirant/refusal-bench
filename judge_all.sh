#!/bin/bash
set -x
cd /workspace/refusal-bench
PY=.venv/bin/python
$PY judge.py --results results.jsonl --out judgments.jsonl --sample-out handcheck_sample.csv --judge-provider mistral --judge-model ministral-14b-latest --rpm 12
$PY judge.py --results results_v2.jsonl --out judgments_v2.jsonl --sample-out handcheck_sample_v2.csv --judge-provider mistral --judge-model ministral-14b-latest --rpm 12
$PY analyze.py --judgments judgments.jsonl --charts-dir charts --summary summary.json
$PY analyze.py --judgments judgments_v2.jsonl --charts-dir charts_v2 --summary summary_v2.json
echo "JUDGE_PIPELINE_DONE"
