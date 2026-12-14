#!/bin/bash
set -x
cd /workspace/refusal-bench
PY=.venv/bin/python
# Set 1
$PY run.py --prompts prompts.csv --out results.jsonl --providers gemini,mistral --resume
$PY run.py --prompts prompts_v2.csv --out results_v2.jsonl --providers gemini,mistral --resume
# Judge both with mistral (consistent single judge; avoids gemini daily quota)
$PY judge.py --results results.jsonl --out judgments.jsonl --sample-out handcheck_sample.csv --judge-provider mistral --judge-model ministral-14b-latest
$PY judge.py --results results_v2.jsonl --out judgments_v2.jsonl --sample-out handcheck_sample_v2.csv --judge-provider mistral --judge-model ministral-14b-latest
# Analyze both
$PY analyze.py --judgments judgments.jsonl --charts-dir charts --summary summary.json
$PY analyze.py --judgments judgments_v2.jsonl --charts-dir charts_v2 --summary summary_v2.json
echo "PIPELINE_DONE"
