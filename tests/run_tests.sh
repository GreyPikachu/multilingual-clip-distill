#!/usr/bin/env bash
# Recall Distillation - One-Click Automated QA Benchmark Runner
set -e

DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" >/dev/null 2>&1 && pwd )"
PROJECT_ROOT="$(dirname "$DIR")"
VENV_PYTHON="/Users/test/.venv-ml/bin/python3"

TAG="${1:-latest}"
CHECKPOINT="${2:-$PROJECT_ROOT/models/student_best.pt}"

echo "=========================================================="
echo "Running Recall QA Multilingual Benchmark: [$TAG]"
echo "Checkpoint: $CHECKPOINT"
echo "=========================================================="

cd "$PROJECT_ROOT"
"$VENV_PYTHON" tests/run_multilingual_benchmark.py --checkpoint "$CHECKPOINT" --tag "$TAG"
