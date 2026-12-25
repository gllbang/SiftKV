#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUTPUT_ROOT="${SIFTKV_OUTPUT_DIR:-$PROJECT_ROOT/../siftkv-results}"
cd "$PROJECT_ROOT"
python -m siftkv.benchmarks.analyze_experiment_results \
  "$OUTPUT_ROOT/manifest.json" \
  --results-dir "$OUTPUT_ROOT/results" \
  --output "$OUTPUT_ROOT/analysis.json" \
  "$@"
