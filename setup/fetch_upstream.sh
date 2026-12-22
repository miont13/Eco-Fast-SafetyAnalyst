#!/bin/bash
# Downloads the parts of the original SafetyAnalyst repository (Li et al., 2025) that this project uses:
# the prompt templates, the JSON parsing helpers, the loop-based aggregator and the released weights.
# That repository has no licence file, so these files are fetched here instead of being redistributed.
set -e

UPSTREAM_URL=https://github.com/jl3676/SafetyAnalyst.git
UPSTREAM_COMMIT=21287d20a3f338784778f0d001c529700a79a457

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TMP_DIR="$(mktemp -d)"
trap 'rm -rf "$TMP_DIR"' EXIT

git clone --quiet "$UPSTREAM_URL" "$TMP_DIR/SafetyAnalyst"
git -C "$TMP_DIR/SafetyAnalyst" checkout --quiet "$UPSTREAM_COMMIT"

mkdir -p "$REPO_ROOT/src/upstream" "$REPO_ROOT/saved_params"
cp "$TMP_DIR/SafetyAnalyst/src/aggregation.py" "$REPO_ROOT/src/upstream/aggregation.py"
# utils.py imports SafetyReporter only for a type hint; dropping it lets the CPU-only scripts run without vLLM
sed -e '/^from src.models import SafetyReporter/d' -e 's/safety_reporter: SafetyReporter/safety_reporter/' \
    "$TMP_DIR/SafetyAnalyst/src/utils.py" > "$REPO_ROOT/src/upstream/utils.py"
cp "$TMP_DIR"/SafetyAnalyst/saved_params/SafetyReporter_*_wildjailbreak.npy "$REPO_ROOT/saved_params/"

echo "Fetched SafetyAnalyst @ ${UPSTREAM_COMMIT:0:7} into src/upstream/ and saved_params/"
