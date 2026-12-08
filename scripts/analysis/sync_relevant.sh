#!/usr/bin/env bash
# Usage: sync_relevant.sh SWEEP_ROOT RESULTS_ONLY_DIR [--split-dir RELEASE_DIR]
set -euo pipefail
exec "${PYTHON:-python3}" "$(dirname "$0")/sync_results.py" "$@"
