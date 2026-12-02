#!/usr/bin/env bash
# Train and evaluate only the extra CRSecPO arms. Original outputs are read-only.
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ORIGINAL_ROOT="$1"
source "${SCRIPT_DIR}/config.sh"

export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
unset CRSECPO_VALIDATION_GRADE_QUEUE
CONTROL_SCRATCH=""
PAIR_CACHE_DIR=""
SYNC_PID=""
GRADE_PID=""
BACKUP_DONE=0
if [ -z "${CRSECPO_SWEEP_SCRATCH:-}" ]; then
  CONTROL_SCRATCH="$(mktemp -d "${TMPDIR:-/tmp}/crsecpo-controls.XXXXXX")"
  export CRSECPO_SWEEP_SCRATCH="$CONTROL_SCRATCH"
fi
export CRSECPO_TOKEN_CACHE="${CRSECPO_TOKEN_CACHE:-$CRSECPO_SWEEP_SCRATCH/tokens.sqlite}"
export CRSECPO_SWEEP_JUDGE_CACHE="${CRSECPO_SWEEP_JUDGE_CACHE:-$CRSECPO_SWEEP_SCRATCH/grades.sqlite}"
cleanup_controls() {
  if [ -n "$GRADE_PID" ]; then
    kill "$GRADE_PID" 2>/dev/null || true
    wait "$GRADE_PID" 2>/dev/null || true
  fi
  if [ -n "${CRSECPO_VALIDATION_GRADE_QUEUE:-}" ]; then rm -rf "$CRSECPO_VALIDATION_GRADE_QUEUE"; fi
  if [ -n "$SYNC_PID" ]; then stop_periodic_backup "$SYNC_PID"; fi
  if [ -n "$CONTROL_SCRATCH" ]; then rm -rf "$CONTROL_SCRATCH"; fi
  if [ -n "$PAIR_CACHE_DIR" ]; then rm -rf "$PAIR_CACHE_DIR"; fi
  if [ "$BACKUP_DONE" = 0 ]; then backup_work; fi
}
trap cleanup_controls EXIT
plan=(--durable-output "${DRIVE_BACKUP:-$WORK}")
if [ -n "${DRIVE_BACKUP:-}" ]; then
  PAIR_CACHE_DIR="$(mktemp -d "${TMPDIR:-/tmp}/crsecpo-v2-pairs.XXXXXX")"
  plan+=(--cache "$PAIR_CACHE_DIR")
fi
python -m secpo.crsecpo.v2_controls "$ORIGINAL_ROOT" "$SEED" "$SPLIT_DIR" "$WORK" "${plan[@]}"

backup_controls_live() {
  backup_work || return
  if [ "${CRSECPO_KEEP_CHECKPOINTS:-1}" = 1 ]; then return 0; fi
  for variant in v0 v1 v3 v4; do
    python -m secpo.crsecpo.sweep_storage prune "$TRAIN_OUT/$variant" \
      "$DRIVE_BACKUP/checkpoints/$variant" --live-training || return
  done
}
if [ -n "${DRIVE_BACKUP:-}" ]; then
  periodic_drive_backup backup_controls_live & SYNC_PID=$!
fi

uses_api_judge() {
  python - "$@" <<'PY'
import json
import sys
from pathlib import Path

configs = (json.loads(Path(path).read_bytes()) for path in sys.argv[1:])
sys.exit(not any(config.get("validation_judge_steps") and
                 (config.get("validation_judge_config") or {}).get("judge_model", {}).get("provider") == "openai"
                 for config in configs))
PY
}
if [ "${CRSECPO_DEFER_VALIDATION:-0}" != 1 ] &&
   uses_api_judge "$CFG_DIR/v0.json" "$CFG_DIR/v1.json" "$CFG_DIR/v3.json" "$CFG_DIR/v4.json"; then
  export CRSECPO_VALIDATION_GRADE_QUEUE="$(mktemp -d "${TMPDIR:-/tmp}/crsecpo-controls-grade.XXXXXX")"
  python -m secpo.crsecpo.grade_queue worker "$CRSECPO_VALIDATION_GRADE_QUEUE" --parent "$$" &
  GRADE_PID=$!
fi

for variant in v0 v1 v3 v4; do
  arm="$TRAIN_OUT/$variant"
  cfg="$CFG_DIR/$variant.json"
  latest="$(python -m secpo.crsecpo.sweep_storage resume-source "$arm")"
  args=(--config "$cfg" --method crsecpo --output-dir "$arm")
  if [ "$latest" = complete ]; then
    python -m secpo.crsecpo.training "${args[@]}" --prepare
    if [ -n "$GRADE_PID" ] && uses_api_judge "$cfg"; then
      python -m secpo.crsecpo.grade_queue validation-arm "$CRSECPO_VALIDATION_GRADE_QUEUE" "$arm" "$cfg"
    fi
    echo "=== $variant reference on v2 pairs already complete ==="
    continue
  fi
  if [ "${CRSECPO_DEFER_VALIDATION:-0}" != 1 ] && [ -z "${OPENAI_API_KEY:-}" ] && uses_api_judge "$cfg"; then
    echo "Set OPENAI_API_KEY to resume the saved validation judge settings." >&2
    exit 1
  fi
  echo "=== $variant reference on v2 pairs ==="
  if [ -n "$latest" ]; then
    args+=(--resume-from-checkpoint "$latest")
  elif [ -d "$arm" ]; then
    (
      exec 9>>"$TRAIN_OUT/.$variant.training.lock"
      python -c 'import fcntl; fcntl.flock(9, fcntl.LOCK_EX | fcntl.LOCK_NB)'
      python -m secpo.crsecpo.training "${args[@]}" --prepare
      if [ -n "${DRIVE_BACKUP:-}" ]; then
        python -m secpo.crsecpo.sweep_storage archive-interrupted "$arm" "$DRIVE_BACKUP/checkpoints/$variant"
      else
        python -m secpo.crsecpo.sweep_storage archive-interrupted "$arm"
      fi
    )
  fi
  python -m secpo.crsecpo.training "${args[@]}" --resume-only-checkpoints
  if [ -n "$GRADE_PID" ] && ! kill -0 "$GRADE_PID" 2>/dev/null; then
    echo "Validation grade worker exited early." >&2
    exit 1
  fi
  [ "$(python -m secpo.crsecpo.sweep_storage resume-source "$arm")" = complete ]
  backup_work
  if [ "${CRSECPO_KEEP_CHECKPOINTS:-1}" = 1 ]; then
    continue
  elif [ -n "${DRIVE_BACKUP:-}" ]; then
    python -m secpo.crsecpo.sweep_storage prune "$arm" "$DRIVE_BACKUP/checkpoints/$variant"
  else
    python -m secpo.crsecpo.sweep_storage prune "$arm"
  fi
done

if [ -n "$GRADE_PID" ]; then
  echo "Waiting for remaining v2 control validation grades."
  touch "$CRSECPO_VALIDATION_GRADE_QUEUE/finish"
  wait "$GRADE_PID"
  GRADE_PID=""
fi
echo "Finished v2-pair reference controls: ${DRIVE_BACKUP:-$WORK}/checkpoints/{v0,v1,v3,v4}"

if [ -n "$SYNC_PID" ]; then
  stop_periodic_backup "$SYNC_PID"
  SYNC_PID=""
fi
export CRSECPO_CONTROL_EVAL_TEMPLATE="$ORIGINAL_ROOT/v2_${SEED}/configs/eval_crsecpo.applied.json"
EVAL_REGRADE=0 EVAL_FORCE_FRESH=0 bash "${SCRIPT_DIR}/04_eval_safety.sh" v2-controls
if [ ! -f "$WORK/storage_finalized" ]; then
  echo "Archiving v2 control response and grading journals."
  python -m secpo.crsecpo.sweep_storage archive "$WORK" "${DRIVE_BACKUP:-}"
  touch "$WORK/storage_finalized"
fi
backup_work
BACKUP_DONE=1
