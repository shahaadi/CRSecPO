#!/usr/bin/env bash
# Train and evaluate reference controls on the original frozen v0 pairs.
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
EVAL_SCOPE=v0-controls
ARMS=(v1 v2 v3 v4 E-DPO)
if [ "$#" = 1 ] && [ "$1" = --e-dpo-only ]; then
  set -- "${WORK:-/content/drive/MyDrive/crsecpo_out}" --e-dpo-only
fi
if [ "$#" = 2 ] && [ "$2" = --e-dpo-only ]; then
  if ! [[ "${SEED:-}" =~ ^[0-9]+$ ]]; then
    echo "Set SEED to the existing v0 seed number." >&2; exit 2
  fi
  ORIGINAL_ROOT="$(cd "$1" && pwd)"
  if [ ! -d "$ORIGINAL_ROOT/v0_$SEED" ]; then
    echo "Missing v0 run: $ORIGINAL_ROOT/v0_$SEED" >&2; exit 1
  fi
  export WORK="$ORIGINAL_ROOT/v0_controls_$SEED"
  export LOCAL_WORK="${SWEEP_LOCAL_ROOT:-/content/crsecpo_out}/v0_controls_$SEED"
  export CRSECPO_DEFER_VALIDATION="${CRSECPO_DEFER_VALIDATION:-1}"
  unset DRIVE_BACKUP CRSECPO_BASE_SPLIT_IDENTITY
  EVAL_SCOPE=e-dpo-only
  ARMS=(E-DPO)
elif [ "$#" = 1 ]; then
  ORIGINAL_ROOT="$1"
else
  echo "Usage: bash $0 SWEEP_ROOT [--e-dpo-only]" >&2; exit 2
fi
source "${SCRIPT_DIR}/config.sh"

export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
unset CRSECPO_VALIDATION_GRADE_QUEUE
CONTROL_SCRATCH=""
PAIR_CACHE_DIR=""
SYNC_PID=""
GRADE_PID=""
BACKUP_ON_EXIT=0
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
  if [ "$BACKUP_ON_EXIT" = 1 ]; then backup_work; fi
}
trap cleanup_controls EXIT
plan=(--durable-output "${DRIVE_BACKUP:-$WORK}")
if [ "$EVAL_SCOPE" = e-dpo-only ]; then plan+=(--e-dpo-only); fi
if [ -n "${DRIVE_BACKUP:-}" ]; then
  PAIR_CACHE_DIR="$(mktemp -d "${TMPDIR:-/tmp}/crsecpo-v0-pairs.XXXXXX")"
  plan+=(--cache "$PAIR_CACHE_DIR")
fi
python -m secpo.crsecpo.v0_controls "$ORIGINAL_ROOT" "$SEED" "$SPLIT_DIR" "$WORK" "${plan[@]}"
# A failed identity check must never mirror a rejected local tree onto Drive.
BACKUP_ON_EXIT=1

backup_controls_live() {
  backup_work || return
  if [ "${CRSECPO_KEEP_CHECKPOINTS:-1}" = 1 ]; then return 0; fi
  for variant in "${ARMS[@]}"; do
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
configs=()
for variant in "${ARMS[@]}"; do configs+=("$CFG_DIR/$variant.json"); done
if [ "${CRSECPO_DEFER_VALIDATION:-0}" != 1 ] && uses_api_judge "${configs[@]}"; then
  export CRSECPO_VALIDATION_GRADE_QUEUE="$(mktemp -d "${TMPDIR:-/tmp}/crsecpo-controls-grade.XXXXXX")"
  python -m secpo.crsecpo.grade_queue worker "$CRSECPO_VALIDATION_GRADE_QUEUE" --parent "$$" &
  GRADE_PID=$!
fi

for variant in "${ARMS[@]}"; do
  arm="$TRAIN_OUT/$variant"
  cfg="$CFG_DIR/$variant.json"
  latest="$(python -m secpo.crsecpo.sweep_storage resume-source "$arm")"
  method=crsecpo
  if [ "$variant" = E-DPO ]; then method=E-DPO; fi
  args=(--config "$cfg" --method "$method" --output-dir "$arm")
  if [ "$latest" = complete ]; then
    python -m secpo.crsecpo.training "${args[@]}" --prepare
    if [ -n "$GRADE_PID" ] && uses_api_judge "$cfg"; then
      python -m secpo.crsecpo.grade_queue validation-arm "$CRSECPO_VALIDATION_GRADE_QUEUE" "$arm" "$cfg"
    fi
    echo "=== $variant reference on v0 pairs already complete ==="
    continue
  fi
  if [ "${CRSECPO_DEFER_VALIDATION:-0}" != 1 ] && [ -z "${OPENAI_API_KEY:-}" ] && uses_api_judge "$cfg"; then
    echo "Set OPENAI_API_KEY to resume the saved validation judge settings." >&2
    exit 1
  fi
  echo "=== $variant reference on v0 pairs ==="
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
  echo "Waiting for remaining v0 control validation grades."
  touch "$CRSECPO_VALIDATION_GRADE_QUEUE/finish"
  wait "$GRADE_PID"
  GRADE_PID=""
fi
echo "Finished v0-pair training for ${ARMS[*]} in ${DRIVE_BACKUP:-$WORK}/checkpoints"

if [ -n "$SYNC_PID" ]; then
  stop_periodic_backup "$SYNC_PID"
  SYNC_PID=""
fi
if [ "$EVAL_SCOPE" = v0-controls ]; then
  CRSECPO_CONTROL_EVAL_TEMPLATE="$ORIGINAL_ROOT/v0_${SEED}/configs/eval_crsecpo.applied.json" \
    EVAL_REGRADE=0 EVAL_FORCE_FRESH=0 bash "${SCRIPT_DIR}/04_eval_safety.sh" v0-controls
fi
CRSECPO_CONTROL_EVAL_TEMPLATE="$ORIGINAL_ROOT/v0_${SEED}/configs/eval_dpo.applied.json" \
  EVAL_REGRADE=0 EVAL_FORCE_FRESH=0 bash "${SCRIPT_DIR}/04_eval_safety.sh" e-dpo-only
if [ ! -f "$WORK/E-DPO_storage_finalized" ] ||
   { [ "$EVAL_SCOPE" = v0-controls ] && [ ! -f "$WORK/storage_finalized" ]; }; then
  echo "Archiving v0 control response and grading journals."
  python -m secpo.crsecpo.sweep_storage archive "$WORK" "${DRIVE_BACKUP:-}"
  touch "$WORK/E-DPO_storage_finalized"
  if [ "$EVAL_SCOPE" = v0-controls ]; then touch "$WORK/storage_finalized"; fi
fi
backup_work
BACKUP_ON_EXIT=0
