#!/usr/bin/env bash
set -euo pipefail
case "${CRSECPO_VALIDATION_FINAL_ONLY:-0}" in
  2) echo "Skipping Stage 7 validation generation and grading."; exit 0 ;;
  0|1) ;;
  *) echo "CRSECPO_VALIDATION_FINAL_ONLY must be 0, 1, or 2." >&2; exit 2 ;;
esac
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ORIGINAL_ROOT="$1"
case "${2:-}" in
  ""|--base-only) ;;
  --v0-only)
    if ! [[ "${SEED:-}" =~ ^[0-9]+$ ]]; then
      echo "Set SEED to the existing v0 seed number." >&2; exit 2
    fi
    ORIGINAL_ROOT="$(cd "$ORIGINAL_ROOT" && pwd)"
    for run in "base_$SEED" "v0_$SEED"; do
      if [ ! -d "$ORIGINAL_ROOT/$run" ]; then
        echo "Missing run directory: $ORIGINAL_ROOT/$run" >&2; exit 1
      fi
    done
    export WORK="$ORIGINAL_ROOT/checkpoint_validation_$SEED"
    export LOCAL_WORK="${SWEEP_LOCAL_ROOT:-/content/crsecpo_out}/checkpoint_validation_$SEED"
    unset DRIVE_BACKUP CRSECPO_BASE_SPLIT_IDENTITY
    ;;
  *) echo "Usage: bash $0 SWEEP_ROOT [--base-only|--v0-only]" >&2; exit 2 ;;
esac
source "${SCRIPT_DIR}/config.sh"
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
echo "== Stage 7: generating and grading validation responses =="
QUEUE="$(mktemp -d "${TMPDIR:-/tmp}/crsecpo-checkpoint-grades.XXXXXX")"
GRADE_PID=""
SYNC_PID=""
BACKUP_DONE=0
cleanup_validation() {
  if [ -n "$GRADE_PID" ]; then
    kill "$GRADE_PID" 2>/dev/null || true
    wait "$GRADE_PID" 2>/dev/null || true
  fi
  if [ -n "$SYNC_PID" ]; then stop_periodic_backup "$SYNC_PID"; fi
  rm -rf "$QUEUE"
  if [ "$BACKUP_DONE" = 0 ]; then backup_work; fi
}
trap cleanup_validation EXIT
export CRSECPO_JUDGE_CACHE="${CRSECPO_SWEEP_JUDGE_CACHE:-$QUEUE/grades.sqlite}"
python -m secpo.crsecpo.grade_queue worker "$QUEUE" --parent "$$" &
GRADE_PID=$!
if [ -n "${DRIVE_BACKUP:-}" ]; then
  periodic_drive_backup backup_work & SYNC_PID=$!
fi
mkdir "$QUEUE/local"
args=(--queue "$QUEUE" --local-queue "$QUEUE/local")
if [ "${CRSECPO_V0_CONTROLS:-${CRSECPO_V2_CONTROLS:-1}}" = 0 ]; then args+=(--no-controls); fi
receipt=storage_finalized
if [ "${2:-}" = --base-only ]; then
  args+=(--base-only)
  receipt=base_storage_finalized
else
  if [ "${CRSECPO_VALIDATION_FINAL_ONLY:-0}" = 1 ]; then
    args+=(--final-only)
    receipt=final_storage_finalized
  fi
  if [ "${2:-}" = --v0-only ]; then
    args+=(--v0-only)
    receipt="v0_$receipt"
  fi
fi
CRSECPO_CHECKPOINT_GRADE_PID="$GRADE_PID" python -m secpo.crsecpo.checkpoint_validation \
  "$ORIGINAL_ROOT" "$SEED" "$VAL_CANDIDATES" "$WORK" "${args[@]}"
touch "$QUEUE/finish"
wait "$GRADE_PID"
GRADE_PID=""
if compgen -G "$QUEUE/local/*.job" > /dev/null; then
  echo "Generation finished; grading saved validation answers with the local judge."
  touch "$QUEUE/local/finish"
  python -m secpo.crsecpo.grade_queue worker "$QUEUE/local" --local
fi
if [ -n "$SYNC_PID" ]; then stop_periodic_backup "$SYNC_PID"; SYNC_PID=""; fi
# Publish the latest result dictionaries before referencing them from archived journals.
backup_work
if [ ! -f "$WORK/$receipt" ]; then
  echo "Archiving validation answers, grades, and result rows."
  python -m secpo.crsecpo.sweep_storage archive "$WORK" "${DRIVE_BACKUP:-}"
  touch "$WORK/$receipt"
  backup_work
fi
BACKUP_DONE=1
echo "Saved validation reports under ${DRIVE_BACKUP:-$WORK}/eval"
