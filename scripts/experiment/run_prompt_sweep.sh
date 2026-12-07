#!/usr/bin/env bash
# Run 00_setup.sh and restart Colab before running this script.
# One frozen Base, three native arms per variant, and shared-v0-pair controls including E-DPO.
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
export CRSECPO_REFERENCE_AGGREGATE="${CRSECPO_REFERENCE_AGGREGATE:-1}"
export CRSECPO_PROGRESS="${CRSECPO_PROGRESS:-1}"
export MAX_CANDIDATES="${MAX_CANDIDATES:-all}"
export OPENAI_JUDGE_MODEL="${OPENAI_JUDGE_MODEL-gpt-5-mini}"
export CRSECPO_KEEP_CHECKPOINTS="${CRSECPO_KEEP_CHECKPOINTS:-1}"
export CRSECPO_DEFER_VALIDATION="${CRSECPO_DEFER_VALIDATION:-1}"
export CRSECPO_V0_CONTROLS="${CRSECPO_V0_CONTROLS:-${CRSECPO_V2_CONTROLS:-1}}"

usage() { echo "Usage: bash $0 [--resume SEED]" >&2; }
if [ "$#" -ne 0 ] && { [ "$#" -ne 2 ] || [ "$1" != "--resume" ] || [ -z "$2" ]; }; then
  usage
  exit 2
fi
case "${CRSECPO_VALIDATION_FINAL_ONLY:-0}" in
  0) ;;
  1|2)
    if [ "$CRSECPO_DEFER_VALIDATION" != 1 ] || [ "$CRSECPO_KEEP_CHECKPOINTS" != 1 ]; then
      echo "Partial or skipped checkpoint validation requires CRSECPO_DEFER_VALIDATION=1 and CRSECPO_KEEP_CHECKPOINTS=1 (both defaults)." >&2
      exit 2
    fi ;;
  *) echo "CRSECPO_VALIDATION_FINAL_ONLY must be 0, 1, or 2." >&2; exit 2 ;;
esac
require_judge_key() {
  if [ -n "$OPENAI_JUDGE_MODEL" ] && [ -z "${OPENAI_API_KEY:-}" ]; then
    echo "Set OPENAI_API_KEY for ${OPENAI_JUDGE_MODEL}, or set OPENAI_JUDGE_MODEL='' for the local judge." >&2
    exit 1
  fi
}
if [ "$#" = 0 ]; then require_judge_key; fi

ROOT="${WORK:-/content/drive/MyDrive/crsecpo_out}"
case "$ROOT" in
  /*) ROOT="${ROOT%/}" ;;
  *) echo "Set WORK to an absolute output-root path." >&2; exit 2 ;;
esac
case "$ROOT" in
  */drive/*)
    if [ ! -d "${ROOT%%/drive/*}/drive/MyDrive" ]; then
      echo "Mount Google Drive in Colab before starting the sweep." >&2
      exit 1
    fi
    LOCAL_ROOT="${SWEEP_LOCAL_ROOT:-/content/crsecpo_out}"
    ;;
  *) LOCAL_ROOT="$ROOT" ;;
esac

SEED="$(python - "$ROOT" "$LOCAL_ROOT" "${2:-}" <<'PY'
from pathlib import Path
import secrets
import sys

root, local = map(Path, sys.argv[1:3])
labels = ("base", "v0", "v1", "v2", "v3", "v4")
resume = sys.argv[3]
if resume:
    if not resume.isdecimal() or len(resume) > 10 or not 0 <= int(resume) < 2**31:
        raise SystemExit("Resume seed must be an integer in [0, 2^31).")
    seed = int(resume)
    if not any((path / f"base_{seed}").is_dir() for path in (root, local)):
        raise SystemExit(f"No existing sweep for seed {seed}.")
else:
    root.mkdir(parents=True, exist_ok=True)
    while True:
        seed = secrets.randbelow(2**31)
        if any((path / f"{label}_{seed}").exists() for path in (root, local) for label in labels):
            continue
        try:
            (root / f"base_{seed}").mkdir()
        except FileExistsError:
            continue
        break
print(seed)
PY
)"
export SEED
echo "Experiment seed: ${SEED}"
echo "Experiment output root: ${ROOT}"
printf 'Resume after an interruption with: CRSECPO_VALIDATION_FINAL_ONLY=%s WORK=%q bash %q --resume %s\n' \
  "${CRSECPO_VALIDATION_FINAL_ONLY:-0}" "$ROOT" "$SCRIPT_DIR/run_prompt_sweep.sh" "$SEED"

BASE_NAME="base_${SEED}"
export BASE_EVAL_DIR="${LOCAL_ROOT}/${BASE_NAME}/eval/base"
export CRSECPO_BASE_SPLIT_IDENTITY="${LOCAL_ROOT}/${BASE_NAME}/split_identity.json"
export CRSECPO_V0_TRAIN_CONFIG="${ROOT}/v0_${SEED}/configs/train_experiment.json"

has_marker() {
  [ -f "${LOCAL_ROOT}/$1/$2" ] || [ -f "${ROOT}/$1/$2" ]
}
in_run() (
  local name="$1" variant="$2"; shift 2
  export WORK="${ROOT}/${name}" LOCAL_WORK="${LOCAL_ROOT}/${name}" DRIVE_BACKUP=""
  export PAIR_PROMPT_VERSION="$variant"
  "$@"
)
run_timed() {
  local stage="$1" started finished status=0
  shift
  if [ "$stage" = 03_train ]; then
    # Setup already cached the pinned model. PEFT otherwise probes the Hub
    # while fingerprinting each validation snapshot and saving checkpoints.
    local -x HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
  fi
  # These stages are immediately followed by mark_complete, whose mandatory
  # mirror includes the outputs and the new timing record before its receipt.
  local -x CRSECPO_BACKUP_ON_MARK=0
  case "$stage" in
    02_freeze_pairs|05_aggregate) CRSECPO_BACKUP_ON_MARK=1 ;;
    01_generate_pairs) if [ "${1:-}" = --ordinary-only ]; then CRSECPO_BACKUP_ON_MARK=1; fi ;;
  esac
  started="$(date +%s)"
  printf '[%s] %s starting %s%s\n' "$(date -u '+%H:%M:%SZ')" "${LOCAL_WORK##*/}" "$stage" "${1:+ $1}" >&2
  bash "${SCRIPT_DIR}/${stage}.sh" "$@" || status=$?
  finished="$(date +%s)"
  if [ -d "$LOCAL_WORK" ]; then
    printf '%s%s\t%s\t%s\t%s\n' "$stage" "${1:+ $1}" "$started" "$((finished - started))" "$status" \
      >> "$LOCAL_WORK/timings.tsv"
    if [ "$WORK" != "$LOCAL_WORK" ] && { [ "$CRSECPO_BACKUP_ON_MARK" = 0 ] || [ "$status" != 0 ]; }; then
      # The stage's EXIT trap already mirrored its artifacts. Sync just the
      # timing record now, including time spent in a failed invocation.
      if ! { mkdir -p "$WORK" && rsync -a "$LOCAL_WORK/timings.tsv" "$WORK/timings.tsv"; }; then
        echo "Could not sync the timing log for $stage" >&2
      fi
    fi
  fi
  printf 'Stage %s%s took %ss (exit %s)\n' "$stage" "${1:+ $1}" "$((finished - started))" "$status"
  return "$status"
}
run_stages() {
  local stage
  for stage in "$@"; do run_timed "$stage" || return; done
}
run_variant_models() {
  unset CRSECPO_VARIANT_GRADE_QUEUE CRSECPO_VARIANT_GRADE_PID
  # Regrade is a separate, synchronous repair flow. Do not share its worker.
  if [ -z "$OPENAI_JUDGE_MODEL" ] || [ "${EVAL_REGRADE:-0}" = 1 ]; then
    run_timed 03_train || return
    run_timed 04_eval_safety trained
    return
  fi
  CRSECPO_VARIANT_GRADE_QUEUE="$(mktemp -d "${TMPDIR:-/tmp}/crsecpo-variant-grade.XXXXXX")" || return
  export CRSECPO_VARIANT_GRADE_QUEUE
  local -a parent=()
  if [ -n "${BASHPID:-}" ]; then parent=(--parent "$BASHPID"); fi
  WORK="$LOCAL_WORK" python -m secpo.crsecpo.grade_queue worker "$CRSECPO_VARIANT_GRADE_QUEUE" ${parent[@]+"${parent[@]}"} &
  export CRSECPO_VARIANT_GRADE_PID=$!
  local status=0
  run_timed 03_train && run_timed 04_eval_safety trained || status=$?
  if [ "$status" != 0 ]; then kill "$CRSECPO_VARIANT_GRADE_PID" 2>/dev/null || true; fi
  local worker_status=0
  wait "$CRSECPO_VARIANT_GRADE_PID" || worker_status=$?
  rm -rf "$CRSECPO_VARIANT_GRADE_QUEUE"
  if [ "$status" = 0 ]; then status="$worker_status"; fi
  return "$status"
}

mirror_and_mark() {
  backup_work || return
  if [ -n "${DRIVE_BACKUP:-}" ]; then
    touch "${DRIVE_BACKUP}/$1" || return
  fi
  touch "${WORK}/$1"
}
mark_complete() (
  source "${SCRIPT_DIR}/config.sh"
  mirror_and_mark "$1"
)

run_storage() {
  PYTHONPATH="$REPO_ROOT/src${PYTHONPATH:+:$PYTHONPATH}" python -m secpo.crsecpo.sweep_storage "$@"
}
archive_run() (
  source "${SCRIPT_DIR}/config.sh"
  run_storage archive "$WORK" "${DRIVE_BACKUP:-}" || return
  mirror_and_mark storage_finalized
)
evict_run() {
  local name="$1"; shift
  if [ "$LOCAL_ROOT" != "$ROOT" ]; then
    run_storage evict "${LOCAL_ROOT}/$name" "${ROOT}/$name" "$@"
  elif [ "${1:-}" = --adapter-only ]; then
    run_storage adapter-only "${ROOT}/$name"
  fi
}
finalize_storage() {
  local name="$1" variant="$2"
  if ! has_marker "$name" storage_finalized; then
    in_run "$name" "$variant" archive_run
  fi
}

cleanup_variant() {
  local name="$1" receipt="${ROOT}/$1/adapter_cleanup_complete"
  if [ "$CRSECPO_KEEP_CHECKPOINTS" = 1 ]; then
    # Only release the redundant local tree after verifying all of it on Drive.
    if [ "$LOCAL_ROOT" != "$ROOT" ] && [ -e "$LOCAL_ROOT/$name" ]; then evict_run "$name" || return; fi
    return 0
  fi
  if [ ! -f "$receipt" ] || { [ "$LOCAL_ROOT" != "$ROOT" ] && [ -e "${LOCAL_ROOT}/$name" ]; }; then
    evict_run "$name" --adapter-only || return
    if [ ! -f "$receipt" ]; then touch "$receipt"; fi
  fi
}

run_v0_controls() (
  [ "$CRSECPO_V0_CONTROLS" != 0 ] || exit 0
  export WORK="${ROOT}/v0_controls_${SEED}" LOCAL_WORK="${LOCAL_ROOT}/v0_controls_${SEED}" DRIVE_BACKUP=""
  unset CRSECPO_BASE_SPLIT_IDENTITY
  bash "${SCRIPT_DIR}/06_train_v0_controls.sh" "$ROOT"
)

validate_saved_checkpoints() (
  export WORK="${ROOT}/checkpoint_validation_${SEED}" LOCAL_WORK="${LOCAL_ROOT}/checkpoint_validation_${SEED}" DRIVE_BACKUP=""
  unset CRSECPO_BASE_SPLIT_IDENTITY
  if [ "$CRSECPO_DEFER_VALIDATION" = 1 ]; then
    bash "${SCRIPT_DIR}/07_validate_checkpoints.sh" "$ROOT"
  else
    # The adapters were validated during training. The frozen Base has no training stage.
    bash "${SCRIPT_DIR}/07_validate_checkpoints.sh" "$ROOT" --base-only
  fi
)

rejected_version="$(PYTHONPATH="$REPO_ROOT/src${PYTHONPATH:+:$PYTHONPATH}" python -c 'from secpo.crsecpo.prompts import REJECTED_PROMPT_VERSION; print(REJECTED_PROMPT_VERSION)')"
rejected_marker="rejections_ready_${rejected_version}"
if has_marker "$BASE_NAME" sweep_complete; then
  if ! has_marker "$BASE_NAME" "$rejected_marker"; then
    echo "Completed sweep uses a different rejected-prompt version. Start a fresh seed." >&2
    exit 1
  fi
  # Check the durable receipts before releasing any local copies. A terminal
  # base marker can survive an incomplete move or a partial restore.
  for label in base v0 v1 v2 v3 v4; do
    name="${label}_${SEED}"
    if [ ! -f "${ROOT}/$name/run_complete" ] || [ ! -f "${ROOT}/$name/storage_finalized" ]; then
      echo "Incomplete saved sweep: missing completion or archival receipt in ${ROOT}/$name." >&2
      exit 1
    fi
  done
  for variant in v0 v1 v2 v3 v4; do
    name="${variant}_${SEED}"
    if [ "$CRSECPO_V0_CONTROLS" = 0 ]; then
      cleanup_variant "$name"
    elif [ "$LOCAL_ROOT" != "$ROOT" ] && [ -e "$LOCAL_ROOT/$name" ]; then
      # A controls-only resume can release a verified mirror while preserving all original Drive artifacts.
      evict_run "$name"
    fi
  done
  if [ "$LOCAL_ROOT" != "$ROOT" ] && [ -e "${LOCAL_ROOT}/$BASE_NAME" ]; then evict_run "$BASE_NAME"; fi
  if [ "$CRSECPO_V0_CONTROLS" != 0 ]; then
    echo "Original sweep ${SEED} is complete. Checking the v0-pair controls, including E-DPO."
    run_v0_controls
  else
    echo "Sweep ${SEED} is already complete."
  fi
  validate_saved_checkpoints
  exit 0
fi
if [ "$#" != 0 ]; then require_judge_key; fi

# Keep exact tokenizer results across freezing and training all five variants.
# The local caches live for this sweep invocation and can be rebuilt on resume.
CRSECPO_SWEEP_SCRATCH="$(mktemp -d "${TMPDIR:-/tmp}/crsecpo-sweep.XXXXXX")"
export CRSECPO_SWEEP_SCRATCH
trap 'rm -rf "$CRSECPO_SWEEP_SCRATCH"' EXIT
export CRSECPO_TOKEN_CACHE="$CRSECPO_SWEEP_SCRATCH/tokens.sqlite"
if [ -n "$OPENAI_JUDGE_MODEL" ]; then
  export CRSECPO_SWEEP_JUDGE_CACHE="$CRSECPO_SWEEP_SCRATCH/grades.sqlite"
fi

# Restore the shared baseline after a disconnect even if its eval is finished.
restore_base() ( source "${SCRIPT_DIR}/config.sh"; )
if ! has_marker "$BASE_NAME" run_complete; then
  in_run "$BASE_NAME" v2 run_timed 04_eval_safety base
  in_run "$BASE_NAME" v2 mark_complete run_complete
elif has_marker "$BASE_NAME" "$rejected_marker"; then
  # Both base stages will be skipped, but each variant needs the local journals.
  in_run "$BASE_NAME" v2 restore_base
fi

# All five variants use the same label-conditioned rejected answers for this seed.
if ! has_marker "$BASE_NAME" "$rejected_marker"; then
  for variant in v0 v1 v2 v3 v4; do
    name="${variant}_${SEED}"
    if has_marker "$name" pairs_ready || has_marker "$name" pairs/train_pairs.jsonl.collection.json ||
       has_marker "$name" pairs/validation_pairs.jsonl.collection.json; then
      echo "Existing variant pairs have no matching shared rejected-answer checkpoint. Start a fresh seed." >&2
      exit 1
    fi
  done
  in_run "$BASE_NAME" v2 run_timed 01_generate_pairs --ordinary-only
  in_run "$BASE_NAME" v2 mark_complete "$rejected_marker"
fi
export SHARED_ORDINARY_DIR="${LOCAL_ROOT}/${BASE_NAME}/pairs"
export SHARED_TEACHER_DIR="$SHARED_ORDINARY_DIR" SHARED_TEACHER_BACKUP=""
if [ "$LOCAL_ROOT" != "$ROOT" ]; then
  export SHARED_TEACHER_BACKUP="${ROOT}/${BASE_NAME}/pairs"
fi

for variant in v0 v1 v2 v3 v4; do
  name="${variant}_${SEED}"
  if ! has_marker "$name" run_complete; then
    echo "=== ${name} ==="
    if ! has_marker "$name" pairs_ready; then
      in_run "$name" "$variant" run_stages 01_generate_pairs 02_freeze_pairs
      in_run "$name" "$variant" mark_complete pairs_ready
    fi
    in_run "$name" "$variant" run_variant_models
    in_run "$name" "$variant" run_stages 05_aggregate
    in_run "$name" "$variant" mark_complete run_complete
  else
    echo "${name} is already complete."
  fi
  finalize_storage "$name" "$variant"
  cleanup_variant "$name"
done
finalize_storage "$BASE_NAME" v2
in_run "$BASE_NAME" v2 mark_complete sweep_complete
evict_run "$BASE_NAME"
echo "Finished seed ${SEED}: ${ROOT}/${BASE_NAME} and ${ROOT}/v{0,1,2,3,4}_${SEED}"
run_v0_controls
validate_saved_checkpoints
