#!/usr/bin/env bash
# Run 00_setup.sh and restart Colab before running this script.
# One random seed, one frozen baseline, and five prompt variants with three arms each.
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
export MAX_CANDIDATES="${MAX_CANDIDATES:-all}"
export OPENAI_JUDGE_MODEL="${OPENAI_JUDGE_MODEL-gpt-5-mini}"

usage() { echo "Usage: bash $0 [--resume SEED]" >&2; }
if [ "$#" -ne 0 ] && { [ "$#" -ne 2 ] || [ "$1" != "--resume" ] || [ -z "$2" ]; }; then
  usage
  exit 2
fi
if [ -n "$OPENAI_JUDGE_MODEL" ] && [ -z "${OPENAI_API_KEY:-}" ]; then
  echo "Set OPENAI_API_KEY for ${OPENAI_JUDGE_MODEL}, or set OPENAI_JUDGE_MODEL='' for the local judge." >&2
  exit 1
fi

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
echo "Resume after an interruption with: bash ${SCRIPT_DIR}/run_prompt_sweep.sh --resume ${SEED}"

BASE_NAME="base_${SEED}"
export BASE_EVAL_DIR="${LOCAL_ROOT}/${BASE_NAME}/eval/base"

has_marker() {
  [ -f "${LOCAL_ROOT}/$1/$2" ] || [ -f "${ROOT}/$1/$2" ]
}
in_run() (
  local name="$1" variant="$2"; shift 2
  export WORK="${ROOT}/${name}" LOCAL_WORK="${LOCAL_ROOT}/${name}" DRIVE_BACKUP=""
  export PAIR_PROMPT_VERSION="$variant"
  "$@"
)
run_stages() {
  local stage
  for stage in "$@"; do bash "${SCRIPT_DIR}/${stage}.sh"; done
}
mark_complete() (
  source "${SCRIPT_DIR}/config.sh"
  touch "${WORK}/$1"
  if ! backup_work; then
    rm -f "${WORK}/$1"
    return 1
  fi
)

if has_marker "$BASE_NAME" sweep_complete; then
  echo "Sweep ${SEED} is already complete."
  exit 0
fi

# Restore the shared baseline after a disconnect even if its eval is finished.
restore_base() ( source "${SCRIPT_DIR}/config.sh"; )
in_run "$BASE_NAME" v2 restore_base
if ! has_marker "$BASE_NAME" run_complete; then
  in_run "$BASE_NAME" v2 bash "${SCRIPT_DIR}/04_eval_safety.sh" base
  in_run "$BASE_NAME" v2 mark_complete run_complete
fi

for variant in v0 v1 v2 v3 v4; do
  name="${variant}_${SEED}"
  if has_marker "$name" run_complete; then
    echo "${name} is already complete."
    continue
  fi
  echo "=== ${name} ==="
  if ! has_marker "$name" pairs_ready; then
    in_run "$name" "$variant" run_stages 01_generate_pairs 02_freeze_pairs
    in_run "$name" "$variant" mark_complete pairs_ready
  fi
  in_run "$name" "$variant" run_stages 03_train
  in_run "$name" "$variant" bash "${SCRIPT_DIR}/04_eval_safety.sh" trained
  in_run "$name" "$variant" run_stages 05_aggregate
  in_run "$name" "$variant" mark_complete run_complete
done

in_run "$BASE_NAME" v2 mark_complete sweep_complete
echo "Finished seed ${SEED}: ${ROOT}/${BASE_NAME} and ${ROOT}/v{0,1,2,3,4}_${SEED}"
