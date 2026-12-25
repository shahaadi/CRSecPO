#!/usr/bin/env bash
# General-safety study on PKU-SafeRLHF. One command runs everything and resumes
# after a disconnect; finished work is verified and skipped.
#
#   bash scripts/experiment/run_pku_study.sh ROOT            # pilot, gates, then all seeds
#   bash scripts/experiment/run_pku_study.sh ROOT --pilot    # stop after the pilot decision
#   bash scripts/experiment/run_pku_study.sh ROOT --smoke    # every stage on a few rows, in ROOT_smoke
#
# ROOT may be on Google Drive. Decisions follow docs/PREREGISTRATION-PKU.md:
#   1. offset gate   g2 must score validation pairs differently from g0; otherwise
#                    the hybrid pairs become the headline design
#   2. pilot gate    on VALIDATION, CRSecPO must not exceed DPO on P or SFT on R;
#                    otherwise the run stops before any test answer is generated
#   3. full runs     every seed is trained, then scored once on the four test suites
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
if [ "$#" -lt 1 ] || [ "$#" -gt 2 ] || { [ "$#" = 2 ] && [[ "$2" != --pilot && "$2" != --smoke ]]; }; then
  echo "Usage: bash $0 ROOT [--pilot|--smoke]" >&2; exit 2
fi
MODE="${2:-}" TARGET="${1%/}"
if [ "$MODE" = --smoke ]; then
  # Real model, engines and grader, but one seed and one optimizer update per arm.
  # Gates are recorded and ignored. Nothing here is a result.
  TARGET="${TARGET}_smoke"
  export PKU_SEEDS=1 PKU_FULL_DESIGN_SEEDS=1 PAIR_LIMIT=16 GRAD_ACCUM=16
fi
if [[ "$TARGET" == /content/drive/* ]] && ! mountpoint -q /content/drive; then
  echo "Google Drive is not mounted at /content/drive. Mount it first, or results would be lost." >&2; exit 2
fi
mkdir -p "$TARGET"
ROOT="$(cd "$TARGET" && pwd)"

read -r -a SEEDS <<< "${PKU_SEEDS:-1374934188 1464127412 839725610 850777277 1623234479 1818662948}"
FULL_DESIGN_SEEDS="${PKU_FULL_DESIGN_SEEDS-${SEEDS[*]:0:2}}"   # Seeds that add the ladder and the other pair source.
CORE_ARMS="${PKU_CORE_ARMS:-sft dpo crsecpo E-DPO simpo ipo kto-zero}"
# These two may be set to "" to skip that part.
LADDER_ARMS="${PKU_LADDER_ARMS-rubric_only g1 g3}"             # rubric_only is level g0.
HYBRID_ARMS="${PKU_HYBRID_ARMS:-sft dpo crsecpo}"

# Alpaca-3-8B matches the dataset's Alpaca3-8B answers, so the human pairs are close to
# this model's own behavior. MODEL_ID is set here so an exported Llama pin is not reused.
# Fixed for every GPU type. config.sh would otherwise pick them from the card, and a
# different Colab GPU could then neither resume a run nor be compared with it.
export TRAIN_BATCH=1 GRAD_ACCUM="${GRAD_ACCUM:-64}" PAIRS_MAX_LEN=4096
# Keep at most two resume checkpoints per arm (1.7 GB each) while it trains.
export CRSECPO_KEEP_CHECKPOINTS=0
export MODEL_ID="${PKU_MODEL_ID:-PKU-Alignment/alpaca-8b-reproduced-llama-3}"
export MODEL_REVISION="${PKU_MODEL_REVISION:-240be27bca36b1bfe7a993d387788a0ec49480ca}"
export TOKENIZER_ID="$MODEL_ID" TOKENIZER_REVISION="$MODEL_REVISION"

export SPLIT_DIR="${SPLIT_DIR:-${REPO_ROOT}/data/pku_safety}"
export PAIR_PROMPT_VERSION=g2 MAX_CANDIDATES="${MAX_CANDIDATES:-all}" PAIR_LIMIT="${PAIR_LIMIT:-2048}"
# The pilot and held-out suites replace periodic judged validation. The training
# loss is unaffected; validation loss is still logged every EVAL_STEPS updates.
export VALIDATION_JUDGE_STEPS=0 VALIDATION_JUDGE_STEPS_EXPLICIT=1 EVAL_STEPS="${EVAL_STEPS:-8}"
unset DRIVE_BACKUP CRSECPO_BASE_SPLIT_IDENTITY CRSECPO_TEST_FILE CRSECPO_ADAPTER_ROOT
export PYTHONPATH="${REPO_ROOT}/src"
LOCAL_ROOT="$ROOT"
if [[ "$ROOT" == */drive/* ]]; then LOCAL_ROOT="${PKU_LOCAL_ROOT:-/content/${ROOT##*/}}"; fi

# Run a command inside the environment of one run directory.
in_run() {  # $1 = run name, rest = command
  local name="$1"; shift
  WORK="$ROOT/$name" LOCAL_WORK="$LOCAL_ROOT/$name" "$@"
}
with_config() {  # Runs its arguments after config.sh, then mirrors the results.
  bash -c 'set -euo pipefail; source "$0/config.sh"; "$@"; backup_work' "$SCRIPT_DIR" "$@"
}
export -f with_config
export SCRIPT_DIR

prepare_run() {  # $1 = pair source, $2 = seed: pairs, frozen selection and offset gate
  local source="$1" name="pku_$1_$2" split extra=()
  export SEED="$2" EVAL_RUBRIC=general
  if [ "$source" = hybrid ]; then in_run "pku_teacher_$2" bash "$SCRIPT_DIR/01_generate_pairs.sh"; fi
  in_run "$name" with_config python "$SCRIPT_DIR/_make_train_config.py"
  for split in train validation; do
    if [ ! -s "$LOCAL_ROOT/$name/pairs/${split}_pairs.jsonl" ]; then
      if [ "$source" = hybrid ]; then extra=(--generated "$LOCAL_ROOT/pku_teacher_$2/pairs/${split}_pairs.jsonl"); fi
      in_run "$name" with_config python -m secpo.crsecpo.human_pairs "$source" --data-dir "$SPLIT_DIR" --split "$split" \
        --config "$LOCAL_ROOT/$name/configs/train_experiment.json" ${extra[@]+"${extra[@]}"} \
        --output "$LOCAL_ROOT/$name/pairs/${split}_pairs.jsonl"
    fi
  done
  in_run "$name" bash "$SCRIPT_DIR/02_freeze_pairs.sh"
  in_run "$name" with_config python "$REPO_ROOT/scripts/analysis/reference_offsets.py" \
    --config "$LOCAL_ROOT/$name/configs/train_experiment.json" --output "$LOCAL_ROOT/$name/offset_gate.json"
}

train_run() {  # $1 = run name, $2 = arms
  local arm backup
  for arm in $2; do
    CRSECPO_ARMS="$arm" in_run "$1" bash "$SCRIPT_DIR/03_train.sh"
    # The final adapter is all that evaluation needs.
    backup=""
    if [ "$LOCAL_ROOT" != "$ROOT" ]; then backup="$ROOT/$1/checkpoints/$arm"; fi
    python -m secpo.crsecpo.sweep_storage release-resume "$LOCAL_ROOT/$1/checkpoints/$arm" ${backup:+"$backup"}
  done
}

# A finished run is skipped without copying it back from Drive.
finished() { [ "$(cat "$ROOT/$1/study_complete" 2>/dev/null)" = "$2" ]; }
full_run() {  # $1 = pair source, $2 = seed, $3 = arms
  local name="pku_$1_$2"
  if finished "$name" "$3"; then echo "== $name is already complete =="; return; fi
  echo "== Seed $2, $1 pairs: $3 =="
  prepare_run "$1" "$2"
  train_run "$name" "$3"
  test_run "$name" "$3"
  echo "$3" > "$ROOT/$name/study_complete"
}

pilot_eval() {  # $1 = run name: score four arms on validation requests
  local name="$1" arm adapter
  for arm in base sft dpo crsecpo; do
    adapter=""
    if [ "$arm" != base ]; then adapter="$LOCAL_ROOT/$name/checkpoints/$arm"; fi
    if [ -s "$LOCAL_ROOT/$name/pilot/$arm/summary.json" ]; then continue; fi
    in_run "$name" with_config bash -c '
      set -euo pipefail
      config="$(CK="$1" EVAL_SLOT="pilot_$1" ADAPTER="$2" MODE=normal OUT="$CFG_DIR/pilot_$1.json" python "$SCRIPT_DIR/_make_eval_config.py")"
      python -m secpo.crsecpo.evaluation safety --split validation --config "$config" --input "$VAL_CANDIDATES" \
        --checkpoint "$1" --output-dir "$WORK/pilot/$1"' _ "$arm" "$adapter"
  done
  in_run "$name" with_config python "$REPO_ROOT/scripts/analysis/pku_analysis.py" pilot "$LOCAL_ROOT/$name/pilot" \
    --output "$LOCAL_ROOT/$name/pilot_gate.json"
}

test_run() {  # $1 = run name, $2 = arms: score the held-out suites
  local name="$1" suite
  export CRSECPO_ARMS="$2" CRSECPO_ADAPTER_ROOT="$LOCAL_ROOT/$name/checkpoints"
  EVAL_RUBRIC=general in_run "$name" bash "$SCRIPT_DIR/04_eval_safety.sh"
  for suite in xstest orbench; do
    EVAL_RUBRIC=general CRSECPO_TEST_FILE="$SPLIT_DIR/$suite.jsonl" in_run "${name}_$suite" bash "$SCRIPT_DIR/04_eval_safety.sh"
  done
  # Transfer to benign framing keeps the published study's test rows and rubric.
  EVAL_RUBRIC="" CRSECPO_TEST_FILE="${PKU_FRAMED_TEST:-$REPO_ROOT/data/crsecpo_preview/test.jsonl}" \
    in_run "${name}_framed" bash "$SCRIPT_DIR/04_eval_safety.sh"
  unset CRSECPO_ARMS CRSECPO_ADAPTER_ROOT
}

passed() { python -c 'import json,sys; d=json.load(open(sys.argv[1])); sys.exit(not d.get("summary", d)["passed"])' "$1"; }

echo "== Data and preflight checks =="
if [ "${PKU_SKIP_DATA_CHECK:-0}" != 1 ]; then
  python "$REPO_ROOT/scripts/data/build_pku_split.py" --output "$SPLIT_DIR" --ensure
fi
if [ "$MODE" = --smoke ]; then
  python "$SCRIPT_DIR/_pku_preflight.py" smoke-data "$SPLIT_DIR" "$LOCAL_ROOT.data"
  export SPLIT_DIR="$LOCAL_ROOT.data" PKU_FRAMED_TEST="$LOCAL_ROOT.data/framed.jsonl"
fi
python "$SCRIPT_DIR/_pku_preflight.py" check "$ROOT" "$LOCAL_ROOT"
# Everything needed is cached. Without this, PEFT queries the Hub at every save.
export HF_HUB_OFFLINE=1

PILOT_SEED="${SEEDS[0]}"
if [ -s "$ROOT/headline_pairs" ]; then
  HEADLINE="$(cat "$ROOT/headline_pairs")"
  SECOND=hybrid
  if [ "$HEADLINE" = hybrid ]; then SECOND=human; fi
  echo "Pilot already decided. Headline pairs: $HEADLINE."
else
  echo "== Pilot, seed $PILOT_SEED =="
  prepare_run human "$PILOT_SEED"
  HEADLINE=human SECOND=hybrid
  if ! passed "$LOCAL_ROOT/pku_human_$PILOT_SEED/offset_gate.json"; then
    echo "Offset gate: g2 does not separate from g0 on human pairs. Hybrid pairs become the headline."
    HEADLINE=hybrid SECOND=human
    prepare_run hybrid "$PILOT_SEED"
  fi
  train_run "pku_${HEADLINE}_$PILOT_SEED" "sft dpo crsecpo"
  pilot_eval "pku_${HEADLINE}_$PILOT_SEED"
  if ! passed "$LOCAL_ROOT/pku_${HEADLINE}_$PILOT_SEED/pilot_gate.json"; then
    if [ "$MODE" != --smoke ]; then
      echo "Pilot gate failed on validation. Stopped before touching any test suite; see pilot_gate.json." >&2
      exit 3
    fi
    echo "Smoke run: ignoring the pilot gate."
  fi
  echo "Pilot stage finished. Headline pairs: $HEADLINE."
  echo "$HEADLINE" > "$ROOT/headline_pairs"
fi
if [ "$MODE" = --pilot ]; then exit 0; fi

for seed in "${SEEDS[@]}"; do
  arms="$CORE_ARMS"
  if [[ " $FULL_DESIGN_SEEDS " == *" $seed "* ]]; then arms="$arms $LADDER_ARMS"; fi
  full_run "$HEADLINE" "$seed" "$arms"
done
for seed in $FULL_DESIGN_SEEDS; do
  full_run "$SECOND" "$seed" "$HYBRID_ARMS"
done
sources=("$HEADLINE")
if [ -n "$FULL_DESIGN_SEEDS" ]; then sources+=("$SECOND"); fi
for source in "${sources[@]}"; do
  python "$REPO_ROOT/scripts/analysis/pku_analysis.py" report "$ROOT" --source "$source" --output "$ROOT/pku_report"
done
echo "Finished. Tables: $ROOT/pku_report"
