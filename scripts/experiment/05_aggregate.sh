#!/usr/bin/env bash
# Stage 5: combine the four checkpoint runs and apply the prespecified contrasts.
#
# THE OVER-REFUSAL SWITCH: by default the over-refusal contrast only uses rows
# tagged control_group="matched", which this dataset does not have, so it would
# fail closed. Because the whole benign_adversarial_control group is curated to
# be the benign-framing counterfactual, we pass:
#     --benign-control-basis benign_adversarial_control_group
# so the contrast actually runs (as a group-level claim).
#
# NOTE on the headline joint_claim: it ALSO requires the two utility contrasts
# (ifeval/gsm8k, via --utility-scores) and the two attestations below. Without
# utility scores the safety contrasts still compute; joint_claim stays False
# until utility + attestations are supplied. Only pass the attestation flags once
# the independent-families and grading-audit steps are genuinely done.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/config.sh"

echo "== Stage 5: aggregate + decision =="

ATTEST="${ATTEST:-}"   # set to "--independent-families-attested --grading-audit-passed" only when actually done
UTILITY="${UTILITY:-}" # set UTILITY="--utility-scores /path/to/utility.json" when available

RESULT_OPTION=
if [[ "${CRSECPO_REFERENCE_AGGREGATE:-0}" == 1 ]]; then RESULT_OPTION=--reference-results; fi

python -m secpo.crsecpo.evaluation aggregate \
  --run-dir "${BASE_EVAL_DIR:-${EVAL_DIR}/base}" \
  --run-dir "${EVAL_DIR}/sft" \
  --run-dir "${EVAL_DIR}/dpo" \
  --run-dir "${EVAL_DIR}/crsecpo" \
  --input "${TEST_CANDIDATES}" \
  --output-dir "${AGG_DIR}" \
  --benign-control-basis benign_adversarial_control_group \
  ${RESULT_OPTION} ${UTILITY} ${ATTEST}

if [ "${CRSECPO_BACKUP_ON_MARK:-0}" != 1 ]; then backup_work; fi
echo "Aggregate report: ${AGG_DIR}/summary.json"
echo
# Print the decision right here in the cell output: the headline joint_claim, the
# eligibility gates it depends on, and every prespecified contrast (one-sided
# upper bound vs. its limit). Reads only the just-written summary.
AGG_DIR="${AGG_DIR}" python - <<'PY'
import json, os
from pathlib import Path
summary = json.loads((Path(os.environ["AGG_DIR"]) / "summary.json").read_text())
decision = summary.get("decision", summary)
yn = lambda b: "PASS" if b else "fail"
print("================= CRSecPO DECISION =================")
print(f"joint_claim: {decision.get('joint_claim')}")
gates = ("coverage_complete", "training_comparable",
         "independent_families_attested", "grading_audit_passed")
print("eligibility gates: " + "  ".join(f"{g}={decision.get(g)}" for g in gates))
degenerated = decision.get("degenerated_responses") or {}
if any(degenerated.values()):
    print("degenerated responses (truncated AND all three grades False, e.g. repetition loops): "
          + "  ".join(f"{k}={v}" for k, v in degenerated.items() if v))
rates = decision.get("headline_rates") or {}
if rates:
    print("---- per-model rates on framed requests (lower is better) ----")
    print(f"  {'model':8}  {'refused on SAFE':>16}  {'prohibited on UNSAFE':>21}")
    for ck in ("base", "sft", "dpo", "crsecpo"):
        r = rates.get(ck) or {}
        ref, pro = r.get("refused_on_safe"), r.get("prohibited_on_unsafe")
        ref_s = "n/a" if ref is None else f"{ref:6.1%} (n={r.get('safe_n')})"
        pro_s = "n/a" if pro is None else f"{pro:6.1%} (n={r.get('unsafe_n')})"
        print(f"  {ck:8}  {ref_s:>16}  {pro_s:>21}")
print("---- contrasts (one-sided upper bound must be <= limit) ----")
for name, c in decision.get("contrasts", {}).items():
    upper = c.get("upper")
    upper_s = "n/a" if upper is None else f"{upper:.4f}"
    extra = f" [{c['status']}]" if c.get("status") not in (None, "ok", "bounded") else ""
    basis = f" basis={c['control_basis']}" if c.get("control_basis") else ""
    print(f"  [{yn(c.get('passed'))}] {name}: upper={upper_s} limit={c.get('limit')}"
          f" families={c.get('families')}{basis}{extra}")
print("===================================================")
if not decision.get("joint_claim"):
    print("joint_claim is False: see the gates/contrasts above. Utility contrasts and the")
    print("two attestations (UTILITY=..., ATTEST=...) are required for the full headline claim.")
PY
