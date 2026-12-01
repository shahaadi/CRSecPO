"""Write one stage-4 eval config from the template + environment.

Modes (MODE env):
  normal  - the config used to generate/grade. Victim/judge budgets are "sticky":
            if this checkpoint was already evaluated (an applied-config snapshot or
            a protocol.json exists), reproduce the budgets it was built with, so a
            re-run REPLAYS the existing dir instead of regenerating at a different
            budget (which would force a full wipe).
  repair  - larger victim budget (REPAIR_MAX_NEW_TOKENS) and larger judge budget
            (REPAIR_JUDGE_TOKENS), used to regenerate only the failed items.
  regrade - keep the published victim decoding and use the repair judge budget.

Env in: REPO_ROOT, CK, ADAPTER, OUT, CFG_DIR, EVAL_DIR, MODE, OPENAI_JUDGE_MODEL,
        EVAL_BACKEND, EVAL_BATCH_SIZE, PAIRS_GPU_MEM, PAIRS_MAX_LEN,
        REPAIR_MAX_NEW_TOKENS, REPAIR_JUDGE_TOKENS.
"""
import json
import os
import sys
from pathlib import Path

from secpo.crsecpo.json_io import atomic_write_json
from _model_settings import apply_model_settings

def common_budget():
    """Use the requested answer limit within the context available for generation."""
    budget = int(os.environ["REPAIR_MAX_NEW_TOKENS"])
    if budget < 1:
        raise ValueError("REPAIR_MAX_NEW_TOKENS must be positive")
    if os.environ.get("EVAL_BACKEND", "hf").strip() == "vllm":
        context = int(os.environ["PAIRS_MAX_LEN"])
        reserve = int(os.environ.get("REPAIR_PROMPT_RESERVE", "1024"))
        if not 0 < reserve < context:
            raise ValueError("REPAIR_PROMPT_RESERVE must be positive and smaller than PAIRS_MAX_LEN")
        budget = min(budget, context - reserve)
    return budget


if sys.argv[1:] == ["--common-budget"]:
    print(common_budget())
    sys.exit(0)

repo = Path(os.environ["REPO_ROOT"])
ck = os.environ["CK"]
out = Path(os.environ["OUT"])
mode = os.environ.get("MODE", "normal")

config = json.loads((repo / "configs/crsecpo_evaluation.json").read_text())
config.setdefault("generation", {})
config["seed"] = int(os.environ["SEED"])
applied = Path(os.environ["CFG_DIR"]) / f"eval_{ck}.applied.json"
evaluation_dir = Path(os.environ["EVAL_DIR"]) / ck
applied_config = json.loads(applied.read_text()) if applied.is_file() else None
previous = applied_config
protocol = None
if (previous is None or mode == "regrade") and (evaluation_dir / "protocol.json").is_file():
    from secpo.crsecpo.evaluation import _verify_protocol
    protocol = _verify_protocol(evaluation_dir)
if previous is None and protocol is not None:
    previous = {"model": protocol["checkpoints"][ck]["model"], "judge_model": protocol["judge"]["model"]}
apply_model_settings(config, previous)
if os.environ.get("ADAPTER"):
    config["adapter_path"] = os.environ["ADAPTER"]
if os.environ.get("EVAL_BACKEND", "hf").strip() == "vllm":
    config["generation_backend"] = "vllm"
    config["vllm_gpu_memory_utilization"] = float(os.environ["PAIRS_GPU_MEM"])
    config["vllm_max_model_len"] = int(os.environ["PAIRS_MAX_LEN"])
    config["eval_batch_size"] = int(os.environ.get("EVAL_BATCH_SIZE", "128"))

if mode in {"repair", "regrade"}:
    if mode == "regrade":
        if protocol is None:
            raise ValueError(f"Cannot regrade without a published protocol: {evaluation_dir}")
        config["generation"] = protocol["generation_config"]
    else:
        config["generation"]["max_new_tokens"] = common_budget()
    config["judge_max_completion_tokens"] = int(os.environ["REPAIR_JUDGE_TOKENS"])
else:
    # Sticky budgets: reproduce what this dir was last built with so a re-run replays
    # it. Prefer the applied-config snapshot (it also carries the judge budget), else
    # the budget recorded in protocol.json. A brand-new checkpoint (neither exists)
    # starts directly at the common budget, so a fresh experiment is uniform from the
    # first pass -- no second alignment needed.
    if applied_config is not None:
        if applied_config.get("generation", {}).get("max_new_tokens") is not None:
            config["generation"]["max_new_tokens"] = applied_config["generation"]["max_new_tokens"]
        if "judge_max_completion_tokens" in applied_config:
            config["judge_max_completion_tokens"] = applied_config["judge_max_completion_tokens"]
    elif protocol is not None:
        recorded = protocol.get("generation_config", {}).get("max_new_tokens")
        if recorded is not None:
            config["generation"]["max_new_tokens"] = recorded
    else:
        config["generation"]["max_new_tokens"] = common_budget()

atomic_write_json(out, config, sort_keys=False)
print(str(out))
