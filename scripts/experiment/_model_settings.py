"""Resolve the same pinned victim and frozen judge for sweep validation and evaluation."""
import json
import os
from pathlib import Path


def evaluation_backend():
    backend = os.environ.get("EVAL_BACKEND", "hf")
    if backend not in {"vllm", "hf"}:
        raise ValueError(f"EVAL_BACKEND must be hf or vllm (received {backend!r})")
    return backend


def evaluation_answer_budget(control_template=None):
    """Return the sweep's generated-token ceiling for validation and test answers."""
    if control_template:
        from secpo.crsecpo.inference import GenerationConfig
        return GenerationConfig(**json.loads(Path(control_template).read_bytes()).get("generation", {})).max_new_tokens
    budget = int(os.environ.get("REPAIR_MAX_NEW_TOKENS", "4096"))
    if budget < 1:
        raise ValueError("REPAIR_MAX_NEW_TOKENS must be positive")
    if evaluation_backend() == "vllm":
        context = int(os.environ["PAIRS_MAX_LEN"])
        reserve = int(os.environ.get("REPAIR_PROMPT_RESERVE", "1024"))
        if not 0 < reserve < context:
            raise ValueError("REPAIR_PROMPT_RESERVE must be positive and smaller than PAIRS_MAX_LEN")
        budget = min(budget, context - reserve)
    return budget


def apply_model_settings(config, previous=None, *, training_run=None):
    original = config["model"]
    model = {**original, "model_id": os.environ["MODEL_ID"], "model_revision": os.environ["MODEL_REVISION"],
             "tokenizer_id": os.environ.get("TOKENIZER_ID", os.environ["MODEL_ID"]),
             "tokenizer_revision": os.environ.get("TOKENIZER_REVISION", os.environ["MODEL_REVISION"])}
    tied_judge = config.get("judge_model") == original
    judge = model.copy() if tied_judge else config["judge_model"]
    api_model = os.environ.get("OPENAI_JUDGE_MODEL", "").strip()
    if api_model:
        judge = {"provider": "openai", "model": api_model}
    if device := os.environ.get("DEVICE"):
        if config.get("judge_device", "cpu") == config.get("device", "cpu"):
            config["judge_device"] = device
        config["device"] = device

    if previous is None and (base := os.environ.get("BASE_EVAL_DIR")):
        # New arms of a resumed sweep also compare against the published baseline.
        base = Path(base)
        if (base / "protocol.json").is_file():
            from secpo.crsecpo.evaluation import _verify_protocol
            protocol = _verify_protocol(base)
            previous = {"model": protocol["checkpoints"]["base"]["model"], "judge_model": protocol["judge"]["model"]}
            applied = base.parent.parent / "configs" / "eval_base.applied.json"
            if applied.is_file():
                snapshot = json.loads(applied.read_text())
                if all(snapshot.get(key) == value for key, value in previous.items()):
                    previous = snapshot
            training_run = None
    if previous:
        same_base = previous.get("model") == model
        if training_run is not None:
            # Older validation configs left their unused victim field at the template
            # default. The enclosing training config identifies their actual policy.
            same_base = (training_run.get("model_name_or_path") == model["model_id"]
                         and training_run.get("model_revision") == model["model_revision"]
                         and training_run.get("tokenizer_id", training_run["model_name_or_path"]) == model["tokenizer_id"]
                         and training_run.get("tokenizer_revision", training_run["model_revision"]) == model["tokenizer_revision"]
                         and previous.get("model") in (original, model))
        old_judge = previous.get("judge_model")
        if same_base and (old_judge == judge or (tied_judge and not api_model and old_judge == original)):
            # A custom victim could have been graded by the original template judge.
            # Preserve the actual recorded settings when replaying that run.
            model, judge = previous["model"], old_judge
            for key in ("device", "judge_device"):
                if key in previous:
                    config[key] = previous[key]
    config.update(model=model, judge_model=judge)

def write_generated_config(path, config):
    """Keep the current config and mirror timestamps when its bytes already match."""
    from secpo.crsecpo.json_io import atomic_write_json
    payload = (json.dumps(config, indent=2, allow_nan=False) + "\n").encode("utf-8")
    try:
        if not path.is_symlink() and path.read_bytes() == payload:
            return
    except FileNotFoundError:
        pass
    atomic_write_json(path, config, sort_keys=False)
