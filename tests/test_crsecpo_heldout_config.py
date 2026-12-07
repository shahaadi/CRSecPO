import json

import pytest

from secpo.crsecpo.evaluation import _hash, _judge_template_sha256
from secpo.crsecpo.heldout_config import heldout_config_for_arm
from secpo.crsecpo.prompts import RUBRIC
from secpo.crsecpo.v0_controls import load_eval_template


def publish(run, slot, cap, context):
    label = "crsecpo" if slot == "v2" else slot
    config = {
        "seed": 42, "model": {"model_id": "model"}, "generation_backend": "vllm",
        "vllm_max_model_len": context, "eval_batch_size": 128,
        "generation": {"max_new_tokens": cap, "temperature": 0.0, "top_p": 1.0},
        "judge_generation": {"max_new_tokens": 384, "temperature": 0.0, "top_p": 1.0},
        "judge_model": {"provider": "openai", "model": "fixture"}, "judge_max_completion_tokens": 16000,
    }
    engine = {"schema_version": "vllm-test", "engine": "vllm", "engine_version": "fixture",
              "dtype": "bfloat16", "max_model_len": context, "sampling_defaults": {"top_k": -1}}
    protocol = {
        "seed": 42, "checkpoints": {label: {"model": config["model"], "backend_identity": {
            **engine, "adapter": {"adapter_sha256": "a" * 64}, "training_complete": True}}},
        "judge": {"model": config["judge_model"]}, "generation_config": config["generation"],
        "judge_config": config["judge_generation"], "judge_max_completion_tokens": 16000,
        "rubric_sha256": _hash(RUBRIC), "judge_template_sha256": _judge_template_sha256(),
    }
    path = run / "configs" / f"eval_{slot}.applied.json"
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(config))
    dest = run / "eval" / slot
    dest.mkdir(parents=True)
    (dest / "protocol.json").write_text(json.dumps({**protocol, "protocol_sha256": _hash(protocol)}))
    return path, config, engine


@pytest.mark.parametrize("run_name,slot,cap,context", [
    ("v1_42", "sft", 4096, 8192), ("v0_controls_42", "v2", 3072, 4096),
    ("v0_controls_42", "E-DPO", 3072, 4096),
])
def test_validation_uses_effective_heldout_limits_and_engine(run_name, slot, cap, context, tmp_path):
    run = tmp_path / run_name
    run.mkdir()
    _, config, engine = publish(run, slot, cap, context)
    actual = heldout_config_for_arm(run / "checkpoints" / slot, 42)
    assert actual == {**config, "heldout_vllm_identity": engine, "adapter_sha256": "a" * 64}


@pytest.mark.parametrize("change", [
    {"generation": {"max_new_tokens": 1024, "temperature": 0.0, "top_p": 1.0}},
    {"vllm_max_model_len": 4096}, {"generation_backend": "hf"}, {"judge_max_completion_tokens": 4096},
])
def test_validation_rejects_drift_in_heldout_config(change, tmp_path):
    path, config, _ = publish(tmp_path, "dpo", 4096, 8192)
    path.write_text(json.dumps({**config, **change}))
    with pytest.raises(ValueError, match="published protocol"):
        heldout_config_for_arm(tmp_path / "checkpoints/dpo", 42)


def test_shared_pair_controls_require_their_own_native_donor_protocol(tmp_path):
    crsecpo_path, crsecpo_config, _ = publish(tmp_path, "crsecpo", 4096, 8192)
    dpo_path, dpo_config, _ = publish(tmp_path, "dpo", 3072, 4096)
    assert load_eval_template(crsecpo_path, 42) == crsecpo_config
    assert load_eval_template(dpo_path, 42, "dpo") == dpo_config
    with pytest.raises(ValueError):
        load_eval_template(crsecpo_path, 42, "dpo")
    # A correctly named file still has to match its own published protocol.
    dpo_path.write_bytes(crsecpo_path.read_bytes())
    with pytest.raises(ValueError, match="published protocol"):
        load_eval_template(dpo_path, 42, "dpo")
