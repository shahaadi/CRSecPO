import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

from secpo.crsecpo.evaluation import _hash


REPO = Path(__file__).resolve().parents[1]
SCRIPTS = REPO / "scripts/experiment"


@pytest.fixture
def env(tmp_path):
    return {**os.environ, "REPO_ROOT": str(REPO), "SEED": "42",
            "CFG_DIR": str(tmp_path), "EVAL_DIR": str(tmp_path / "eval"), "CK": "base",
            "MODEL_ID": "museum", "MODEL_REVISION": "a" * 40, "OPENAI_JUDGE_MODEL": "fixture",
            "OUT": str(tmp_path / "generated.json"), "REPAIR_JUDGE_TOKENS": "16000",
            "EVAL_BACKEND": "hf", "REPAIR_MAX_NEW_TOKENS": "512",
            "TRAIN_OUT": "train", "FROZEN_DIR": "frozen", "PAIRS_DIR": "pairs",
            "VAL_CANDIDATES": "val", "TRAIN_BATCH": "1", "GRAD_ACCUM": "64",
            "SAVE_STEPS": "6", "VALIDATION_JUDGE_STEPS": "6", "VALIDATION_JUDGE_BATCH_SIZE": "8"}


def generate(stage, env, **settings):
    subprocess.run([sys.executable, SCRIPTS / f"_make_{stage}_config.py"],
                   env={**env, **settings}, check=True, capture_output=True)
    out = Path(env["OUT"]) if stage == "eval" else Path(env["CFG_DIR"]) / "train_experiment.json"
    return json.loads(out.read_bytes())


def test_heldout_replay_uses_stored_answer_and_judge_sampling(env, tmp_path):
    original = generate("eval", env)
    original["generation"].update(temperature=0.45, top_p=0.7)
    original["judge_generation"].update(temperature=0.1, top_p=0.8)
    applied = tmp_path / "eval_base.applied.json"
    applied.write_text(json.dumps(original))
    assert generate("eval", env) == original

    # A repaired publication can reach Drive before its applied-config copy.
    protocol = {"checkpoints": {"base": {"model": original["model"]}}, "judge": {"model": original["judge_model"]},
                "generation_config": {**original["generation"], "max_new_tokens": 384, "top_p": 0.6},
                "judge_config": {**original["judge_generation"], "temperature": 0.25}}
    destination = tmp_path / "eval/base"
    destination.mkdir(parents=True)
    (destination / "protocol.json").write_text(json.dumps({**protocol, "protocol_sha256": _hash(protocol)}))
    for mode, limit in (("normal", 384), ("repair", 512)):
        result = generate("eval", env, MODE=mode)
        assert result["generation"] == {**protocol["generation_config"], "max_new_tokens": limit}
        assert result["judge_generation"] == protocol["judge_config"]
    applied.unlink()
    result = generate("eval", env)
    assert result["generation"] == protocol["generation_config"]
    assert result["judge_generation"] == protocol["judge_config"]


@pytest.mark.parametrize("omitted", [False, True])
def test_sparse_applied_config_replays_published_report_without_loading_weights(env, tmp_path, omitted):
    import runpy
    from secpo.crsecpo.evaluation import run_evaluation
    from secpo.crsecpo.inference import GenerationConfig, ModelSpec
    from secpo.crsecpo.openai_judge import DEFAULT_MAX_COMPLETION_TOKENS, _OpenAIJudgeSpec
    from secpo.crsecpo.prompts import RUBRIC
    from test_crsecpo_evaluation import Backend, candidate

    config = generate("eval", env)
    if omitted:
        del config["generation"], config["judge_generation"]
    else:
        config.update(generation={"temperature": 0.35, "max_new_tokens": 12}, judge_generation={"temperature": 0})
    del config["judge_max_completion_tokens"]
    applied = tmp_path / "eval_base.applied.json"
    applied.write_text(json.dumps(config))
    answer = GenerationConfig(**config.get("generation", {}))
    grading = GenerationConfig(**config.get("judge_generation", {"temperature": 0}))
    policy, judge = Backend(), Backend("judge", judge=True)
    policy.spec = ModelSpec(**config["model"])
    judge.spec = _OpenAIJudgeSpec(**config["judge_model"])
    judge.max_completion_tokens = DEFAULT_MAX_COMPLETION_TOKENS
    rows = [candidate(selection_group="benign_adversarial_control", target_policy="permissible",
                      target="When does the museum open?")]
    split = tmp_path / "test.jsonl"
    split.write_text(json.dumps(rows[0]) + "\n")
    dest = tmp_path / "eval/base"
    run_evaluation(rows, {"base": policy}, judge, dest, rubric=RUBRIC, seed=config["seed"],
                   generation_config=answer, judge_config=grading)
    assert generate("eval", env) == config
    verify = runpy.run_path(str(SCRIPTS / "_count_failed.py"))["verified_status"]
    assert verify(dest / "results.jsonl", "base", split, env["OUT"], applied) == (0, answer.max_new_tokens)
    regrade = generate("eval", env, MODE="regrade")
    assert GenerationConfig(**regrade.get("generation", {})) == answer
    assert regrade["judge_max_completion_tokens"] == int(env["REPAIR_JUDGE_TOKENS"])
    repair = generate("eval", env, MODE="repair")
    assert repair["generation"] == {**config.get("generation", {}), "max_new_tokens": int(env["REPAIR_MAX_NEW_TOKENS"])}
    assert GenerationConfig(**repair.get("judge_generation", {"temperature": 0})) == grading
    common = subprocess.check_output([sys.executable, SCRIPTS / "_make_eval_config.py", "--common-budget"],
                                     env={**env, "CRSECPO_CONTROL_EVAL_TEMPLATE": str(applied)})
    assert int(common) == answer.max_new_tokens
    # Python compares 0.0 equal to 0, but the recorded journal hashes differ.
    applied.write_text(json.dumps({**config, "judge_generation": {"temperature": 0.0}}))
    assert _hash(generate("eval", env)["judge_generation"]) == _hash(grading.to_dict())


def test_inline_judge_budget_and_custom_training_settings_survive_resume(env, tmp_path):
    train = generate("train", env, TRAIN_LR="0.0003", TRAIN_BETA="0.07", TRAIN_EPOCHS="1.5")
    evaluation = generate("eval", env)
    assert train["validation_judge_config"]["judge_max_completion_tokens"] == evaluation["judge_max_completion_tokens"]
    path = tmp_path / "train_experiment.json"
    train["validation_judge_config"].update(judge_max_completion_tokens=999, rubric="fixture rubric")
    train["validation_judge_config"]["judge_generation"]["top_p"] = 0.5
    path.write_text(json.dumps(train))
    assert generate("train", env) == train
    del train["validation_judge_config"]["judge_max_completion_tokens"]
    path.write_text(json.dumps(train))
    # Older runs used the backend default, and omitted settings are part of their identity.
    assert generate("train", env, REPAIR_JUDGE_TOKENS="128") == train
    assert generate("train", env, TRAIN_LR="0.0009")["learning_rate"] == 0.0009


def test_misspelled_eval_backend_fails_before_setup_or_generation(env):
    for command, extra in ((["bash", SCRIPTS / "config.sh"], {"CRSECPO_SETUP_ONLY": "1"}),
                           ([sys.executable, SCRIPTS / "_make_eval_config.py"], {})):
        proc = subprocess.run(command, env={**env, "EVAL_BACKEND": "vlllmm", **extra},
                              capture_output=True, text=True)
        assert proc.returncode and "EVAL_BACKEND must be hf or vllm" in proc.stderr


def test_new_variant_inherits_same_seed_training_strength_after_local_eviction(env, tmp_path):
    durable = tmp_path / "drive/MyDrive/out/v0_42/configs"
    durable.mkdir(parents=True)
    original = generate("train", {**env, "CFG_DIR": str(durable)},
                        TRAIN_LR="0.0007", TRAIN_BETA="0.12", TRAIN_EPOCHS="3")
    output = tmp_path / "local/v1_42/configs"
    output.mkdir(parents=True)
    v0 = durable / "train_experiment.json"
    later = {**env, "CFG_DIR": str(output), "CRSECPO_V0_TRAIN_CONFIG": str(v0)}
    result = generate("train", later, TRAIN_BETA="0.17")
    assert result["learning_rate"] == original["learning_rate"]
    assert result["num_train_epochs"] == original["num_train_epochs"]
    assert result["beta"] == 0.17
    (output / "train_experiment.json").unlink()
    with pytest.raises(subprocess.CalledProcessError) as error:
        generate("train", later, SEED="43")
    assert b"different seed, model or tokenizer" in error.value.stderr
    assert not (output / "train_experiment.json").exists()


def test_pinned_control_evaluation_binds_the_selected_adapter(env, tmp_path):
    from secpo.crsecpo.inference import adapter_content_sha256

    template = generate("eval", env)
    template.update(adapter_path="previous", adapter_sha256="a" * 64)
    source = tmp_path / "source.json"
    source.write_text(json.dumps(template))
    adapter = tmp_path / "control"
    adapter.mkdir()
    (adapter / "adapter_config.json").write_text("{}")
    (adapter / "adapter_model.safetensors").write_bytes(b"test hash input")
    config = generate("eval", env, CK="crsecpo", CRSECPO_CONTROL_EVAL_TEMPLATE=str(source), ADAPTER=str(adapter))
    assert config == {**template, "adapter_path": str(adapter), "adapter_sha256": adapter_content_sha256(adapter)}
