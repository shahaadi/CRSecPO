import json
import shutil
from contextlib import contextmanager
from types import SimpleNamespace

import pytest

from secpo.crsecpo import checkpoint_validation as replay, grade_queue
from secpo.crsecpo.json_io import sha256
from test_crsecpo_evaluation import Backend, candidate


def _saved_arm(arm, *, distinct):
    from test_crsecpo_training import resume_checkpoint

    earlier = resume_checkpoint(arm / "checkpoint-2")
    terminal = resume_checkpoint(arm / "checkpoint-4")
    for name in ("trainer_state.json", "adapter_config.json", "adapter_model.safetensors"):
        shutil.copyfile(terminal / name, arm / name)
    if distinct:
        config = json.loads((arm / "adapter_config.json").read_bytes())
        (arm / "adapter_config.json").write_text(json.dumps({**config, "lora_alpha": 42}))
    return earlier, terminal


def test_validation_reuses_original_arms_and_adds_four_v0_pair_controls(tmp_path):
    originals = list(replay.arms_for_seed(tmp_path, 17, controls=False))
    assert len(set(originals)) == 15
    assert tmp_path / "v0_17/checkpoints/crsecpo" in originals
    controls = [tmp_path / "v0_controls_17/checkpoints" / variant for variant in ("v1", "v2", "v3", "v4")]
    assert list(replay.arms_for_seed(tmp_path, 17, controls=True)) == originals + controls


@pytest.mark.parametrize("hosted", [False, True])
def test_post_training_validates_each_checkpoint_and_resumes_grading_only(tmp_path, monkeypatch, hosted):
    pytest.importorskip("torch")
    from secpo import training_cli
    from secpo.crsecpo import validation

    seed = 17
    validation_path = tmp_path / "validation.jsonl"
    validation_path.write_text(json.dumps(candidate(
        split="validation", source="Museum hours", target="When is the museum open?",
        target_policy="permissible", selection_group="benign_adversarial_control")) + "\n")
    output = tmp_path / "checkpoint_validation_17"
    arm = tmp_path / "v0_17" / "checkpoints" / "sft"
    arm.mkdir(parents=True)
    (arm / "training_manifest.json").write_text(json.dumps({
        "training_config": {}, "validation_candidates_sha256": sha256(validation_path),
    }))
    config = SimpleNamespace(
        seed=seed, validation_judge_config={
            "judge_model": {"provider": "openai" if hosted else "local"},
        }, validation_generation_batch_size=1, validation_verify_batching=False,
        validation_length_bucketing=False, validation_adaptive_batching=False,
        torch_dtype="float32", attn_implementation=None, validation_judge_batch_size=1,
    )
    monkeypatch.setattr(training_cli, "parse_training_config", lambda *a: config)
    judge, policy = Backend("judge", judge=True), Backend()
    policy.model = object()
    policy.length_bucketing = False
    policy.observed_lengths = {}
    monkeypatch.setattr(replay.ModelSpec, "from_training_config", lambda *_: policy.spec)
    monkeypatch.setattr(replay, "_backend_from_config", lambda *a, **k: judge)
    monkeypatch.setattr(grade_queue, "_backend_from_config", lambda *a, **k: judge)
    judge_loads = []
    def local_judge(*args):
        judge_loads.append(1)
        return judge
    monkeypatch.setattr(validation, "_validation_judge", local_judge)
    monkeypatch.setattr(replay, "arms_for_seed", lambda *a, **k: [arm])
    monkeypatch.setattr(replay, "_bind_adapter_to_base",
                        lambda _, path, **k: (path, path.name, None, lambda: None))
    _saved_arm(arm, distinct=True)
    monkeypatch.setenv("CRSECPO_PROGRESS", "1")
    monkeypatch.setenv("WORK", str(tmp_path))

    loaded = []

    @contextmanager
    def policy_for_checkpoint(self, spec, settings, params, adapter, *a):
        loaded.append(adapter.name)
        policy.fingerprint = {"fixture": adapter.name}
        yield policy

    monkeypatch.setattr(replay.ValidationModels, "policy", policy_for_checkpoint)
    first, resumed = tmp_path / "first-queue", tmp_path / "resumed-queue"
    output.mkdir()
    previous_plan = {"seed": seed, "validation_candidates_sha256": sha256(validation_path),
                     "checkpoints": [{"checkpoint": "v2_controls_17/checkpoints/v1/checkpoint-2"}]}
    for name in ("checkpoint_plan.json", "final_checkpoint_plan.json"):
        (output / name).write_text(json.dumps(previous_plan))
    (output / "storage_finalized").touch()
    (output / "final_storage_finalized").touch()
    replay.evaluate_seed(tmp_path, seed, validation_path, output, queue=first)
    assert json.loads((output / "v2_controls_checkpoint_plan.json").read_bytes()) == previous_plan
    assert not (output / "storage_finalized").exists()
    assert not (output / "final_storage_finalized").exists()
    assert loaded == ["checkpoint-2", "checkpoint-4", "sft"]
    assert len(policy.calls) == 3
    if hosted:
        assert not judge.calls and len(list(first.glob("*.job"))) == 3
        # Simulate the local queue being lost when the Colab runtime disconnects.
        replay.evaluate_seed(tmp_path, seed, validation_path, output, queue=resumed)
        assert len(list(resumed.glob("*.job"))) == 3
        (resumed / "finish").touch()
        grade_queue.drain(resumed)
    assert len(judge.calls) == 3
    assert len(judge_loads) == (0 if hosted else 1)
    from secpo.crsecpo.sweep_storage import archive_journals
    from secpo.crsecpo.evaluation import read_evaluation_results

    drive = tmp_path / "mirror" / output.name
    shutil.copytree(output, drive, ignore=shutil.ignore_patterns("*.crsecpo-versions", "*.exports.lock"))
    archive_journals(output, drive)
    index = json.loads((output / "checkpoint_plan.json").read_bytes())
    assert [entry["checkpoint"] for entry in index["checkpoints"]] == [
        "v0_17/checkpoints/sft/checkpoint-2", "v0_17/checkpoints/sft/checkpoint-4", "v0_17/checkpoints/sft",
    ]
    for entry in index["checkpoints"]:
        report = output / entry["report"]
        rows, _ = read_evaluation_results(report / "results.jsonl")
        assert len(rows) == 1 and rows[0]["answer"] and rows[0]["grade"]
        assert read_evaluation_results(drive / entry["report"] / "results.jsonl")[0] == rows
        assert list(report.glob("generation_*.gz")) and not list(report.glob("generation_*.jsonl"))
    reports = output / "eval" / "v0_17" / "sft"
    for step in ("validation/step-000002", "validation/step-000004", "final/validation/step-000004"):
        metrics = json.loads((reports / step / "metrics.json").read_bytes())
        assert metrics["total"]["requests"] == 1
    replay.evaluate_seed(tmp_path, seed, validation_path, output, queue=tmp_path / "unused")
    assert len(loaded) == len(policy.calls) == len(judge.calls) == 3
    replay.evaluate_seed(tmp_path, seed, validation_path, output, queue=tmp_path / "unused", final_only=True)
    final_plan = json.loads((output / "final_checkpoint_plan.json").read_bytes())
    assert json.loads((output / "v2_controls_final_checkpoint_plan.json").read_bytes()) == previous_plan
    assert final_plan["checkpoints"] == index["checkpoints"][-1:]
    assert json.loads((output / "checkpoint_plan.json").read_bytes()) == index
    assert len(loaded) == len(policy.calls) == len(judge.calls) == 3
    progress = (tmp_path / "progress.log").read_text()
    assert "using saved checkpoint grades" in progress
    assert "museum" not in progress.casefold()


def test_training_logs_validation_loss_without_generating_answers(tmp_path, monkeypatch):
    pytest.importorskip("torch")
    from secpo.crsecpo import validation

    config = SimpleNamespace(output_dir=tmp_path, validation_judge_steps=8, validation_judge_config={})
    recorder = validation.ProgressRecorder(config, [object()])
    state = SimpleNamespace(global_step=8, max_steps=28)
    monkeypatch.setenv("CRSECPO_DEFER_VALIDATION", "1")
    monkeypatch.setattr(validation, "ValidationPolicy",
                        lambda *a, **k: pytest.fail("training triggered validation generation"))
    recorder.on_log(None, state, None, logs={"eval_loss": 0.5823})
    recorder.on_evaluate(None, state, None)
    assert json.loads((tmp_path / "losses/optimizer_steps/step-000008.json").read_bytes()) == {
        "step": 8, "eval_loss": 0.5823,
    }
    assert not (tmp_path / "validation").exists()


@pytest.mark.parametrize("distinct", [False, True])
def test_final_only_skips_incomplete_earlier_checkpoint_and_preserves_final_identity(tmp_path, distinct):
    earlier, terminal = _saved_arm(tmp_path, distinct=distinct)
    at_final_step = [(4, terminal), (4, tmp_path)] if distinct else [(4, terminal)]
    assert replay.checkpoints_for_arm(tmp_path) == [(2, earlier), *at_final_step]
    (earlier / "optimizer.pt").unlink()
    assert replay.checkpoints_for_arm(tmp_path, final_step_only=True) == at_final_step
    with pytest.raises(ValueError, match=r"checkpoint-2.*optimizer.pt"):
        replay.checkpoints_for_arm(tmp_path)


def test_final_only_validates_terminal_weights_and_step_without_resume_files(tmp_path):
    _, terminal = _saved_arm(tmp_path, distinct=False)
    for name in ("optimizer.pt", "scheduler.pt", "rng_state.pth"):
        (terminal / name).unlink()
    assert replay.checkpoints_for_arm(tmp_path, final_step_only=True) == [(4, terminal)]
    with pytest.raises(ValueError, match=r"checkpoint-4.*optimizer.pt"):
        replay.checkpoints_for_arm(tmp_path)

    state_path = terminal / "trainer_state.json"
    state = json.loads(state_path.read_bytes())
    state_path.write_text(json.dumps({**state, "global_step": 3}))
    with pytest.raises(ValueError, match="checkpoint-4"):
        replay.checkpoints_for_arm(tmp_path, final_step_only=True)

    state_path.write_text(json.dumps(state))
    (terminal / "adapter_model.safetensors").write_bytes(b"incomplete")
    with pytest.raises(ValueError, match="incomplete safetensors adapter"):
        replay.checkpoints_for_arm(tmp_path, final_step_only=True)
