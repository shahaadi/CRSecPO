import json
import shutil
from contextlib import contextmanager
from types import SimpleNamespace

import pytest

from secpo.crsecpo import checkpoint_validation as replay, grade_queue
from secpo.crsecpo.json_io import sha256
from test_crsecpo_evaluation import Backend, candidate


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
    monkeypatch.setattr(replay, "checkpoints_for_arm", lambda _: [
        (2, arm / "checkpoint-2"), (4, arm / "checkpoint-4"), (4, arm),
    ])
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
    replay.evaluate_seed(tmp_path, seed, validation_path, output, queue=first)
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


def test_post_training_surfaces_an_incomplete_saved_checkpoint(tmp_path):
    from test_crsecpo_training import resume_checkpoint

    saved = resume_checkpoint(tmp_path / "checkpoint-8")
    (saved / "optimizer.pt").unlink()
    with pytest.raises(ValueError, match=r"checkpoint-8.*optimizer.pt"):
        replay.checkpoints_for_arm(tmp_path)
