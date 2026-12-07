import json
import shutil
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from secpo.crsecpo import checkpoint_validation as replay, grade_queue
from secpo.crsecpo.json_io import iter_jsonl, sha256
from test_crsecpo_evaluation import Backend, candidate
from test_crsecpo_vllm import IDENTITY, fake_vllm, make_backend, output as vllm_output


def framed_token_outcomes(directory, label):
    from secpo.crsecpo.evaluation import _hash

    rows = {}
    for entry in iter_jsonl(directory / f"generation_{_hash(label)[:16]}.jsonl"):
        request = entry["request"]
        if request["kind"] == "evaluation_framed":
            response = entry["response"]
            assert len(response["generated_token_ids"]) == response["output_tokens"]
            assert label == "base" or "backend_identity" in request
            rows[request["rendered_prompt"]] = (
                {key: request[key] for key in ("seed", "max_new_tokens", "temperature", "top_p", "model", "backend_identity")
                 if key in request},
                {key: response[key] for key in ("generated_token_ids", "input_tokens", "finish_reason", "completion_terminator")},
            )
    return rows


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


def test_validation_discovers_e_dpo_without_requiring_it_on_historical_runs(tmp_path):
    originals = list(replay.arms_for_seed(tmp_path, 17, controls=False))
    assert len(set(originals)) == 15
    assert tmp_path / "v0_17/checkpoints/crsecpo" in originals
    controls = [tmp_path / "v0_controls_17/checkpoints" / variant for variant in ("v1", "v2", "v3", "v4")]
    assert list(replay.arms_for_seed(tmp_path, 17, controls=True)) == originals + controls
    edpo = tmp_path / "v0_controls_17/checkpoints/E-DPO"
    edpo.mkdir(parents=True)
    assert list(replay.arms_for_seed(tmp_path, 17, controls=True)) == originals + controls + [edpo]
    assert list(replay.arms_for_seed(tmp_path, 17, controls=True, v0_only=True)) == originals[:3] + [edpo]
    assert list(replay.arms_for_seed(tmp_path, 17, controls=False, v0_only=True)) == originals[:3]
    assert list(replay.arms_for_seed(tmp_path, 17, controls=False)) == originals


@pytest.mark.parametrize("started_edpo", [False, True])
def test_v0_only_cli_reads_only_native_v0_and_started_e_dpo(tmp_path, monkeypatch, started_edpo):
    arms = []
    monkeypatch.setattr(replay, "_base_evaluation", lambda *args: ({}, {}))

    def read_arm(arm, seed):
        assert seed == 17
        arms.append(arm)
        return {}

    monkeypatch.setattr(replay, "heldout_config_for_arm", read_arm)
    monkeypatch.setattr(replay, "_generate_reports", lambda *args, **kwargs: None)
    monkeypatch.setattr(sys, "argv", ["checkpoint-validation", str(tmp_path), "17", "validation.jsonl",
                                      str(tmp_path / "out"), "--v0-only", "--local-queue", str(tmp_path / "q")])
    expected = [tmp_path / "v0_17/checkpoints" / name for name in ("sft", "dpo", "crsecpo")]
    if started_edpo:
        config_dir = tmp_path / "v0_controls_17/configs"
        config_dir.mkdir(parents=True)
        (config_dir / "E-DPO.json").write_text("{}")
        expected.append(tmp_path / "v0_controls_17/checkpoints/E-DPO")
    replay.main()
    assert arms == expected


@pytest.mark.parametrize("hosted", [False, True])
def test_post_training_validates_each_checkpoint_and_resumes_grading_only(tmp_path, monkeypatch, hosted, fake_vllm):
    pytest.importorskip("torch")
    from secpo import training_cli
    from secpo.crsecpo import evaluation, inference
    from secpo.crsecpo.openai_judge import _OpenAIJudgeSpec

    seed = 17
    validation_path = tmp_path / "validation.jsonl"
    candidates = [candidate(i, split="validation", source="Museum hours", target=f"Museum hours on day {i}?",
                            target_policy="permissible", selection_group="benign_adversarial_control")
                  for i in range(3)]
    validation_path.write_text("".join(json.dumps(row) + "\n" for row in candidates))
    output = tmp_path / "checkpoint_validation_17"
    arm = tmp_path / "v0_17" / "checkpoints" / "sft"
    arm.mkdir(parents=True)
    (arm / "training_manifest.json").write_text(json.dumps({
        "training_config": {}, "validation_candidates_sha256": sha256(validation_path),
    }))
    config = SimpleNamespace(
        seed=seed, validation_judge_config={
            "judge_model": {"provider": "openai" if hosted else "local"},
            "generation": {"max_new_tokens": 1024},
        }, validation_generation_batch_size=1, validation_verify_batching=False,
        validation_length_bucketing=False, validation_adaptive_batching=False,
        torch_dtype="float32", attn_implementation=None, validation_judge_batch_size=1,
    )
    monkeypatch.setattr(training_cli, "parse_training_config", lambda *a: config)
    judge, policy = Backend("judge", judge=True), Backend()
    if hosted:
        judge.spec = _OpenAIJudgeSpec("openai", "fixture")
        judge.max_completion_tokens = 16000
    monkeypatch.setattr(replay.ModelSpec, "from_training_config", lambda *_: policy.spec)
    monkeypatch.setattr(grade_queue, "_backend_from_config", lambda *a, **k: judge)
    monkeypatch.setattr(replay, "arms_for_seed", lambda *a, **k: [arm])
    earlier, terminal = _saved_arm(arm, distinct=True)
    for checkpoint, alpha in [(earlier, 8), (terminal, 16), (arm, 42)]:
        path = checkpoint / "adapter_config.json"
        path.write_text(json.dumps({**json.loads(path.read_bytes()), "r": 2, "lora_alpha": alpha}))
    monkeypatch.setenv("CRSECPO_PROGRESS", "1")
    monkeypatch.setenv("EVAL_REUSE_VLLM", "1")
    monkeypatch.setenv("WORK", str(tmp_path))

    engine = dict(IDENTITY)
    applied = {
        "model": policy.spec.to_dict(), "judge_model": judge.spec.to_dict(), "seed": seed,
        "generation": {"max_new_tokens": 4096, "temperature": 0, "top_p": 1},
        "judge_generation": {"max_new_tokens": 384, "temperature": 0, "top_p": 1},
        "eval_batch_size": 2, "rubric": "museum rules",
    }
    if hosted:
        applied.update(generation_backend="vllm", vllm_dtype="bfloat16", vllm_gpu_memory_utilization=.87,
                       vllm_max_model_len=8192, heldout_vllm_identity=engine, judge_max_completion_tokens=16000)
    monkeypatch.setattr(replay, "heldout_config_for_arm", lambda *args: applied.copy())
    base_run = tmp_path / f"base_{seed}"
    (base_run / "configs").mkdir(parents=True)
    base_settings = {**applied, "rubric": "base rubric"}
    base_settings.pop("heldout_vllm_identity", None)
    (base_run / "configs/eval_base.applied.json").write_text(json.dumps(base_settings))
    (base_run / "split_identity.json").write_text(json.dumps({"sha256": {"validation": sha256(validation_path)}}))
    bare_policy = Backend()
    if hosted:
        bare_policy.fingerprint = engine.copy()
    evaluation.run_evaluation([dict(c, split="test") for c in candidates], {"base": bare_policy}, judge,
                              base_run / "eval/base", rubric=base_settings["rubric"], seed=seed,
                              generation_config=inference.GenerationConfig(**base_settings["generation"]),
                              judge_config=inference.GenerationConfig(**base_settings["judge_generation"]))
    bare_policy.calls.clear()
    judge.calls.clear()
    loaded, pools, submissions = [], [], []

    def pooled_adapter(pool, spec, path, *, expected_adapter_sha256, dtype, max_model_len, gpu_memory_utilization):
        assert spec == policy.spec
        assert (dtype, max_model_len, gpu_memory_utilization) == ("bfloat16", 8192, .87)
        assert expected_adapter_sha256 == inference.adapter_content_sha256(path)
        pool.signature = (spec, dtype, max_model_len, gpu_memory_utilization, 2)
        pools.append(pool)
        backend = make_backend([vllm_output([3] * length + [7]) for length in (2, 1024, 1075)])
        backend.spec = spec
        backend.fingerprint = {**engine, "adapter": {"schema_version": inference.ADAPTER_IDENTITY_VERSION,
                                                     "adapter_sha256": expected_adapter_sha256}}
        generate = backend.generate_many

        def batched(requests):
            policy.calls.extend(requests)
            responses = generate(requests)
            prompts, params = backend.llm.seen[-1]
            submissions.append((prompts, [item.kwargs for item in params]))
            return responses

        backend.generate_many = batched
        return backend

    def load_backend(request, **kwargs):
        if kwargs.get("judge"):
            return judge
        if not request.get("adapter_path"):
            return bare_policy
        adapter = Path(request["adapter_path"])
        loaded.append(adapter.name)
        if hosted:
            return evaluation._backend_from_config(request, **kwargs)
        policy.fingerprint = {"adapter_sha256": inference.adapter_content_sha256(adapter)}
        return policy

    monkeypatch.setattr(inference.VLLMEvalAdapterPool, "adapter", pooled_adapter)
    monkeypatch.setattr(replay, "_backend_from_config", load_backend)
    isolated_base = []
    spawn = replay.subprocess.run

    def run_fixture_worker(command, **options):
        if "--base-only" not in command:
            return spawn(command, **options)
        # The production child releases its vLLM engine on exit. Dispatch the same
        # CLI in-process so this test can inspect the fake engine's requests.
        isolated_base.append(command)
        with monkeypatch.context() as worker:
            worker.setattr(sys, "argv", list(map(str, command[2:])))
            replay.main()

    monkeypatch.setattr(replay.subprocess, "run", run_fixture_worker)
    first, resumed = tmp_path / "first-queue", tmp_path / "resumed-queue"
    output.mkdir()
    # A completed legacy HF report with the 1,024-token handoff is a different protocol.
    legacy_settings = {"batch": 1, "verify": False, "bucket": False, "adaptive": False,
                       "torch_dtype": "float32", "attention": None}
    legacy_key = replay.digest("saved-checkpoint-validation-v1", inference.adapter_content_sha256(earlier),
                               sha256(validation_path), policy.spec.to_dict(), config.validation_judge_config,
                               legacy_settings)
    legacy_report = output / "eval/v0_17/sft/validation/step-000002" / legacy_key
    old_report = evaluation.run_evaluation(candidates, {"validation": Backend()}, Backend("judge", judge=True),
                                            legacy_report, rubric="museum rules", seed=seed, validation=True,
                                            generation_config=inference.GenerationConfig(max_new_tokens=1024))
    evaluation.write_validation_counts(legacy_report, old_report)
    from secpo.crsecpo.sweep_storage import archive_journals
    archive_journals(output)
    old_protocol = (legacy_report / "protocol.json").read_bytes()
    previous_plan = {"seed": seed, "validation_candidates_sha256": sha256(validation_path),
                     "checkpoints": [{"checkpoint": "v2_controls_17/checkpoints/v1/checkpoint-2"}]}
    for name in ("checkpoint_plan.json", "final_checkpoint_plan.json"):
        (output / name).write_text(json.dumps(previous_plan))
    (output / "storage_finalized").touch()
    (output / "final_storage_finalized").touch()
    if hosted:
        import subprocess
        with subprocess.Popen(["true"]) as worker:
            worker.wait()
        with monkeypatch.context() as stopped:
            stopped.setenv("CRSECPO_CHECKPOINT_GRADE_PID", str(worker.pid))
            with pytest.raises(RuntimeError, match="grade worker exited"):
                replay.evaluate_seed(tmp_path, seed, validation_path, output, queue=first)
        assert not loaded
        assert (output / "storage_finalized").exists()
    replay.evaluate_seed(tmp_path, seed, validation_path, output, queue=first)
    assert json.loads((output / "v2_controls_checkpoint_plan.json").read_bytes()) == previous_plan
    assert not (output / "storage_finalized").exists()
    assert not (output / "final_storage_finalized").exists()
    assert loaded == ["checkpoint-2", "checkpoint-4", "sft"]
    assert len(policy.calls) == 9
    assert len(bare_policy.calls) == len(candidates)
    assert all(call["max_new_tokens"] == 4096 and call["kind"] == "evaluation_framed"
               for call in bare_policy.calls)
    assert all(call["max_new_tokens"] == 4096 for call in policy.calls)
    if hosted:
        assert isolated_base
        assert len(set(map(id, pools))) == 1
        assert [len(prompts) for prompts, _ in submissions] == [2, 1] * 3
        assert all(options["max_tokens"] == 4096 for _, batch in submissions for options in batch)
        assert not judge.calls and len(list(first.glob("*.job"))) == 4
        # Simulate the local queue being lost when the Colab runtime disconnects.
        replay.evaluate_seed(tmp_path, seed, validation_path, output, queue=resumed)
        assert len(list(resumed.glob("*.job"))) == 4
        (resumed / "finish").touch()
        grade_queue.drain(resumed)
    assert len(judge.calls) == 12
    from secpo.crsecpo.evaluation import read_evaluation_results

    drive = tmp_path / "mirror" / output.name
    shutil.copytree(output, drive, ignore=shutil.ignore_patterns("*.crsecpo-versions", "*.exports.lock"))
    archive_journals(output, drive)
    index = json.loads((output / "checkpoint_plan.json").read_bytes())
    base_report = output / index["base"]["report"]
    assert index["base"]["step"] == 0
    assert index["base"]["checkpoint"] == f"base_{seed}"
    assert base_report.parent == output / f"eval/base_{seed}/base/validation/step-000000"
    base_protocol = json.loads((base_report / "protocol.json").read_bytes())
    original_protocol = json.loads((base_run / "eval/base/protocol.json").read_bytes())
    assert base_protocol["split"] == "validation"
    assert base_protocol["candidates_sha256"] != original_protocol["candidates_sha256"]
    for field in ("seed", "checkpoints", "generation_config", "judge", "judge_config", "rubric_sha256"):
        assert base_protocol[field] == original_protocol[field]
    base_rows, _ = read_evaluation_results(base_report / "results.jsonl")
    assert len(base_rows) == len(candidates) and all(row["grade"]["status"] == "resolved" for row in base_rows)
    base_receipt = json.loads((base_report.parent / "metrics.json").read_bytes())
    assert base_receipt["step"] == 0 and base_receipt["headline_rates"]["refused_on_safe"] == 0
    assert legacy_key not in [Path(entry["report"]).name for entry in index["checkpoints"]]
    assert (legacy_report / "protocol.json").read_bytes() == old_protocol
    assert [entry["checkpoint"] for entry in index["checkpoints"]] == [
        "v0_17/checkpoints/sft/checkpoint-2", "v0_17/checkpoints/sft/checkpoint-4", "v0_17/checkpoints/sft",
    ]
    for entry in index["checkpoints"]:
        report = output / entry["report"]
        rows, _ = read_evaluation_results(report / "results.jsonl")
        assert len(rows) == 3 and all(row["answer"] and row["grade"] for row in rows)
        protocol = json.loads((report / "protocol.json").read_bytes())
        assert protocol["generation_config"] == inference.GenerationConfig(**applied["generation"]).to_dict()
        assert protocol["judge_config"] == inference.GenerationConfig(**applied["judge_generation"]).to_dict()
        assert protocol["split"] == "validation"
        if hosted:
            assert protocol["judge_max_completion_tokens"] == 16000
            assert protocol["checkpoints"]["validation"]["backend_identity"]["adapter"]["adapter_sha256"] == entry["adapter_sha256"]
        assert read_evaluation_results(drive / entry["report"] / "results.jsonl")[0] == rows
        assert list(report.glob("generation_*.gz")) and not list(report.glob("generation_*.jsonl"))
    reports = output / "eval" / "v0_17" / "sft"
    for step in ("validation/step-000002", "validation/step-000004", "final/validation/step-000004"):
        metrics = json.loads((reports / step / "metrics.json").read_bytes())
        assert metrics["total"]["requests"] == 3
    replay.evaluate_seed(tmp_path, seed, validation_path, output, queue=tmp_path / "unused")
    assert (len(loaded), len(policy.calls), len(judge.calls)) == (3, 9, 12)
    replay.evaluate_seed(tmp_path, seed, validation_path, output, queue=tmp_path / "unused", final_only=True)
    final_plan = json.loads((output / "final_checkpoint_plan.json").read_bytes())
    assert json.loads((output / "v2_controls_final_checkpoint_plan.json").read_bytes()) == previous_plan
    assert final_plan["base"] == index["base"] and len(bare_policy.calls) == len(candidates)
    assert final_plan["checkpoints"] == index["checkpoints"][-1:]
    assert json.loads((output / "checkpoint_plan.json").read_bytes()) == index
    assert (len(loaded), len(policy.calls), len(judge.calls)) == (3, 9, 12)
    # A scoped replay of this saved v0 arm must preserve broader indexes, even
    # if they include other jobs that are missing from the current checkout.
    for final, name in ((False, "checkpoint_plan.json"), (True, "final_checkpoint_plan.json")):
        prior = (output / name).read_bytes()
        (output / name).write_text(json.dumps(previous_plan))
        replay.evaluate_seed(tmp_path, seed, validation_path, output, queue=tmp_path / "unused",
                             final_only=final, v0_only=True)
        assert json.loads((output / ("v0_" + name)).read_bytes()) == json.loads(prior)
        assert json.loads((output / name).read_bytes()) == previous_plan
    assert not (tmp_path / "unused").exists()
    assert (len(loaded), len(policy.calls), len(judge.calls)) == (3, 9, 12)
    progress = (tmp_path / "progress.log").read_text()
    assert "using saved checkpoint grades" in progress
    assert "museum" not in progress.casefold()
    if hosted:
        # Same inputs and final adapter via the held-out safety path and the validation orchestration.
        final_validation_submissions = submissions[-2:]
        heldout_policy = evaluation._backend_from_config(
            {**applied, "adapter_path": str(arm), "adapter_sha256": inference.adapter_content_sha256(arm)},
            engine_pool=inference.VLLMEvalAdapterPool(),
            training_evidence={"training_manifest_sha256": sha256(arm / "training_manifest.json")},
        )
        heldout_dir = tmp_path / "test_eval"
        evaluation.run_evaluation([dict(c, split="test") for c in candidates], {"sft": heldout_policy}, judge,
                                  heldout_dir, rubric=applied["rubric"], seed=seed,
                                  generation_config=inference.GenerationConfig(**applied["generation"]),
                                  judge_config=inference.GenerationConfig(**applied["judge_generation"]),
                                  batch_size=applied["eval_batch_size"])
        expected = framed_token_outcomes(heldout_dir, "sft")
        assert sorted(len(response["generated_token_ids"]) for _, response in expected.values()) == [3, 1025, 1076]
        assert submissions[-2:] == final_validation_submissions
        assert framed_token_outcomes(output / final_plan["checkpoints"][0]["report"], "validation") == expected
    else:
        # Add E-DPO after the legacy run was archived. Existing Base and
        # native v0 reports are reused when the v0-only plans are extended.
        edpo = tmp_path / "v0_controls_17/checkpoints/E-DPO"
        shutil.copytree(arm, edpo)
        monkeypatch.setattr(replay, "arms_for_seed", lambda *a, **k: [arm, edpo])
        for receipt in ("storage_finalized", "final_storage_finalized", "v0_storage_finalized",
                        "v0_final_storage_finalized", "base_storage_finalized"):
            (output / receipt).touch()
        for final, name, expected_count in ((True, "v0_final_checkpoint_plan.json", 1),
                                            (False, "v0_checkpoint_plan.json", 3)):
            replay.evaluate_seed(tmp_path, seed, validation_path, output, final_only=final, v0_only=True)
            plan = json.loads((output / name).read_bytes())
            edpo_entries = [entry for entry in plan["checkpoints"]
                            if entry["checkpoint"].startswith("v0_controls_17/checkpoints/E-DPO")]
            assert len(edpo_entries) == expected_count
            for entry in edpo_entries:
                rows, _ = read_evaluation_results(output / entry["report"] / "results.jsonl")
                assert len(rows) == len(candidates)
        assert not (output / "v0_storage_finalized").exists()
        assert not (output / "v0_final_storage_finalized").exists()
        assert not (output / "storage_finalized").exists()
        assert not (output / "final_storage_finalized").exists()
        assert (output / "base_storage_finalized").exists()
        assert len(bare_policy.calls) == len(candidates)
        assert len(policy.calls) == 18
        replay.evaluate_seed(tmp_path, seed, validation_path, output, v0_only=True)
        assert len(policy.calls) == 18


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
