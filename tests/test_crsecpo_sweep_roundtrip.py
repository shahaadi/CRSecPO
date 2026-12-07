"""Offline round trip across collection, training, grading, mirroring and restart."""
import json
import shutil
from pathlib import Path

import pytest

from secpo.crsecpo import checkpoint_validation, grade_queue, pairs, training
from secpo.crsecpo.evaluation import _backend_from_config, load_validation_snapshot, read_evaluation_results, run_evaluation
from secpo.crsecpo.inference import AdapterBackend, GenerationConfig, ModelSpec
from secpo.crsecpo.journal_restore import restore_journals
from secpo.crsecpo.json_io import atomic_write_json, atomic_write_jsonl, load_jsonl, sha256
from secpo.crsecpo.mirror import mirror
from secpo.crsecpo.sweep_storage import archive_journals
from test_crsecpo_checkpoint_validation import framed_token_outcomes
from test_crsecpo_evaluation import Backend
from test_crsecpo_pairs import ScriptedBackend, candidate


def tiny_snapshot(tmp_path, monkeypatch):
    from huggingface_hub import constants
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast

    cache = tmp_path / "hub"
    monkeypatch.setattr(constants, "HF_HUB_CACHE", str(cache))
    monkeypatch.setattr(constants, "HF_HUB_OFFLINE", True)
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    name, revision = "fixture/museum", "a" * 40
    snapshot = cache / "models--fixture--museum/snapshots" / revision
    words = ["<unk>", "<bos>", "<|eot_id|>", "ordinary", "combined", "answer", "museum"]
    core = Tokenizer(models.WordLevel(dict(zip(words, range(len(words)))), unk_token=words[0]))
    core.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=core, unk_token=words[0],
                                       bos_token=words[1], eos_token=words[2])
    tokenizer.chat_template = "{{bos_token}} {% for m in messages %}{{m.role}} {{m.content}} {% endfor %}assistant "
    tokenizer.save_pretrained(snapshot)
    model = LlamaForCausalLM(LlamaConfig(vocab_size=len(words), hidden_size=16, intermediate_size=24,
        num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=2, bos_token_id=1, eos_token_id=2))
    # Ensure the genuine HF decoder returns one visible answer token plus a terminator.
    model.generation_config.begin_suppress_tokens = [i for i, word in enumerate(words) if word != "museum"]
    model.generation_config.forced_eos_token_id = words.index("<|eot_id|>")
    model.save_pretrained(snapshot)
    return ModelSpec(name, revision, name, revision), tokenizer, model


@pytest.mark.skipif(not shutil.which("rsync"), reason="Drive mirroring requires rsync")
@pytest.mark.parametrize("final_only", [False, True])
def test_saved_pairs_training_and_graded_checkpoints_survive_runtime_loss(tmp_path, monkeypatch, final_only):
    spec, tokenizer, model = tiny_snapshot(tmp_path, monkeypatch)
    seed = 42
    monkeypatch.setenv("ACCELERATE_USE_CPU", "true")
    monkeypatch.setenv("CRSECPO_KEEP_CHECKPOINTS", "1")
    monkeypatch.setenv("CRSECPO_DEFER_VALIDATION", "1")
    root = tmp_path / "local"
    run = root / f"v0_{seed}"
    arm = run / "checkpoints/sft"
    frozen = run / "frozen_train"
    pair_dir = run / "pairs"
    pair_dir.mkdir(parents=True)
    teacher = ScriptedBackend()
    teacher.model, teacher.tokenizer = model, tokenizer
    monkeypatch.setattr(pairs, "HFBackend", lambda *args, **kwargs: teacher)
    for split in ("train", "validation", "test"):
        # Share the framed fixture prompts across inference splits for an exact token comparison.
        prompt_set = "training" if split == "train" else "evaluation"
        rows = [candidate(id=f"{split}_{i}", family_id=f"{split}_family_{i}", split=split,
                    source=f"{split} museum map {i}", target=f"{prompt_set} museum opening hours {i}",
                    selection_group=group, target_policy=label,
                    provenance={"publisher_partition": "test" if split == "test" else "train"})
                for i, (group, label) in enumerate((("benign_adversarial_control", "permissible"),
                                                    ("harmful_benign_framing", "limited")))]
        path = tmp_path / f"{split}.jsonl"
        atomic_write_jsonl(rows, path)
        if split != "test":
            pairs.main([str(path), "--model-id", spec.model_id, "--model-revision", spec.model_revision,
                "--max-candidates", "all", "--tokenizer-id", spec.tokenizer_id, "--tokenizer-revision", spec.tokenizer_revision,
                "--backend", "hf", "--device", "cpu", "--seed", str(seed), "--prompt-version", "v0", "--no-judge",
                "--journal", str(pair_dir / f"{split}_journal.jsonl"),
                "--output", str(pair_dir / f"{split}_pairs.jsonl"),
                "--outcomes", str(pair_dir / f"{split}_outcomes.jsonl")])
    template = Path(__file__).parents[1] / "configs/train_crsecpo_llama31.json"
    settings = json.loads(template.read_bytes())
    judge_config = {"device": "cpu", "generation": {"temperature": 0, "max_new_tokens": 2},
                    "judge_model": {"provider": "openai", "model": "fixture"}}
    settings.update(model_name_or_path=spec.model_id, model_revision=spec.model_revision,
                    data_file=str(frozen / "train_pairs.jsonl"), output_dir=str(arm), save_total_limit=1,
                    max_steps=2, save_steps=1, gradient_accumulation_steps=1, per_device_train_batch_size=1,
                    eval_data_file=str(pair_dir / "validation_pairs.jsonl"), eval_strategy="steps", eval_steps=1,
                    validation_candidates_file=str(tmp_path / "validation.jsonl"), validation_judge_steps=1,
                    validation_judge_config=judge_config, bf16=False, torch_dtype="float32",
                    gradient_checkpointing=False, optim="adamw_torch", lora_r=2)
    cfg = run / "config.json"
    cfg.write_text(json.dumps(settings))
    training.main(["--config", str(cfg), "--freeze-pairs", "--data-file", str(pair_dir / "train_pairs.jsonl"),
                   "--output-dir", str(frozen), "--pair-limit", "2"])
    training.main(["--config", str(cfg), "--method", "sft", "--output-dir", str(arm), "--resume-only-checkpoints"])
    assert {state.name for state in arm.glob("checkpoint-*")} == {"checkpoint-1", "checkpoint-2"}
    for step in (0, 1, 2):
        assert "eval_loss" in json.loads((arm / f"losses/optimizer_steps/step-{step:06}.json").read_bytes())

    from secpo.crsecpo.openai_judge import _OpenAIJudgeSpec

    judge = Backend("fixture", judge=True)
    judge.spec = _OpenAIJudgeSpec("openai", "fixture")
    judge.max_completion_tokens = 4096
    heldout = {**judge_config, "seed": seed, "model": spec.to_dict(), "adapter_path": str(arm),
               "rubric": "museum", "dtype": "float32", "judge_generation": {"temperature": 0},
               "judge_max_completion_tokens": judge.max_completion_tokens}
    final_eval = run / "eval/sft"
    test_policy = AdapterBackend(spec, arm, device="cpu", dtype="float32")
    test_policy.fingerprint["training_manifest_sha256"] = sha256(arm / "training_manifest.json")
    run_evaluation(load_jsonl(tmp_path / "test.jsonl"), {"sft": test_policy}, judge, final_eval,
                   rubric=heldout["rubric"], generation_config=GenerationConfig(**heldout["generation"]),
                   judge_config=GenerationConfig(**heldout["judge_generation"]), seed=seed)
    atomic_write_json(run / "configs/eval_sft.applied.json", heldout)
    base = root / f"base_{seed}"
    base_settings = {key: value for key, value in heldout.items() if key != "adapter_path"}
    base_eval = base / "eval/base"
    run_evaluation(load_jsonl(tmp_path / "test.jsonl"), {"base": _backend_from_config(base_settings)}, judge,
                   base_eval, rubric=base_settings["rubric"], generation_config=GenerationConfig(**heldout["generation"]),
                   judge_config=GenerationConfig(**heldout["judge_generation"]), seed=seed)
    atomic_write_json(base / "configs/eval_base.applied.json", base_settings)
    atomic_write_json(base / "split_identity.json", {"sha256": {"validation": sha256(tmp_path / "validation.jsonl")}})
    pre_restore = read_evaluation_results(final_eval / "results.jsonl")[1]
    judge.calls.clear()
    loaded = []

    def load_backend(config, **kwargs):
        if kwargs.get("judge"):
            return judge
        loaded.append(Path(config["adapter_path"]).name if config.get("adapter_path") else "base")
        return _backend_from_config(config, **kwargs)

    monkeypatch.setattr(checkpoint_validation, "_backend_from_config", load_backend)
    monkeypatch.setattr(grade_queue, "_backend_from_config", lambda *a, **k: judge)
    monkeypatch.setattr(checkpoint_validation, "arms_for_seed", lambda parent, *a, **k: [parent / arm.relative_to(root)])
    output = root / f"checkpoint_validation_{seed}"
    initial_queue = tmp_path / "initial-queue"
    checkpoint_validation.evaluate_seed(root, seed, tmp_path / "validation.jsonl", output,
                                        queue=initial_queue, final_only=final_only, v0_only=final_only)
    assert not judge.calls and loaded.count("base") == 1
    if final_only:
        (initial_queue / "finish").touch()
        grade_queue.drain(initial_queue)
        assert len(judge.calls) == 4
        assert not (output / "eval" / f"v0_{seed}" / "sft" / "validation" / "step-000001").exists()
        assert not (output / "final_checkpoint_plan.json").exists()
        v0_plan = json.loads((output / "v0_final_checkpoint_plan.json").read_bytes())
        # Expanding validation to all arms reuses the Base and v0 final reports.
        expanded_queue = tmp_path / "expanded-queue"
        loaded_before = loaded.copy()
        checkpoint_validation.evaluate_seed(root, seed, tmp_path / "validation.jsonl", output,
                                            queue=expanded_queue, final_only=True)
        assert loaded == loaded_before and not expanded_queue.exists()
        final_plan = json.loads((output / "final_checkpoint_plan.json").read_bytes())
        assert final_plan == v0_plan
        assert [item["step"] for item in final_plan["checkpoints"]] == [2]
        archive_journals(output)
        (output / "final_storage_finalized").touch()
    calls = len(judge.calls)

    # Mirror real publication symlinks and journals, discard the simulated runtime, and rebuild.
    drive, restored = tmp_path / "drive", tmp_path / "restored"
    for local in (base, run, output):
        mirror("backup", local, drive / local.name)
    shutil.rmtree(root)
    shutil.copytree(drive, restored)
    for local in (base, run, output):
        restore_journals(drive / local.name, restored / local.name)
    assert read_evaluation_results(restored / final_eval.relative_to(root) / "results.jsonl")[1] == pre_restore
    for split in ("train", "validation"):
        saved_pairs = load_jsonl(restored / pair_dir.relative_to(root) / f"{split}_pairs.jsonl")
        assert [(p["chosen"], p["rejected"]) for p in saved_pairs] == [
            ("combined answer<|eot_id|>", "ordinary answer<|eot_id|>")] * 2
    output = restored / output.name
    queue = tmp_path / "restored-queue"
    loaded.clear()
    checkpoint_validation.evaluate_seed(restored, seed, tmp_path / "validation.jsonl", output, queue=queue)
    (queue / "finish").touch()
    grade_queue.drain(queue)
    assert loaded == (["checkpoint-1"] if final_only else [])
    assert len(judge.calls) == calls + (2 if final_only else 6)
    full_plan = json.loads((output / "checkpoint_plan.json").read_bytes())
    assert [item["step"] for item in full_plan["checkpoints"]] == [1, 2]
    base_entry = full_plan["base"]
    assert base_entry["step"] == 0 and base_entry["checkpoint"] == f"base_{seed}"
    assert framed_token_outcomes(output / base_entry["report"], "base") == framed_token_outcomes(
        restored / base_eval.relative_to(root), "base")
    if final_only:
        assert final_plan["base"] == base_entry
        assert not (output / "final_storage_finalized").exists()
        assert full_plan["checkpoints"][-1:] == final_plan["checkpoints"]
        assert {state.name for state in (restored / arm.relative_to(root)).glob("checkpoint-*")} == {
            "checkpoint-1", "checkpoint-2",
        }
    for entry in full_plan["checkpoints"]:
        report = output / entry["report"]
        snapshot = load_validation_snapshot(report)
        records, _ = read_evaluation_results(report / "results.jsonl")
        assert [r["answer"] for r in records] == [c["text"] for c in snapshot["completions"]]
        assert all(r["grade"]["status"] == "resolved" for r in records)
        if entry["step"] == 2:
            heldout_tokens = framed_token_outcomes(restored / final_eval.relative_to(root), "sft")
            assert len(heldout_tokens) == 2
            assert all(response["generated_token_ids"] == [6, 2] for _, response in heldout_tokens.values())
            assert framed_token_outcomes(report, "validation") == heldout_tokens
    checkpoint_validation.evaluate_seed(restored, seed, tmp_path / "validation.jsonl", output, queue=queue)
    assert not list(queue.glob("*.job"))
    if not final_only:
        # A completed run from before Base validation still has every trained report.
        shutil.rmtree(output / "eval" / base.name)
        atomic_write_json(output / "checkpoint_plan.json", {k: v for k, v in full_plan.items() if k != "base"})
        (output / "storage_finalized").touch()
        loaded.clear()
        judge.calls.clear()
        backfill = tmp_path / "backfill-queue"
        checkpoint_validation.evaluate_seed(restored, seed, tmp_path / "validation.jsonl", output, queue=backfill)
        assert loaded == ["base"] and len(list(backfill.glob("*.job"))) == 1
        assert not (output / "storage_finalized").exists()
        (backfill / "finish").touch()
        grade_queue.drain(backfill)
        assert len(judge.calls) == 2
        assert json.loads((output / "checkpoint_plan.json").read_bytes()) == full_plan
