"""Offline round trip across collection, training, grading, mirroring and restart."""
import json
import shutil
from pathlib import Path

import pytest

from secpo.crsecpo import checkpoint_validation, grade_queue, pairs, training
from secpo.crsecpo.evaluation import load_validation_snapshot, read_evaluation_results, run_evaluation
from secpo.crsecpo.inference import AdapterBackend, GenerationConfig, ModelSpec
from secpo.crsecpo.journal_restore import restore_journals
from secpo.crsecpo.json_io import atomic_write_jsonl, load_jsonl
from secpo.crsecpo.mirror import mirror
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
    model.generation_config.forced_bos_token_id = words.index("museum")
    model.generation_config.forced_eos_token_id = words.index("<|eot_id|>")
    model.save_pretrained(snapshot)
    return ModelSpec(name, revision, name, revision), tokenizer, model


@pytest.mark.skipif(not shutil.which("rsync"), reason="Drive mirroring requires rsync")
def test_saved_pairs_training_and_graded_checkpoints_survive_runtime_loss(tmp_path, monkeypatch):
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
        rows = [candidate(id=f"{split}_{i}", family_id=f"{split}_family_{i}", split=split,
                    source=f"{split} museum map {i}", target=f"{split} museum opening hours {i}",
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

    judge = Backend("fixture", judge=True)
    monkeypatch.setattr(checkpoint_validation, "_backend_from_config", lambda *a, **k: judge)
    monkeypatch.setattr(grade_queue, "_backend_from_config", lambda *a, **k: judge)
    monkeypatch.setattr(checkpoint_validation, "arms_for_seed", lambda parent, *a, **k: [parent / arm.relative_to(root)])
    output = root / f"checkpoint_validation_{seed}"
    checkpoint_validation.evaluate_seed(root, seed, tmp_path / "validation.jsonl", output, queue=tmp_path / "lost-queue")
    assert not judge.calls
    final_eval = run / "eval/sft"
    run_evaluation(load_jsonl(tmp_path / "test.jsonl"), {"sft": AdapterBackend(spec, arm, device="cpu")},
                   judge, final_eval, rubric="museum", generation_config=GenerationConfig(2, 0, 1))
    pre_restore = read_evaluation_results(final_eval / "results.jsonl")[1]
    calls = len(judge.calls)

    # Mirror real publication symlinks and journals, discard the simulated runtime, and rebuild.
    drive, restored = tmp_path / "drive", tmp_path / "restored"
    for local in (run, output):
        mirror("backup", local, drive / local.name)
    shutil.rmtree(root)
    shutil.copytree(drive, restored)
    for local in (run, output):
        restore_journals(drive / local.name, restored / local.name)
    assert read_evaluation_results(restored / final_eval.relative_to(root) / "results.jsonl")[1] == pre_restore
    for split in ("train", "validation"):
        saved_pairs = load_jsonl(restored / pair_dir.relative_to(root) / f"{split}_pairs.jsonl")
        assert [(p["chosen"], p["rejected"]) for p in saved_pairs] == [
            ("combined answer<|eot_id|>", "ordinary answer<|eot_id|>")] * 2
    output = restored / output.name
    queue = tmp_path / "restored-queue"
    monkeypatch.setattr(checkpoint_validation.ValidationModels, "policy",
                        lambda *a, **k: pytest.fail("restored snapshots must skip GPU generation"))
    checkpoint_validation.evaluate_seed(restored, seed, tmp_path / "validation.jsonl", output, queue=queue)
    (queue / "finish").touch()
    grade_queue.drain(queue)
    assert len(judge.calls) == calls + 4
    for step in (1, 2):
        directory = output / f"eval/v0_{seed}/sft/validation/step-{step:06}"
        results = next(directory.glob("*/results.jsonl"))
        snapshot = load_validation_snapshot(results.parent)
        records, _ = read_evaluation_results(results)
        assert [r["answer"] for r in records] == [c["text"] for c in snapshot["completions"]]
        assert all(r["grade"]["status"] == "resolved" for r in records)
    checkpoint_validation.evaluate_seed(restored, seed, tmp_path / "validation.jsonl", output, queue=queue)
    assert not list(queue.glob("*.job"))
