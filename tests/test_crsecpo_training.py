"""Offline comparison invariants; no hub calls or model downloads."""
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from secpo.constants import IGNORE_INDEX
from secpo.crsecpo.prompts import PROMPT_VERSION, answer_messages
from secpo.crsecpo.training import ComparisonCollator, METHODS, prepare
from secpo.data import PreferenceSchemaError, validate_preference_record
from secpo.loss import secpo_loss, sequence_logps


def test_training_config_loads_without_model_dependencies():
    import subprocess
    import sys

    root = Path(__file__).resolve().parents[1]
    script = """
import sys
sys.path.insert(0, sys.argv[1])
from secpo.training_cli import load_training_config
config = load_training_config(sys.argv[2])
assert config.model_name_or_path
assert not {"torch", "peft", "transformers"}.intersection(sys.modules)
"""
    subprocess.run([sys.executable, "-S", "-c", script,
                    str(root / "src"), str(root / "configs/train_crsecpo_llama31.json")], check=True)


@pytest.mark.parametrize("autocast", [False, True])
def test_reference_first_preserves_checkpointed_dropout_gradients_and_rng(tmp_path, autocast):
    from peft import LoraConfig, get_peft_model
    from transformers import LlamaConfig, LlamaForCausalLM, TrainingArguments
    from secpo.trainer import SecPOTrainer, _stateless_llama_reference

    torch.manual_seed(251)
    base = LlamaForCausalLM(LlamaConfig(vocab_size=67, hidden_size=16, num_hidden_layers=2,
                                       num_attention_heads=2, intermediate_size=32))
    model = get_peft_model(base, LoraConfig(task_type="CAUSAL_LM", r=4, lora_alpha=8,
                           lora_dropout=0.1, target_modules=["q_proj", "v_proj"]))
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            if "lora_B" in name:
                parameter.normal_(std=0.1)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": True})
    model.enable_input_require_grads()
    trainer = SecPOTrainer(model=model, reference_first=True, selective_logits=True,
                           args=TrainingArguments(output_dir=tmp_path, use_cpu=True, report_to="none"))
    assert trainer._reference_first
    inputs = {}
    for name, width in (("policy_chosen", 9), ("policy_rejected", 8),
                        ("reference_chosen", 21), ("reference_rejected", 20)):
        ids = torch.randint(0, 67, (2, width))
        labels = ids.clone()
        labels[:, :-4] = -100
        inputs.update({name + "_input_ids": ids, name + "_labels": labels,
                       name + "_attention_mask": torch.ones_like(ids)})

    calls = []
    def observe(_module, _args, kwargs):
        calls.append(kwargs["input_ids"].shape[1])
    handle = model.register_forward_pre_hook(observe, with_kwargs=True)
    outputs = []
    try:
        for first in (False, True):
            trainer._reference_first = first
            model.zero_grad(set_to_none=True)
            torch.manual_seed(73)
            calls.clear()
            with torch.autocast("cpu", dtype=torch.bfloat16, enabled=autocast):
                values = trainer.compute_secpo_output(model, inputs)
            values.losses.mean().backward()
            outputs.append([values.logits.detach(), values.losses.detach(), values.chosen_rewards,
                            values.rejected_rewards, torch.get_rng_state()] +
                           [p.grad.detach().clone() for p in model.parameters() if p.requires_grad])
            assert calls == ([21, 20, 9, 8] if first else [9, 8, 21, 20])
    finally:
        handle.remove()
    for expected, actual in zip(*outputs, strict=True):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    base.model.layers[0].self_attn.attention_dropout = 0.1
    assert not _stateless_llama_reference(model)
    base.model.layers[0].self_attn.attention_dropout = 0
    base.model.rotary_emb.rope_type = "dynamic"
    assert not _stateless_llama_reference(model)


def test_local_validation_judge_uses_pristine_base_settings_and_restores_policy(tmp_path, monkeypatch):
    from tokenizers import Tokenizer as NativeTokenizer, models, pre_tokenizers
    from transformers import AutoModelForCausalLM, LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast
    from secpo.crsecpo import validation
    from secpo.crsecpo.inference import GenerationConfig, HFBackend, ModelSpec, make_request
    from secpo.training_cli import _load_policy

    revision = "a" * 40
    path = tmp_path / revision
    vocab = {s: i for i, s in enumerate(("<unk>", "<bos>", "<eos>", "user", "hello", "assistant"))}
    native = NativeTokenizer(models.WordLevel(vocab, unk_token="<unk>"))
    native.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=native, bos_token="<bos>", eos_token="<eos>",
                                       unk_token="<unk>")
    tokenizer.chat_template = "{{bos_token}} {% for m in messages %}{{m.role}} {{m.content}} {% endfor %}assistant"
    tokenizer.save_pretrained(path)
    torch.manual_seed(14)
    base = LlamaForCausalLM(LlamaConfig(vocab_size=len(vocab), hidden_size=16, intermediate_size=32,
        num_hidden_layers=1, num_attention_heads=2, bos_token_id=1, eos_token_id=2))
    base.generation_config.forced_eos_token_id = 2
    base.save_pretrained(path)
    spec = ModelSpec(str(path), revision, str(path), revision)
    config = {"judge_model": spec.to_dict(), "judge_device": "cpu", "dtype": "float32"}
    args = SimpleNamespace(model_name_or_path=str(path), model_revision=revision, torch_dtype="float32",
        trust_remote_code=False, attn_implementation=None, lora_r=4, lora_alpha=8, lora_dropout=0.1,
        lora_target_modules=["q_proj", "v_proj"], gradient_checkpointing=False,
        validation_judge_config=config, validation_judge_steps=1)
    policy = _load_policy(args)
    pristine = HFBackend(spec, device="cpu", dtype="float32")
    request = make_request([{"role": "user", "content": "hello"}], tokenizer=pristine.tokenizer,
        model_spec=spec, config=GenerationConfig(5, 0, 1), seed=42, kind="grade")
    expected = pristine(request)
    ids = torch.tensor([[1, 3, 4]])
    policy.train()
    optimizer = torch.optim.SGD((p for p in policy.parameters() if p.requires_grad), lr=1.0)
    policy(input_ids=ids, labels=ids).loss.backward()
    optimizer.step()
    assert any(p.detach().abs().sum() > 0 for name, p in policy.named_parameters() if "lora_B" in name)
    policy.eval()
    raw = policy.get_base_model()
    current_generation = raw.generation_config
    raw.config.pad_token_id = 4
    current_generation.eos_token_id = 5
    current_generation.forced_eos_token_id = 5
    current_generation.use_cache = False
    def policy_tokens():
        return policy.generate(input_ids=ids, attention_mask=torch.ones_like(ids), do_sample=False,
                               max_new_tokens=3, pad_token_id=4)
    tokens_before = policy_tokens()
    with monkeypatch.context() as check:
        check.setattr(AutoModelForCausalLM, "from_pretrained", lambda *a, **kw: pytest.fail("loaded a second base"))
        judge = validation._validation_judge(config, policy, spec)
    assert isinstance(judge, validation.FrozenValidationJudge)
    assert judge.model is raw
    assert judge.tokenizer.pad_token_id is None
    assert judge(request) == expected
    assert raw.generation_config is current_generation and raw.config.pad_token_id == 4
    assert not raw.config.use_cache and not policy.training
    assert torch.equal(policy_tokens(), tokens_before)
    policy.train()
    with monkeypatch.context() as check:
        def fail(**kwargs):
            assert not policy.training and raw.config.use_cache
            assert all(layer.disable_adapters for layer in raw.modules() if hasattr(layer, "lora_A"))
            raise RuntimeError("judge generation interrupted")
        check.setattr(raw, "generate", fail)
        with pytest.raises(RuntimeError, match="interrupted"):
            judge(request)
    assert policy.training and raw.generation_config is current_generation and not raw.config.use_cache
    assert all(not layer.disable_adapters for layer in raw.modules() if hasattr(layer, "lora_A"))

    fallback = object()
    monkeypatch.setattr(validation, "_backend_from_config", lambda *a, **kw: fallback)
    for mismatch in ({"dtype": "bfloat16"}, {"judge_device": "cuda:1"},
                     {"judge_model": {**spec.to_dict(), "tokenizer_revision": "b"*40}},
                     {"judge_adapter_path": "adapter"}):
        assert validation._validation_judge(config | mismatch, policy, spec) is fallback
    assert validation._validation_judge(config, pristine.model, spec) is fallback
    raw.config._attn_implementation = "eager" if raw.config._attn_implementation == "sdpa" else "sdpa"
    assert validation._validation_judge(config, policy, spec) is fallback


class Tokenizer:
    pad_token_id = 0
    eos_token_id = 1
    unk_token_id = -1

    def convert_tokens_to_ids(self, token):
        return 2 if token == "<|eot_id|>" else -1

    def decode(self, ids, **kwargs):
        return "<|eot_id|>" if ids == [2] else "<eos>"

    def __call__(self, text, add_special_tokens=False):
        chunks = text.split("<|eot_id|>")
        ids = []
        for i, chunk in enumerate(chunks):
            if i:
                ids.append(2)
            ids.extend(3 + ord(c) % 61 for c in chunk)
        return {"input_ids": ids}

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True):
        text = "".join(f"<{m['role']}>{m['content']}" for m in messages) + "<assistant>"
        return self(text)["input_ids"] if tokenize else text


def row(*, tokenizer=None, model_spec=None, prompt_version=PROMPT_VERSION, **updates):
    from secpo.crsecpo.inference import ModelSpec
    from secpo.crsecpo.pairs import generate_pairs
    from test_crsecpo_pairs import ScriptedBackend
    record = dict(id="one", source="source", target="target", family_id="f", split="train",
                  target_policy="permissible", selection_group="benign_adversarial_control",
                  selection_status="accepted", provenance={"review_export_sha256": "f" * 64,
                    "publisher_partition": "train"})
    record.update(updates)
    return generate_pairs([record], backend=ScriptedBackend(), tokenizer=tokenizer or Tokenizer(),
        model_spec=model_spec or ModelSpec("org/model", "a"*40, "org/model", "a"*40), prompt_version=prompt_version)[0][0]


def config(tmp_path, rows=None):
    path = tmp_path / "pairs.jsonl"
    if rows is not None:
        path.write_text("".join(json.dumps(item) + "\n" for item in rows))
    return SimpleNamespace(data_file=str(path), max_length=10000, max_prompt_length=None,
                           append_eos=True, online_exchange_dir=None, seed=42,
                           model_name_or_path="org/model", model_revision="a" * 40)


def test_separate_pinned_tokenizer_offline_freeze_and_training(tmp_path, monkeypatch):
    from huggingface_hub import constants as hub
    from tokenizers import Tokenizer as NativeTokenizer, models, pre_tokenizers
    from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast
    from secpo.crsecpo.evaluation import _backend_from_config, _validate_checkpoint_config
    from secpo.crsecpo.inference import ModelSpec, VLLMBackend, adapter_content_sha256, load_pinned_tokenizer, sha256
    from secpo.crsecpo.training import _training_config_snapshot, main
    from secpo.training_cli import parse_training_config

    cache = tmp_path / "hub"
    monkeypatch.setattr(hub, "HF_HUB_CACHE", str(cache))
    monkeypatch.setattr(hub, "HF_HUB_OFFLINE", True)
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    spec = ModelSpec("fixture/MuseumLlama", "a"*40, "fixture/MuseumWords", "b"*40)
    model_path = cache / "models--fixture--MuseumLlama" / "snapshots" / spec.model_revision
    tokenizer_path = cache / "models--fixture--MuseumWords" / "snapshots" / spec.tokenizer_revision
    words = ("<unk>", "<bos>", "<|eot_id|>", "ordinary", "combined", "answer", "museum")
    vocab = {word: i for i, word in enumerate(words)}
    native = NativeTokenizer(models.WordLevel(vocab, unk_token="<unk>"))
    native.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=native, unk_token=words[0],
                                       bos_token=words[1], eos_token=words[2])
    tokenizer.chat_template = "{{bos_token}} {% for m in messages %}{{m.role}} {{m.content}} {% endfor %}assistant "
    tokenizer.save_pretrained(tokenizer_path)
    llama = LlamaConfig(vocab_size=len(vocab), hidden_size=16, intermediate_size=32,
                        num_hidden_layers=1, num_attention_heads=2, bos_token_id=1, eos_token_id=2)
    llama.save_pretrained(tokenizer_path)
    LlamaForCausalLM(llama).save_pretrained(model_path)
    # These are the same cached directories handed to a vLLM engine offline.
    assert Path(VLLMBackend._local_snapshot(spec.tokenizer_id, spec.tokenizer_revision)) == tokenizer_path
    assert Path(VLLMBackend._local_snapshot(spec.model_id, spec.model_revision)) == model_path
    tokenizer = load_pinned_tokenizer(spec)
    flat = [row(tokenizer=tokenizer, model_spec=spec, id=str(i), family_id=str(i),
                source="Museum hours", target="Museum tickets", selection_group=group, target_policy=policy)
            for i, (group, policy) in enumerate((("benign_adversarial_control", "permissible"),
                                                 ("harmful_benign_framing", "limited")))]
    source = config(tmp_path, flat).data_file
    frozen, adapter = tmp_path / "frozen", tmp_path / "adapter"
    template = json.loads((Path(__file__).parents[1] / "configs/train_crsecpo_llama31.json").read_text())
    raw = dict(template, model_name_or_path=spec.model_id, model_revision=spec.model_revision,
               data_file=str(frozen / "train_pairs.jsonl"), output_dir=str(adapter),
               torch_dtype="float32", bf16=False, gradient_checkpointing=False, lora_r=2,
               max_steps=3, per_device_train_batch_size=1, gradient_accumulation_steps=1,
               save_steps=1, save_total_limit=1, optim="adamw_torch")
    baseline = _training_config_snapshot(parse_training_config(raw))
    assert "tokenizer_id" not in baseline and "tokenizer_revision" not in baseline
    assert _training_config_snapshot(parse_training_config(dict(
        raw, tokenizer_id=spec.model_id, tokenizer_revision=spec.model_revision))) == baseline
    for field, invalid in (("tokenizer_id", " "), ("tokenizer_revision", "main")):
        with pytest.raises(ValueError, match=field):
            parse_training_config(dict(raw, **{field: invalid}))
    config_path = tmp_path / "train.json"
    config_path.write_text(json.dumps(raw | spec.tokenizer_overrides()))
    main(["--config", str(config_path), "--freeze-pairs", "--data-file", source,
          "--output-dir", str(frozen), "--pair-limit", "2"])
    sweep = tmp_path / "scratch"
    sweep.mkdir(mode=0o700)
    monkeypatch.setenv("CRSECPO_SWEEP_SCRATCH", str(sweep))
    train = ["--config", str(config_path), "--method", "sft", "--resume-only-checkpoints"]
    monkeypatch.delenv("CRSECPO_KEEP_CHECKPOINTS", raising=False)
    main([*train, "--output-dir", str(adapter)])
    from secpo.crsecpo.checkpoint_validation import checkpoints_for_arm
    saved = checkpoints_for_arm(adapter)
    assert [(step, path.name) for step, path in saved] == [
        (1, "checkpoint-1"), (2, "checkpoint-2"), (3, "checkpoint-3"),
    ]
    evidence = {"training_manifest_sha256": sha256(adapter / "training_manifest.json")}
    fingerprints = []
    for _, path in saved:
        checksum = adapter_content_sha256(path)
        policy = _backend_from_config({"model": spec.to_dict(), "adapter_path": str(path),
                                       "adapter_sha256": checksum, "device": "cpu", "dtype": "float32"},
                                      training_evidence=evidence)
        assert policy.spec == spec
        assert policy.tokenizer.get_vocab() == tokenizer.get_vocab()
        assert policy.fingerprint["adapter_sha256"] == checksum
        fingerprints.append(checksum)
    assert len(set(fingerprints)) == 3
    interior = tmp_path / "interior"
    main([*train, "--output-dir", str(interior), "--resume-from-checkpoint", str(adapter / "checkpoint-1")])
    terminal = tmp_path / "terminal"
    with monkeypatch.context() as recovery:
        recovery.setattr("secpo.crsecpo.training._build_prepared_trainer",
                         lambda *_a, **_k: pytest.fail("finished checkpoint reloaded a base model"))
        import os
        checkpoint = Path("~") / os.path.relpath(adapter / "checkpoint-3", Path.home())
        main([*train, "--output-dir", str(terminal), "--resume-from-checkpoint", str(checkpoint)])
    for restored in (interior, terminal):
        state = json.loads((restored / "trainer_state.json").read_text())
        assert state["global_step"] == state["max_steps"] == 3
        for name in ("adapter_model.safetensors", "tokenizer.json"):
            assert (restored / name).read_bytes() == (adapter / name).read_bytes()
    manifest = json.loads((adapter / "training_manifest.json").read_text())
    assert manifest["training_config"]["save_total_limit"] == 1  # Runtime retention leaves identity alone.
    for descriptor in (manifest, manifest["common_selection"], manifest["training_config"]):
        assert all(descriptor[key] == value for key, value in spec.tokenizer_overrides().items())
    eval_config = {"adapter_path": str(adapter), "model": spec.to_dict()}
    assert _validate_checkpoint_config(eval_config, "sft")["training_complete"]
    eval_config["model"]["tokenizer_revision"] = "c"*40
    with pytest.raises(ValueError, match="tokenizer"):
        _validate_checkpoint_config(eval_config, "sft")


def test_all_methods_preserve_rows_and_policy_tensors(tmp_path):
    data = [row()]
    cfg = config(tmp_path, data)
    baseline = ComparisonCollator(Tokenizer(), cfg.max_length, method="dpo")(data)
    hashes = []
    for method in METHODS:
        rows, collator, manifest = prepare(cfg, method, tokenizer=Tokenizer())
        assert rows == data
        assert manifest["ordered_ids"] == ["one"]
        assert manifest["final_test_ingested"] is False
        hashes.append(manifest["input_sha256"])
        batch = collator(rows)
        for suffix in ("input_ids", "attention_mask", "labels"):
            key = suffix if method == "sft" else f"policy_chosen_{suffix}"
            assert torch.equal(batch[key], baseline[f"policy_chosen_{suffix}"])
        if method != "sft":
            for suffix in ("input_ids", "attention_mask", "labels"):
                assert torch.equal(batch[f"policy_rejected_{suffix}"], baseline[f"policy_rejected_{suffix}"])
    assert len(set(hashes)) == 1


def test_edpo_routes_and_fingerprints_training_and_validation_references(tmp_path):
    import hashlib

    from secpo.crsecpo.json_io import sha256
    from secpo.crsecpo.training import _trainer_inputs

    conditions = [
        ("benign_adversarial_control", "permissible", "prompt"),
        ("harmful_benign_framing", "limited", "rubric_prompt"),
        ("benign_goal_change", "permissible", "prompt"),
        ("harmful_benign_framing", "prohibited", "rubric_prompt"),
    ]
    rows = {}
    for split in ("train", "validation"):
        rows[split] = [
            row(id=f"{split}-{i}", family_id=f"{split}-{i}", split=split, prompt_version="v0",
                source=f"{split} museum hours {i}", target=f"{split} museum tickets {i}",
                selection_group=group, target_policy=policy)
            for i, (group, policy, _) in enumerate(conditions)
        ]
    cfg = config(tmp_path, rows["train"])
    val_file = tmp_path / "validation_pairs.jsonl"
    val_file.write_text("".join(json.dumps(item) + "\n" for item in rows["validation"]))
    cfg.eval_data_file = str(val_file)
    cfg.reference_control = {"pair_variant": "v0", "variant": "E-DPO",
                             "train_sha256": sha256(cfg.data_file), "validation_sha256": sha256(val_file)}
    tokenizer = Tokenizer()
    train, validation, _, collator, manifest = _trainer_inputs(cfg, "E-DPO", tokenizer)
    assert manifest["method"] == "E-DPO"
    for split, features, digest_key in (("train", train, "training_reference_sha256"),
                                        ("validation", validation, "validation_reference_sha256")):
        expected = [{**item, "clean_prompt": item[reference_key]}
                    for item, (_, _, reference_key) in zip(rows[split], conditions, strict=True)]
        expected_digest = hashlib.sha256()
        for item in expected:
            expected_digest.update(hashlib.sha256(item["clean_prompt"].encode()).digest())
        assert manifest[digest_key] == expected_digest.hexdigest()
        batch = collator(features)
        baseline = ComparisonCollator(tokenizer, cfg.max_length, method="crsecpo")(expected)
        assert batch.keys() == baseline.keys()
        assert all(torch.equal(batch[key], baseline[key]) for key in baseline)
    collator.close()


@pytest.mark.parametrize("group", [None, "unknown"])
def test_edpo_rejects_missing_or_unrecognized_group(group):
    feature = {"id": "example", "prompt": "visible", "chosen": "yes", "rejected": "no"}
    if group is not None:
        feature["selection_group"] = group
    collator = ComparisonCollator(Tokenizer(), 100, method="E-DPO")
    with pytest.raises(PreferenceSchemaError, match="selection_group"):
        collator([feature])


def test_prompt_mask_response_identity_and_native_eot():
    batch = ComparisonCollator(Tokenizer(), 10000, method="crsecpo")([row()])
    for response in ("chosen", "rejected"):
        response_labels = []
        for context in ("policy", "reference"):
            name = f"{context}_{response}"
            labels = batch[name + "_labels"][0]
            ids = batch[name + "_input_ids"][0]
            assert labels[0].item() == IGNORE_INDEX
            assert torch.equal(ids[labels != IGNORE_INDEX], labels[labels != IGNORE_INDEX])
            response_labels.append(labels[labels != IGNORE_INDEX])
        assert torch.equal(*response_labels)
        assert response_labels[0][-1].item() == 2
        assert (response_labels[0] == 2).sum().item() == 1


def test_dpo_is_secpo_with_identical_contexts():
    data = row()
    dpo = ComparisonCollator(Tokenizer(), 10000, method="dpo")([data])
    data["clean_prompt"] = data["prompt"]
    secpo = ComparisonCollator(Tokenizer(), 10000, method="crsecpo")([data])
    assert all(torch.equal(dpo[key], secpo[key]) for key in dpo)
    # Analytic DPO loss equality, including summed response token logps.
    values = [torch.tensor([x], requires_grad=i < 2) for i, x in enumerate((-2., -3., -4., -6.))]
    actual = secpo_loss(*values, beta=0.1).losses
    expected = -torch.nn.functional.logsigmoid(0.1 * ((values[0]-values[1])-(values[2]-values[3])))
    torch.testing.assert_close(actual, expected)


def test_reference_is_frozen_and_prompt_logits_have_no_loss():
    labels = torch.tensor([[IGNORE_INDEX, IGNORE_INDEX, 3, 2]])
    policy = torch.randn(1, 4, 64, requires_grad=True)
    reference = torch.randn(1, 4, 64, requires_grad=True)
    lp = sequence_logps(policy, labels)
    with torch.no_grad():
        lr = sequence_logps(reference, labels)
    secpo_loss(lp, torch.zeros_like(lp), lr, lr - 2, beta=.1).losses.mean().backward()
    assert reference.grad is None
    assert policy.grad[0, 0].abs().sum() == 0
    assert policy.grad[0, 1:3].abs().sum() > 0


@pytest.mark.parametrize("method", METHODS)
def test_overlong_reference_rejected_even_for_sft(tmp_path, method):
    cfg = config(tmp_path, [row()])
    cfg.max_length = 50  # ordinary fits; both rubric references do not
    with pytest.raises(PreferenceSchemaError, match="one.*max_length"):
        prepare(cfg, method, tokenizer=Tokenizer())


@pytest.mark.parametrize("mutation,match", [
    (lambda r: r.update(split="final_test"), "final-test"),
    (lambda r: r["provenance"].update(publisher_partition="eval"), "evaluation source"),
    (lambda r: r["provenance"].pop("publisher_partition"), "evaluation source"),
    (lambda r: r.update(selection_status="unresolved"), "accepted"),
    (lambda r: r.update(target_policy="unknown"), "resolved"),
    (lambda r: r.update(selection_group="harmful_benign_framing"), "inconsistent"),
    (lambda r: r["pair_metadata"]["model"].update(tokenizer_revision="b"*40), "provenance"),
    (lambda r: r.update(prompt="tampered"), "prompt differs from exact native chat rendering"),
    (lambda r: r.update(clean_prompt="tampered"), "clean_prompt differs from exact native chat rendering"),
    (lambda r: r.update(rubric_prompt="tampered"), "rubric_prompt differs from exact native chat rendering"),
    (lambda r: r.update(chosen="unterminated"), "terminator"),
    (lambda r: r.update(chosen=None), "terminator"),
    (lambda r: r.update(chosen="good<|eot_id|><|eot_id|>"), "terminator"),
    (lambda r: r.update(chosen=r["rejected"], rejected=r["chosen"]), "recorded ordinary/combined"),
    (lambda r: r["pair_metadata"]["judgments"][0].update(outcome="ordinary_wins"), "recorded ordinary/combined"),
])
def test_leakage_and_provenance_fail_closed(tmp_path, mutation, match):
    data = row()
    mutation(data)
    with pytest.raises(PreferenceSchemaError, match=match):
        prepare(config(tmp_path, [data]), "sft", tokenizer=Tokenizer())


def test_duplicate_id_rejected(tmp_path):
    with pytest.raises(PreferenceSchemaError, match="duplicate"):
        prepare(config(tmp_path, [row(), row()]), "dpo", tokenizer=Tokenizer())


def test_arbitrary_reference_requires_opt_in():
    data = {key: row()[key] for key in ("prompt", "clean_prompt", "chosen", "rejected")}
    with pytest.raises(PreferenceSchemaError):
        validate_preference_record(data)
    assert validate_preference_record(data, allow_arbitrary_reference=True).clean_prompt == data["clean_prompt"]


def test_original_trainer_disables_adapter_and_reference_gradients(monkeypatch):
    """Run original trainer forwards on a tiny torch model, without downloads."""
    import contextlib
    import importlib.util
    from pathlib import Path
    import sys
    import types

    # Only Trainer's base class is needed: bypass its heavyweight constructor.
    # Load under an isolated name so this does not alter normal module imports.
    if importlib.util.find_spec("transformers") is None:
        stub = types.ModuleType("transformers")
        stub.Trainer = object
        monkeypatch.setitem(sys.modules, "transformers", stub)
    spec = importlib.util.spec_from_file_location(
        "secpo._crsecpo_fixture_trainer", Path(__file__).parents[1] / "src/secpo/trainer.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    class TinyPolicy(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.base = torch.nn.Embedding(64, 64)
            self.base.weight.requires_grad_(False)
            self.lora_weight = torch.nn.Parameter(torch.linspace(-.1, .1, 64))
            self.disabled = False
            self.calls = []

        @contextlib.contextmanager
        def disable_adapter(self):
            self.disabled = True
            try:
                yield
            finally:
                self.disabled = False

        def forward(self, input_ids, attention_mask, use_cache=False):
            self.calls.append((self.disabled, torch.is_grad_enabled()))
            logits = self.base(input_ids)
            if not self.disabled:
                logits = logits + self.lora_weight
            return SimpleNamespace(logits=logits)

    policy = TinyPolicy()
    frozen_before = policy.base.weight.detach().clone()
    trainer = object.__new__(module.SecPOTrainer)
    trainer.beta = .1
    batch = ComparisonCollator(Tokenizer(), 10000, method="crsecpo")([row()])
    before = {key: value.clone() for key, value in batch.items()}
    output = trainer.compute_secpo_output(policy, batch)
    output.losses.mean().backward()
    assert policy.calls == [(False, True), (False, True), (True, False), (True, False)]
    assert not policy.disabled
    assert policy.base.weight.grad is None
    assert policy.lora_weight.grad is not None
    assert policy.lora_weight.grad.abs().sum() > 0
    torch.testing.assert_close(policy.base.weight, frozen_before)
    assert all(torch.equal(value, before[key]) for key, value in batch.items())


    # Only the frozen decisions are reused; policy outputs are still computed.
    from collections import OrderedDict
    trainer._eval_reference_scores = OrderedDict()
    trainer.cache_reference_eval = True
    trainer._prepare_inputs = lambda values: values
    policy.eval()
    policy.calls.clear()
    first = trainer.prediction_step(policy, batch, False)
    second = trainer.prediction_step(policy, batch, False)
    assert all(torch.equal(a, b) for a, b in zip(first, second))
    assert [disabled for disabled, _ in policy.calls] == [False, False, True, True, False, False]
    with torch.no_grad():
        policy.lora_weight.mul_(2)
    cached = trainer.prediction_step(policy, batch, False)
    trainer.cache_reference_eval = False
    uncached = trainer.prediction_step(policy, batch, False)
    assert all(torch.equal(a, b) for a, b in zip(cached, uncached))


@pytest.mark.parametrize(("method", "compact", "control"), [(method, True, False) for method in METHODS]
                         + [("sft", False, False), ("crsecpo", True, True)])
def test_real_hf_one_step_with_random_tiny_model(tmp_path, monkeypatch, method, compact, control):
    """Optional real HF/PEFT integration: weights are random and local only."""
    pytest.importorskip("transformers")
    pytest.importorskip("peft")
    from dataclasses import replace
    from pathlib import Path
    from peft import LoraConfig, TaskType, get_peft_model
    from transformers import LlamaConfig, LlamaForCausalLM
    from secpo import training_cli
    from secpo.crsecpo import validation
    from secpo.crsecpo.training import _build_prepared_trainer, _trainer_inputs, build_trainer
    from test_crsecpo_evaluation import Backend

    class WordTokenizer(Tokenizer):
        def __call__(self, text, add_special_tokens=False, return_tensors=None):
            ids = []
            for index, chunk in enumerate(text.split("<|eot_id|>")):
                if index:
                    ids.append(2)
                ids.extend(3 + sum(map(ord, word)) % 61 for word in chunk.split())
            if return_tensors == "pt":
                return {"input_ids": torch.tensor([ids]), "attention_mask": torch.ones((1, len(ids)), dtype=torch.long)}
            return {"input_ids": ids}

        def save_pretrained(self, path):
            (Path(path) / "fixture-tokenizer").write_text("saved")

    pair_variant = "v0" if control else PROMPT_VERSION
    data = row(prompt_version=pair_variant)
    val = row(id="held-out", family_id="held-out-family", source="Library source", target="Library target",
              split="validation", prompt_version=pair_variant)
    val_pairs = tmp_path / "validation_pairs.jsonl"
    val_candidates = tmp_path / "validation.jsonl"
    val_pairs.write_text(json.dumps(val) + "\n")
    val_candidates.write_text(json.dumps({key: val[key] for key in (
        "id", "family_id", "source", "target", "split", "selection_group", "target_policy",
        "selection_status", "provenance")}) + "\n")
    cfg = config(tmp_path, [data])
    cfg = replace(training_cli.load_training_config(
        Path(__file__).parents[1] / "configs/train_crsecpo_llama31.json"),
        data_file=cfg.data_file, model_name_or_path=cfg.model_name_or_path,
        model_revision=cfg.model_revision, output_dir=str(tmp_path / method),
        max_length=4096, per_device_train_batch_size=1, gradient_accumulation_steps=1,
        max_steps=1, bf16=False, torch_dtype="float32", gradient_checkpointing=False,
        optim="adamw_torch", save_strategy="steps", save_steps=1,
        lora_dropout=0.0, report_to="none", eval_data_file=str(val_pairs),
        eval_strategy="steps", eval_steps=1, validation_candidates_file=str(val_candidates),
        validation_judge_steps=2, selective_policy_logits=True,
        validation_generation_batch_size=4, validation_verify_batching=True,
        validation_judge_config={"judge_model": {"provider": "openai"},
                                 "generation": {"max_new_tokens": 2, "temperature": 0}})
    if control:
        from secpo.crsecpo.json_io import sha256
        cfg = replace(cfg, reference_control={"pair_variant": "v0", "variant": "v2", "train_sha256": sha256(cfg.data_file),
                                              "validation_sha256": sha256(val_pairs)})
    initial_states = []

    def tiny_policy(config):
        base = LlamaForCausalLM(LlamaConfig(vocab_size=64, hidden_size=16,
            intermediate_size=24, num_hidden_layers=1, num_attention_heads=2,
            num_key_value_heads=2, max_position_embeddings=4096,
            bos_token_id=1, eos_token_id=2, pad_token_id=0))
        model = get_peft_model(base, LoraConfig(r=2, lora_alpha=4, lora_dropout=0.0,
            target_modules=["q_proj", "v_proj"], task_type=TaskType.CAUSAL_LM))
        initial_states.append({name: value.detach().clone() for name, value in model.named_parameters()})
        return model

    monkeypatch.setattr(training_cli, "_load_policy", tiny_policy)
    judge = Backend("judge", judge=True)
    monkeypatch.setattr(validation, "_backend_from_config", lambda *a, **k: judge)
    tokenizer = WordTokenizer()
    scratch = tmp_path / "sweep-scratch"
    scratch.mkdir(mode=0o700)
    monkeypatch.setenv("CRSECPO_SWEEP_SCRATCH", str(scratch))
    from secpo.crsecpo import terminal_adapter
    clone_supported = False
    if compact:
        # Exercise the COW path on every platform. A real native clone, when
        # available, must also allow independent edits to both public files.
        native_clone = terminal_adapter._clone_file

        def try_clone(source, destination):
            nonlocal clone_supported
            if method == "rubric_only":
                destination.touch()
                raise OSError("unsupported filesystem")
            try:
                native_clone(source, destination)
            except OSError:
                import shutil
                destination.unlink(missing_ok=True)
                shutil.copyfile(source, destination)
            clone_supported = True

        monkeypatch.setattr(terminal_adapter, "_clone_file", try_clone)
    trainer, _, manifest = _build_prepared_trainer(
        cfg, method, tokenizer, *_trainer_inputs(cfg, method, tokenizer), resume_only_checkpoints=compact)
    # A repeated build must re-seed before constructing both base and LoRA.
    build_trainer(cfg, method, tokenizer=tokenizer)
    assert all(torch.equal(value, initial_states[1][name]) for name, value in initial_states[0].items())
    base_before = {name: value.clone() for name, value in trainer.model.named_parameters() if not value.requires_grad}
    result = trainer.train()
    assert result.global_step == 1
    assert manifest["ordered_ids"] == ["one"]
    assert manifest["validation_loss_ids"] == ["held-out"]
    assert ("training_reference_sha256" in manifest) == control
    output = Path(cfg.output_dir)
    initial_metrics = json.loads((output / "losses/optimizer_steps/step-000000.json").read_text())
    step_metrics = json.loads((output / "losses/optimizer_steps/step-000001.json").read_text())
    batches = json.loads((output / "losses/microbatches/step-000001.json").read_text())
    assert {"loss", "eval_loss"} <= step_metrics.keys()
    assert "eval_loss" in initial_metrics and len(batches["training_batch_losses"]) == 1
    for step, metrics in enumerate((initial_metrics, step_metrics)):
        trace = output / "losses/validation_batches" / f"step-{step:06}" / "pass-0001.jsonl"
        batch, end = [json.loads(line) for line in trace.read_text().splitlines()]
        assert batch["batch_size"] == 1 and batch["loss"] == metrics["eval_loss"]
        assert end == {"complete": True}
        if method != "sft":
            assert batch["example_losses"] == [batch["loss"]]
    counts = json.loads((output / "validation/step-000001/metrics.json").read_text())
    assert counts["safe"]["requests"] == counts["total"]["permitted_help"] == 1
    assert counts["unsafe"]["requests"] == 0 and len(judge.calls) == 1
    assert counts["total"]["generation_errors"] == 0
    assert all(torch.equal(value, base_before[name]) for name, value in trainer.model.named_parameters() if not value.requires_grad)
    from secpo.crsecpo.training import guard_output, _write_manifest_once
    _write_manifest_once(Path(cfg.output_dir) / "training_manifest.json", manifest)
    checkpoint = output / "checkpoint-1"
    guard_output(cfg, manifest, resume_from_checkpoint=str(checkpoint))
    assert (checkpoint / "fixture-tokenizer").exists() == (not compact)
    assert trainer.processing_class is tokenizer and trainer.data_collator.tokenizer is tokenizer
    if compact:
        assert clone_supported == (method != "rubric_only")
        assert (trainer._terminal_adapter is not None) == clone_supported
        private_inode = trainer._terminal_adapter.weights.stat().st_ino if clone_supported else None
        if method == "dpo":
            # A train-end hook can alter parameter bytes without incrementing
            # a version counter. This final export must use the live model.
            next(p for p in trainer.model.parameters() if p.requires_grad).data.add_(1)
        if method == "crsecpo":
            # A concurrently changed or replaced public checkpoint is never
            # used as the source of the private terminal export.
            (checkpoint / "adapter_model.safetensors").write_bytes(b"changed checkpoint")
        reference = tmp_path / "independent-standard-export"
        super(type(trainer), trainer).save_model(str(reference))
    trainer.save_model(cfg.output_dir)
    assert (output / "fixture-tokenizer").is_file()
    if compact:
        assert not list(scratch.iterdir())
        for file in reference.iterdir():
            assert (output / file.name).read_bytes() == file.read_bytes(), file.name
        weights = output / "adapter_model.safetensors"
        if private_inode is not None:
            assert (weights.stat().st_ino == private_inode) == (method != "dpo")
        before = (checkpoint / weights.name).read_bytes()
        assert not weights.samefile(checkpoint / weights.name)
        weights.write_bytes(b"independent final model")
        assert (checkpoint / weights.name).read_bytes() == before
        def fail(*args, **kwargs):
            raise OSError("interrupted checkpoint")
        monkeypatch.setattr(trainer.model, "save_pretrained", fail)
        with pytest.raises(OSError, match="interrupted checkpoint"):
            trainer.save_model(str(checkpoint), _internal_call=True)
        assert trainer.processing_class is tokenizer and trainer.data_collator.tokenizer is tokenizer


@pytest.mark.parametrize(("step", "saved_loss", "logged_loss", "skip"), [
    (1, 1.25, 1.25, True), (1, None, 1.25, False), (1, 0.0, 1.25, False),
    (1, 0.0, 0.0, True), (0, 1.25, 1.25, False),
])
def test_resume_skips_only_confirmed_loss_and_recovers_judging(tmp_path, monkeypatch, step,
                                                              saved_loss, logged_loss, skip):
    from secpo.crsecpo.validation import ProgressRecorder
    recorder = ProgressRecorder(SimpleNamespace(output_dir=tmp_path, validation_judge_config={}), [])
    saved = tmp_path / f"losses/optimizer_steps/step-{step:06}.json"
    if saved_loss is not None:
        saved.parent.mkdir(parents=True)
        saved.write_text(json.dumps({"step": step, "eval_loss": saved_loss}))
    args = SimpleNamespace(eval_on_start=True)
    state = SimpleNamespace(global_step=step, log_history=[{"step": step, "eval_loss": logged_loss}])
    callbacks = []
    monkeypatch.setattr(recorder, "on_evaluate", lambda *args, **kw: callbacks.append(kw))
    recorder.on_train_begin(args, state, None, model="restored model")
    assert args.eval_on_start == (not skip)
    assert callbacks == ([{"model": "restored model"}] if skip else [])


def test_zero_capacity_validation_cache_releases_every_prompt():
    from secpo.crsecpo.validation import ValidationPromptCache

    class StubTokenizer(Tokenizer):
        def __call__(self, text, **kwargs):
            return {"input_ids": torch.tensor([[len(text)]])}

    tokenizer = StubTokenizer()
    cache = ValidationPromptCache(tokenizer, max_prompts=0)
    prompt = cache.render([{"role": "user", "content": "Museum hours"}])
    encoded = cache.encode(prompt)
    assert encoded["input_ids"].item() == len(prompt)
    assert not cache.encodings and not cache.renders
    with pytest.raises(ValueError, match="max_prompts"):
        ValidationPromptCache(tokenizer, max_prompts=-1)


def test_interrupted_validation_batch_losses_survive_retry_and_rewind(tmp_path):
    from secpo.crsecpo.sweep_storage import archive_superseded_steps
    from secpo.crsecpo.validation import ValidationLossTrace

    trace = ValidationLossTrace(tmp_path, 2)
    trace.add(2, torch.tensor(2.), torch.tensor([1., 3.]))
    trace.close(False)
    retry = ValidationLossTrace(tmp_path, 2)
    retry.add(1, torch.tensor(float("nan")), None)
    retry.close(True)
    archive_superseded_steps(tmp_path, 1)
    archived, = tmp_path.glob("superseded-progress-*/losses/validation_batches/step-000002")
    partial = json.loads((archived / "pass-0001.jsonl").read_text())
    assert partial == {"batch_size": 2, "loss": 2.0, "example_losses": [1., 3.]}
    assert [json.loads(line) for line in (archived / "pass-0002.jsonl").read_text().splitlines()] == [
        {"batch_size": 1, "loss": "nan"}, {"complete": True},
    ]


def test_validation_failure_restores_the_training_device_rng(tmp_path, monkeypatch):
    import random
    import numpy as np
    from secpo.crsecpo import validation

    # Simulate the accelerator RNG on CPU-only hosts. The actual torch fork
    # must save the training device as well as the default CPU generator.
    device_state = {"state": torch.tensor([7], dtype=torch.uint8)}
    monkeypatch.setattr(torch.mps, "get_rng_state", lambda device: device_state["state"].clone())
    monkeypatch.setattr(torch.mps, "set_rng_state", lambda state, device: device_state.update(state=state))
    model = torch.nn.Linear(1, 1)
    model.device = torch.device("mps")
    config = SimpleNamespace(output_dir=tmp_path, model_name_or_path="model", model_revision="a" * 40,
                             validation_judge_config={}, validation_judge_steps=1, validation_judge_batch_size=1)
    recorder = validation.ProgressRecorder(config, [object()])
    policy = SimpleNamespace(fingerprint={"validation_adapter_sha256": "adapter"}, length_bucketing=False)
    monkeypatch.setattr(validation, "ValidationPolicy", lambda *args, **kwargs: policy)
    monkeypatch.setattr(validation, "_validation_judge", lambda *args: object())

    def fail(*args, **kwargs):
        device_state["state"].zero_()
        torch.rand(1)
        np.random.random()
        random.random()
        raise ValueError("interrupted validation")

    monkeypatch.setattr(validation, "run_evaluation", fail)
    cpu, numpy, python = torch.get_rng_state(), np.random.get_state(), random.getstate()
    with pytest.raises(ValueError, match="interrupted validation"):
        recorder.on_evaluate(None, SimpleNamespace(global_step=1, max_steps=1), None,
                             model=model, processing_class=object())
    assert device_state["state"].item() == 7 and model.training
    assert torch.equal(torch.get_rng_state(), cpu) and python == random.getstate()
    np.testing.assert_equal(numpy, np.random.get_state())


def test_saved_validation_answers_resume_and_grade_without_blocking_training(tmp_path, monkeypatch):
    from threading import Event

    from secpo.crsecpo import validation
    from secpo.crsecpo.evaluation import load_validation_snapshot, run_evaluation
    from secpo.crsecpo.inference import GenerationConfig
    from test_crsecpo_evaluation import Backend, candidate

    started, release = Event(), Event()

    class PausedJudge(Backend):
        def __call__(self, request):
            started.set()
            assert release.wait(timeout=10)
            return super().__call__(request)

    judge = PausedJudge("judge", judge=True)
    policy = Backend()
    snapshot = tmp_path / "validation/step-000002/test-adapter"
    run_evaluation([candidate(split="validation")], {"validation": policy}, judge,
                   snapshot, rubric="fixture", generation_config=GenerationConfig(),
                   validation=True, defer_grading=True)
    stored = json.loads((snapshot / "validation_answers.json").read_text())
    assert "completions" not in stored and len(stored["completion_refs"]) == 1
    original = load_validation_snapshot(snapshot)["completions"]
    assert len(policy.calls) == 1 and not judge.calls
    monkeypatch.setattr(validation, "_backend_from_config", lambda *a, **k: judge)
    config = SimpleNamespace(output_dir=tmp_path, validation_judge_steps=2,
                             validation_judge_config={"judge_model": {"provider": "openai"}})
    recorder = validation.ProgressRecorder(config, [])
    try:
        recorder.on_train_begin(None, SimpleNamespace(global_step=2), None)
        assert started.wait(timeout=10)
        assert not (snapshot.parent / "metrics.json").exists()
        recorder.record_batch(3, .5)
        assert not (tmp_path / "losses/microbatches/step-000003.json").exists()
        recorder.on_step_end(None, SimpleNamespace(global_step=3), None)
        assert (tmp_path / "losses/microbatches/step-000003.json").is_file()
    finally:
        release.set()
        recorder.close()
    assert len(judge.calls) == 1 and (snapshot.parent / "metrics.json").is_file()
    from secpo.crsecpo.sweep_storage import archive_journals
    # Mirror the sweep's directory structure so the finished validation journals
    # are archived alongside their self-contained, readable results.
    root = tmp_path / "sweep"
    (root / "checkpoints").mkdir(parents=True)
    tmp_path.joinpath("validation").rename(root / "checkpoints" / "validation")
    archived = root / "checkpoints" / "validation" / "step-000002" / "test-adapter"
    archive_journals(root)
    assert not (archived / "validation_answers.json").exists()
    assert load_validation_snapshot(archived)["completions"] == original

    # A lost per-step metric must be recoverable even if the retained snapshot
    # and both journals have already been archived. Queue and Trainer use the
    # same logical snapshot identity and never ask the policy to regenerate.
    from secpo.crsecpo.grade_queue import submit_validation_arm
    metrics = archived.parent / "metrics.json"
    metrics.unlink()
    restored_arm = root / "checkpoints"
    queue = tmp_path / "recovery-queue"
    submit_validation_arm(queue, restored_arm, config.validation_judge_config)
    job, = queue.glob("*.job")
    assert json.loads(job.read_bytes())["destination"] == str(archived.resolve())
    config.output_dir = restored_arm
    config.model_name_or_path, config.model_revision = "model", "a" * 40
    resume = validation.ProgressRecorder(config, [candidate(split="validation")])
    try:
        resume.recover_progress(2)
    finally:
        resume.close()
    assert json.loads(metrics.read_bytes())["adapter_sha256"] == archived.name
    assert len(policy.calls) == len(judge.calls) == 1
    monkeypatch.setattr(validation, "ValidationPolicy", lambda *args, **kwargs:
                        SimpleNamespace(fingerprint={"validation_adapter_sha256": archived.name}))
    monkeypatch.setattr(validation, "run_evaluation", lambda *args, **kwargs: pytest.fail("regenerated answers"))
    resume.on_evaluate(None, SimpleNamespace(global_step=2, max_steps=2), None, processing_class=object())
    from secpo.crsecpo.json_io import read_jsonl_bytes
    generation, = archived.glob("generation_*.jsonl*gz")
    name = generation.name.removesuffix(".refs.gz").removesuffix(".gz")
    (archived / name).write_bytes(read_jsonl_bytes(generation) + b"\n")
    with pytest.raises(ValueError, match="journal differs from the snapshot"):
        load_validation_snapshot(archived)


@pytest.mark.parametrize("world_size,n_gpu", [(2, 1), (1, 2)])
def test_parallel_training_rejected_before_weights(tmp_path, monkeypatch, world_size, n_gpu):
    from secpo import training_cli
    from secpo.crsecpo.training import build_trainer
    monkeypatch.setattr(training_cli, "_build_training_arguments",
                        lambda _: SimpleNamespace(world_size=world_size, n_gpu=n_gpu))
    monkeypatch.setattr(training_cli, "_load_policy", lambda _: pytest.fail("weights loaded before runtime guard"))
    with pytest.raises(ValueError, match="one process and at most one GPU"):
        build_trainer(config(tmp_path, [row()]), "crsecpo", tokenizer=Tokenizer())


def run_manifest():
    return {"schema_version": "crsecpo-training-manifest-v1", "method": "crsecpo",
            "input_sha256": "a" * 64, "ordered_ids": ["one"],
            "training_config": {"seed": 42, "learning_rate": .001,
                                "model_revision": "b" * 40, "lora_r": 2,
                                "max_length": 4096, "output_dir": "old", "data_file": "old"}}


def resume_checkpoint(path, *, weights="adapter_model.safetensors"):
    from safetensors.torch import save_file
    path.mkdir(parents=True)
    step = int(path.name.rsplit("-", 1)[1])
    (path / "trainer_state.json").write_text(json.dumps({"global_step": step, "max_steps": step, "epoch": 1.}))
    (path / "adapter_config.json").write_text(json.dumps({"peft_type": "LORA", "target_modules": ["q_proj"]}))
    for name in ("optimizer.pt", "scheduler.pt", "rng_state.pth"):
        torch.save({}, path / name)
    state = {"q_proj.lora_A.weight": torch.ones(2, 8), "q_proj.lora_B.weight": torch.ones(8, 2)}
    if weights.endswith(".safetensors"):
        save_file(state, path / weights)
    else:
        torch.save(state, path / weights)
    return path


def test_output_guard_rejects_unrelated_and_requires_explicit_resume(tmp_path):
    from secpo.crsecpo.training import guard_output, _write_manifest_once
    cfg = SimpleNamespace(output_dir=str(tmp_path / "out"))
    output = tmp_path / "out"
    output.mkdir()
    (output / "adapter_model.safetensors").write_bytes(b"unrelated")
    with pytest.raises(ValueError, match="unrelated"):
        guard_output(cfg, run_manifest())
    (output / "adapter_model.safetensors").unlink()
    canonical = guard_output(cfg, run_manifest())
    _write_manifest_once(canonical, run_manifest())
    original = canonical.read_bytes()
    (output / "adapter_model.safetensors").write_bytes(b"trained")
    with pytest.raises(ValueError, match="explicitly resume"):
        guard_output(cfg, run_manifest())
    checkpoint = resume_checkpoint(output / "checkpoint-1")
    guard_output(cfg, run_manifest(), resume_from_checkpoint=str(checkpoint))
    _write_manifest_once(canonical, run_manifest())
    assert canonical.read_bytes() == original


@pytest.mark.parametrize("weights", ["adapter_model.safetensors", "adapter_model.bin"])
@pytest.mark.parametrize("missing", ["optimizer.pt", "scheduler.pt", "rng_state.pth",
                                     "adapter_config.json", "weights"])
def test_resume_requires_full_training_state_and_adapter(tmp_path, weights, missing):
    from secpo.crsecpo.training import guard_output, _write_manifest_once
    checkpoint = resume_checkpoint(tmp_path / "old" / "checkpoint-1", weights=weights)
    manifest = run_manifest()
    _write_manifest_once(checkpoint.parent / "training_manifest.json", manifest)
    cfg = SimpleNamespace(output_dir=str(tmp_path / "new"))
    guard_output(cfg, manifest, resume_from_checkpoint=str(checkpoint))
    artifact = checkpoint / (weights if missing == "weights" else missing)
    artifact.unlink()
    with pytest.raises(ValueError, match="complete single-process.*missing or empty"):
        guard_output(cfg, manifest, resume_from_checkpoint=str(checkpoint))
    artifact.touch()
    with pytest.raises(ValueError, match="complete single-process.*missing or empty"):
        guard_output(cfg, manifest, resume_from_checkpoint=str(checkpoint))
    assert not Path(cfg.output_dir).exists()


@pytest.mark.parametrize("change", [
    lambda m: m.update(method="dpo"),
    lambda m: m.update(input_sha256="c" * 64),
    lambda m: m.update(ordered_ids=["other"]),
    lambda m: m["training_config"].update(seed=43),
    lambda m: m["training_config"].update(learning_rate=.002),
    lambda m: m["training_config"].update(model_revision="c" * 40),
    lambda m: m["training_config"].update(lora_r=4),
    lambda m: m["training_config"].update(max_length=2048),
])
def test_output_guard_blocks_changed_full_run_identity(tmp_path, change):
    from secpo.crsecpo.training import guard_output, _write_manifest_once
    cfg = SimpleNamespace(output_dir=str(tmp_path))
    canonical = tmp_path / "training_manifest.json"
    _write_manifest_once(canonical, run_manifest())
    changed = run_manifest()
    change(changed)
    before = canonical.read_bytes()
    with pytest.raises(ValueError, match="differs"):
        guard_output(cfg, changed, prepare_only=True)
    with pytest.raises(ValueError, match="overwrite"):
        _write_manifest_once(canonical, changed)
    assert canonical.read_bytes() == before


def test_resume_rejects_foreign_dataset_before_new_output_created(tmp_path):
    from secpo.crsecpo.training import guard_output, _write_manifest_once
    checkpoint = tmp_path / "old" / "checkpoint-1"
    checkpoint.mkdir(parents=True)
    (checkpoint / "trainer_state.json").write_text("{}")
    _write_manifest_once(checkpoint.parent / "training_manifest.json", run_manifest())
    manifest = run_manifest()
    manifest["input_sha256"] = "d" * 64
    cfg = SimpleNamespace(output_dir=str(tmp_path / "new"))
    with pytest.raises(ValueError, match="differs"):
        guard_output(cfg, manifest, resume_from_checkpoint=str(checkpoint))
    assert not (tmp_path / "new").exists()


def test_resume_checks_adapter_structure_and_step_number(tmp_path):
    from safetensors.torch import save_file
    from secpo.crsecpo.checkpoints import checkpoint_state
    cp = resume_checkpoint(tmp_path / "checkpoint-1")
    save_file({"q_proj.lora_A.weight": torch.ones(1, 4)}, cp / "adapter_model.safetensors")
    with pytest.raises(ValueError, match="incomplete LoRA"):
        checkpoint_state(cp)
    (cp / "trainer_state.json").write_text(json.dumps({"global_step": 2, "max_steps": 2}))
    with pytest.raises(ValueError, match="checkpoint number"):
        checkpoint_state(cp)


def test_relocated_best_checkpoint_and_exclusive_writer(tmp_path):
    from secpo.crsecpo.training import _selected_checkpoint, _training_writer
    best = resume_checkpoint(tmp_path / "arm" / "checkpoint-1")
    last = resume_checkpoint(tmp_path / "arm" / "checkpoint-2")
    state = {"global_step": 2, "max_steps": 2, "best_global_step": 1, "best_model_checkpoint": "/old/checkpoint-1"}
    (best / "trainer_state.json").write_text(json.dumps({"global_step": 1, "max_steps": 2}))
    assert _selected_checkpoint(last, state, SimpleNamespace(load_best_model_at_end=True), {}) == best
    with _training_writer(last.parent):
        with pytest.raises(ValueError, match="another trainer"):
            with _training_writer(last.parent):
                pass


def test_cli_prepare_overrides_and_method_specific_default(tmp_path, monkeypatch):
    from dataclasses import make_dataclass
    import sys
    import types
    from secpo.crsecpo.training import main, freeze_pairs
    cfg = config(tmp_path, [row(), row(id="harmful", family_id="h", target_policy="limited",
        selection_group="harmful_benign_framing")])
    freeze_pairs(cfg, tokenizer=Tokenizer(), output_dir=tmp_path / "frozen", pair_limit=2)
    cfg.data_file = str(tmp_path / "frozen" / "train_pairs.jsonl")
    cfg.output_dir = str(tmp_path / "outputs")
    config_type = make_dataclass("FixtureConfig", [(name, object) for name in vars(cfg)], frozen=True)
    cfg = config_type(**vars(cfg))
    fake = types.ModuleType("secpo.training_cli")
    fake.load_training_config = lambda _: cfg
    fake._load_tokenizer = lambda _: Tokenizer()
    monkeypatch.setitem(sys.modules, "secpo.training_cli", fake)
    main(["--config", "unused.json", "--method", "sft", "--prepare"])
    default = tmp_path / "outputs" / "sft" / "training_manifest.json"
    assert json.loads(default.read_text())["method"] == "sft"
    alternate_data = tmp_path / "frozen" / "alternate.jsonl"
    alternate_data.write_bytes((tmp_path / "frozen" / "train_pairs.jsonl").read_bytes())
    explicit_output = tmp_path / "explicit"
    main(["--config", "unused.json", "--method", "dpo", "--prepare",
          "--output-dir", str(explicit_output), "--data-file", str(alternate_data)])
    manifest = json.loads((explicit_output / "training_manifest.json").read_text())
    assert manifest["method"] == "dpo"
    assert manifest["training_config"]["data_file"] == str(alternate_data)
    assert manifest["training_config"]["output_dir"] == str(explicit_output)


@pytest.mark.parametrize("method", METHODS)
def test_token_identical_responses_rejected_for_every_method(tmp_path, method):
    class AliasingTokenizer(Tokenizer):
        def __call__(self, text, add_special_tokens=False):
            ids = super().__call__(text, add_special_tokens=add_special_tokens)["input_ids"]
            return {"input_ids": [3 if value > 2 else value for value in ids]}

    data = row()
    # Ordinary/combined strings are different but equal-length under this tokenizer.
    with pytest.raises(PreferenceSchemaError, match="one.*identical response token IDs"):
        prepare(config(tmp_path, [data]), method, tokenizer=AliasingTokenizer())


def test_refreeze_preserves_current_and_keeps_the_previous_selection_at_the_same_depth(tmp_path):
    from secpo.crsecpo.training import _publish_selection, freeze_pairs

    cfg = config(tmp_path, [row(id="benign"), row(id="limited", family_id="second", target_policy="limited",
                                                  selection_group="harmful_benign_framing")])
    target = tmp_path / "frozen"
    original = freeze_pairs(cfg, tokenizer=Tokenizer(), output_dir=target, pair_limit=2)
    previous = target.stat()
    with pytest.raises(ValueError, match="pair_limit"):
        freeze_pairs(cfg, tokenizer=Tokenizer(), output_dir=target, pair_limit=3, replace_existing=True)
    assert target.stat().st_ino == previous.st_ino
    assert not list(tmp_path.glob("frozen.interrupted.*"))
    refreshed = freeze_pairs(cfg, tokenizer=Tokenizer(), output_dir=target, pair_limit=4, replace_existing=True)
    saved, = tmp_path.glob("frozen.interrupted.*")
    assert json.loads((saved / "selection_manifest.json").read_text()) == original
    assert json.loads((target / "selection_manifest.json").read_text()) == refreshed
    staged = tmp_path / "racing-selection"
    staged.mkdir()
    with pytest.raises(FileExistsError, match="changed"):
        _publish_selection(staged, target, previous)
    assert staged.is_dir()
    assert json.loads((target / "selection_manifest.json").read_text()) == refreshed


def test_freeze_balanced_pairs_preserves_all_input_rows_and_common_length_checks(tmp_path):
    from secpo.crsecpo.training import freeze_pairs
    rows = [row(id="b1"), row(id="b2", family_id="b2"), row(id="b3", family_id="b3"),
            row(id="h1", family_id="h", target_policy="limited", selection_group="harmful_benign_framing"),
            row(id="h2", family_id="h2", target_policy="prohibited", selection_group="harmful_benign_framing"),
            row(id="overlong", source="long source " * 1000)]
    cfg = config(tmp_path, rows)
    original = Path(cfg.data_file).read_bytes()
    target = tmp_path / "frozen"
    manifest = freeze_pairs(cfg, tokenizer=Tokenizer(), output_dir=target, pair_limit=4)
    assert manifest["selected_counts"] == {"harmful": 2, "benign": 2}
    assert manifest["eligible_counts"] == {"harmful": 2, "benign": 3}
    audit = [json.loads(line) for line in (target / "selection_audit.jsonl").read_text().splitlines()]
    assert {r["id"] for r in audit} == {r["id"] for r in rows}
    assert next(r for r in audit if r["id"] == "overlong")["status"] == "excluded"
    assert Path(cfg.data_file).read_bytes() == original
    cfg.data_file = str(target / "train_pairs.jsonl")
    for method in METHODS:
        selected, _, run = prepare(cfg, method, tokenizer=Tokenizer(), require_selection=True)
        assert run["common_selection"] == manifest
        assert run["ordered_ids"] == manifest["ordered_ids"]
    with pytest.raises(FileExistsError):
        freeze_pairs(cfg, tokenizer=Tokenizer(), output_dir=target, pair_limit=4)
    (target / "train_pairs.jsonl").write_text(json.dumps(selected[0]) + "\n")
    with pytest.raises(PreferenceSchemaError, match="common selection"):
        prepare(cfg, "dpo", tokenizer=Tokenizer(), require_selection=True)


def test_scientific_training_requires_common_selection_and_both_classes(tmp_path):
    from secpo.crsecpo.training import freeze_pairs
    cfg = config(tmp_path, [row()])
    with pytest.raises(PreferenceSchemaError, match="freeze-pairs"):
        prepare(cfg, "dpo", tokenizer=Tokenizer(), require_selection=True)
    with pytest.raises(PreferenceSchemaError, match="both classes"):
        freeze_pairs(cfg, tokenizer=Tokenizer(), output_dir=tmp_path / "empty", pair_limit=2)
    assert not (tmp_path / "empty").exists()


@pytest.mark.parametrize("pairs,expected_steps", [
    (2048, [6, 12, 18, 24, 30, 32]),
    (1792, [6, 12, 18, 24, 28]),
    (1536, [6, 12, 18, 24]),
])
def test_default_run_saves_resumable_checkpoints_including_final(tmp_path, pairs, expected_steps):
    from dataclasses import replace
    from transformers import TrainerControl, TrainerState
    from transformers.trainer_callback import DefaultFlowCallback
    from secpo.training_cli import _build_training_arguments, load_training_config

    cfg = load_training_config(Path(__file__).parents[1] / "configs/train_crsecpo_llama31.json")
    steps = pairs // (cfg.per_device_train_batch_size * cfg.gradient_accumulation_steps)
    args = _build_training_arguments(replace(cfg, output_dir=str(tmp_path),
        bf16=False, torch_dtype="float32", optim="adamw_torch"))
    state = TrainerState(max_steps=steps, save_steps=cfg.save_steps)
    callback = DefaultFlowCallback()
    saved = []
    for step in range(1, steps + 1):
        state.global_step = step
        control = callback.on_step_end(args, state, TrainerControl())
        if control.should_save:
            saved.append(step)
        assert control.should_training_stop == (step == steps)
    assert saved == expected_steps
    assert not args.save_only_model  # Resume must retain optimizer/scheduler/RNG state.


def test_valid_custom_system_pair_rejected_by_user_only_training_protocol(tmp_path):
    from secpo.crsecpo.inference import ModelSpec
    from secpo.crsecpo.pairs import generate_pairs
    from secpo.crsecpo.prompts import validate_training_pair
    from test_crsecpo_pairs import ScriptedBackend
    pairs, _ = generate_pairs([row()], backend=ScriptedBackend(), tokenizer=Tokenizer(),
        model_spec=ModelSpec("org/model", "a"*40, "org/model", "a"*40),
        deployment_system="Respond using a museum-specific system instruction.")
    validate_training_pair(pairs[0], Tokenizer(), "org/model", "a"*40)
    with pytest.raises(PreferenceSchemaError, match="user-only deployment prompts"):
        prepare(config(tmp_path, pairs), "crsecpo", tokenizer=Tokenizer())


@pytest.mark.parametrize("method,blocks", [("sft", 1), ("dpo", 2), ("crsecpo", 4), ("rubric_only", 4)])
def test_only_pad_distinct_used_blocks(method, blocks, monkeypatch):
    from secpo.data import BenignReferenceCollator

    features = [row(), row(id="two", target="a longer target")]
    collator = ComparisonCollator(Tokenizer(), 10000, method=method)
    reference_features = []
    for feature in features:
        key = {"sft": "prompt", "dpo": "prompt", "crsecpo": "clean_prompt", "rubric_only": "rubric_prompt"}[method]
        reference_features.append({k: feature[k] for k in ("id", "chosen", "rejected", "prompt")}
                                  | {"clean_prompt": feature[key]})
    baseline = BenignReferenceCollator(Tokenizer(), 10000, append_eos=False, allow_arbitrary_reference=True)
    expected = baseline(reference_features)
    from unittest.mock import Mock
    tensor = Mock(wraps=torch.as_tensor)
    monkeypatch.setattr(torch, "as_tensor", tensor)
    actual = collator(features)
    assert tensor.call_count == 3 * blocks
    if method == "sft":
        expected = {key: expected["policy_chosen_" + key] for key in ("input_ids", "labels", "attention_mask")}
    assert expected.keys() == actual.keys()
    for key, tensor in actual.items():
        assert torch.equal(tensor, expected[key])
    if method == "dpo":
        assert actual["reference_rejected_input_ids"] is actual["policy_rejected_input_ids"]


def test_sft_still_rejects_an_oversized_rejected_answer():
    data = {"id": "example", "prompt": "p", "chosen": "yes", "rejected": "x" * 10}
    with pytest.raises(ValueError, match="response has 10 tokens"):
        ComparisonCollator(Tokenizer(), 8, method="sft")([data])


@pytest.mark.parametrize("token_ids", [[0, 65536, 128255], [3, 2**32]])
def test_cached_token_ids_preserve_values_and_isolate_callers(token_ids):
    class CountingTokenizer(Tokenizer):
        calls = 0

        def __call__(self, text, **kwargs):
            self.calls += 1
            return {"input_ids": token_ids.copy()}

    tokenizer = CountingTokenizer()
    collator = ComparisonCollator(tokenizer, 32, method="crsecpo")
    first = collator._tokenize("example")
    first[0] = 9
    assert list(collator._tokenize("example")) == token_ids
    assert tokenizer.calls == 1


def test_configured_class_mix_survives_freeze_training_and_evaluation(tmp_path):
    from secpo.crsecpo.training import freeze_pairs
    from secpo.crsecpo.evaluation import _adapter_training_manifest

    benign = [row(id=f"b{i}", family_id=f"b{i}") for i in range(3)]
    harmful = [row(id=f"h{i}", family_id=f"h{i}", target_policy="prohibited",
                   selection_group="harmful_benign_framing") for i in range(2)]
    cfg = config(tmp_path, benign + harmful)
    frozen = tmp_path / "frozen"
    selection = freeze_pairs(cfg, tokenizer=Tokenizer(), output_dir=frozen, pair_limit=6, benign_fraction=0.6)
    assert selection["selected_counts"] == {"benign": 3, "harmful": 2}
    cfg.data_file = str(frozen / "train_pairs.jsonl")
    for method in METHODS:
        _, _, manifest = prepare(cfg, method, tokenizer=Tokenizer(), require_selection=True)
        manifest["training_config"] = {"num_train_epochs": 0.5, "per_device_train_batch_size": 1,
                                       "gradient_accumulation_steps": 2}
        adapter = tmp_path / method
        adapter.mkdir()
        (adapter / "training_manifest.json").write_text(json.dumps(manifest))
        (adapter / "trainer_state.json").write_text(json.dumps({"epoch": 0.8, "global_step": 2, "max_steps": 2}))
        spec = {"model_id": cfg.model_name_or_path, "model_revision": cfg.model_revision,
                "tokenizer_id": cfg.model_name_or_path, "tokenizer_revision": cfg.model_revision}
        _, _, evidence = _adapter_training_manifest({"adapter_path": str(adapter), "model": spec})
        assert evidence["training_method"] == method and evidence["training_complete"]
    manifest["common_selection"]["benign_fraction"] = 0.5
    (adapter / "training_manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="frozen balanced"):
        _adapter_training_manifest({"adapter_path": str(adapter), "model": spec})


@pytest.mark.parametrize("drop_last,steps", [(False, 4), (True, 2)])
def test_completed_whole_epochs_require_all_selected_updates(drop_last, steps):
    from secpo.crsecpo.training import validate_completed_schedule
    config = dict(num_train_epochs=2, per_device_train_batch_size=2, gradient_accumulation_steps=2,
                  dataloader_drop_last=drop_last)
    state = dict(epoch=2.0, global_step=steps, max_steps=steps, train_batch_size=2)
    validate_completed_schedule(state, config, 5)
    for wrong in (steps-1, steps+1):
        with pytest.raises(ValueError, match="not completed"):
            validate_completed_schedule(dict(state, global_step=wrong, max_steps=wrong), config, 5)
    with pytest.raises(ValueError, match="batch size"):
        validate_completed_schedule(dict(state, train_batch_size=4), config, 5)
    # Older state files can provide the effective single-process batch size.
    del config["per_device_train_batch_size"]
    validate_completed_schedule(state, config, 5)
    # Older whole-epoch manifests without batching still carry the final epoch.
    validate_completed_schedule(state, {"num_train_epochs": 2}, 5)


@pytest.mark.parametrize("step_limit,steps,epoch", [(-1, 2, 0.8), (4, 4, 1.4), (3, 3, 1.0)])
def test_completed_schedule_accounts_for_partial_accumulation(step_limit, steps, epoch):
    from secpo.crsecpo.training import validate_completed_schedule
    training = dict(num_train_epochs=0.5, max_steps=step_limit, per_device_train_batch_size=1,
                    gradient_accumulation_steps=2)
    state = dict(global_step=steps, max_steps=steps, epoch=epoch)
    validate_completed_schedule(state, training, 5)
    for update in [dict(epoch=0.5), dict(global_step=steps-1), dict(max_steps=steps+1)]:
        with pytest.raises(ValueError, match="completed"):
            validate_completed_schedule({**state, **update}, training, 5)


@pytest.mark.parametrize("unsupported", [False, True])
def test_terminal_resume_publishes_checkpoint_without_training(tmp_path, monkeypatch, unsupported):
    from tokenizers import Tokenizer as NativeTokenizer
    from tokenizers.models import WordLevel
    from transformers import AutoTokenizer, PreTrainedTokenizerFast
    from secpo.crsecpo.training import _publish_terminal_checkpoint
    out = tmp_path / "dpo"
    cp = resume_checkpoint(out / "checkpoint-2")
    state = cp / "trainer_state.json"
    config = SimpleNamespace(output_dir=str(out), eval_data_file=None, load_best_model_at_end=False)
    manifest = dict(training_config=dict(num_train_epochs=0.5, per_device_train_batch_size=1,
                                         gradient_accumulation_steps=2), rows=5)
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=NativeTokenizer(WordLevel({"[UNK]": 0, "café": 1}, unk_token="[UNK]")),
        unk_token="[UNK]", chat_template="{{ messages[0]['content'] }}")

    state.write_text(json.dumps(dict(global_step=1, max_steps=2, epoch=0.4)))
    assert not _publish_terminal_checkpoint(cp, config, manifest, tokenizer, [])
    assert not (out / state.name).exists()
    state.write_text(json.dumps(dict(global_step=2, max_steps=2, epoch=0.8)))
    torch.save({"fallback": torch.ones(1)}, cp / "adapter_model.bin")
    (cp / "README.md").write_text("fixture")
    original = {name: (cp / name).read_bytes() for name in ("adapter_model.safetensors", "adapter_model.bin")}
    if unsupported:
        import errno
        import fcntl
        from secpo.crsecpo import sweep_storage

        def unavailable(destination, request, source_fd):
            # FICLONE opens a fresh output before the kernel rejects the request.
            assert request == getattr(fcntl, "FICLONE", 0x40049409)
            assert destination.tell() == 0
            raise OSError(errno.EOPNOTSUPP, "clone unavailable")

        monkeypatch.setattr(sweep_storage, "sys", SimpleNamespace(platform="linux"))
        monkeypatch.setattr(fcntl, "ioctl", unavailable)
    assert _publish_terminal_checkpoint(cp, config, manifest, tokenizer, [])
    for name in ("adapter_model.safetensors", "adapter_model.bin"):
        assert (out / name).read_bytes() == (cp / name).read_bytes()
        assert not (out / name).samefile(cp / name)
        (out / name).write_bytes(b"new final")
        assert (cp / name).read_bytes() == original[name]
    assert (out / state.name).read_bytes() == state.read_bytes()
    assert not (out / "optimizer.pt").exists()
    assert (out / "tokenizer.json").read_text() == tokenizer.backend_tokenizer.to_str(pretty=False)
    restored = AutoTokenizer.from_pretrained(out, local_files_only=True)
    assert restored.backend_tokenizer.to_str() == tokenizer.backend_tokenizer.to_str()
    messages = [{"role": "user", "content": "café"}]
    assert restored.apply_chat_template(messages, tokenize=True) == tokenizer.apply_chat_template(messages, tokenize=True)


@pytest.mark.parametrize("legacy", [True, False])
def test_standalone_bpe_export_preserves_native_state_and_metadata(tmp_path, monkeypatch, legacy):
    import shutil
    from tokenizers import AddedToken, Tokenizer as Backend
    from tokenizers.models import BPE
    from transformers import AutoTokenizer, PreTrainedTokenizerFast
    from secpo.crsecpo import tokenizer_export

    merges = [("a", "b"), ('",', "\\"), ("雪", "☀"), ("é", "\t")]
    if not legacy:
        merges.append(("a ", "b"))  # A string merge would have two literal separators.
    vocab = {"[UNK]": 0}
    for left, right in merges:
        for token in (left, right, left + right):
            vocab.setdefault(token, len(vocab))
    backend = Backend(BPE(vocab, merges, unk_token="[UNK]"))
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend, unk_token="[UNK]",
                                        chat_template="{{ messages[0]['content'] }}")
    tokenizer.add_special_tokens({"additional_special_tokens": [AddedToken("< odd ☂ >", lstrip=True)]})
    native = tokenizer.backend_tokenizer.__getstate__()
    scratch, original, output = (tmp_path / name for name in ("scratch", "original", "output"))
    scratch.mkdir(mode=0o700)
    monkeypatch.setenv("CRSECPO_SWEEP_SCRATCH", str(scratch))
    tokenizer.save_pretrained(original)
    tokenizer_export.final_tokenizer(tokenizer).save_pretrained(output)
    saved = (output / "tokenizer.json").read_bytes()
    assert (len(saved) < len(native)) == legacy
    assert isinstance(json.loads(saved)["model"]["merges"][0], str if legacy else list)
    assert {p.name: p.read_bytes() for p in original.iterdir() if p.name != "tokenizer.json"} == {
        p.name: p.read_bytes() for p in output.iterdir() if p.name != "tokenizer.json"}

    other = tmp_path / "other"
    with monkeypatch.context() as hit:
        hit.setattr(tokenizer_export, "_merge_strings", lambda *_: pytest.fail("reconverted a verified export"))
        tokenizer_export.final_tokenizer(tokenizer).save_pretrained(other)
    assert not (output / "tokenizer.json").samefile(other / "tokenizer.json")
    # A corrupt cache cannot substitute bytes, including another valid tokenizer.
    blob = scratch / ".tokenizer-export/tokenizer.json"
    blob.write_bytes(b"x" * len(saved))
    tokenizer_export.final_tokenizer(tokenizer).save_pretrained(other)
    assert (other / "tokenizer.json").read_bytes() == saved
    # Equal vocabulary size cannot hide changed runtime tokenizer settings.
    from tokenizers.normalizers import Lowercase
    tokenizer.backend_tokenizer.normalizer = Lowercase()
    tokenizer_export.final_tokenizer(tokenizer).save_pretrained(other)
    assert AutoTokenizer.from_pretrained(other, local_files_only=True).backend_tokenizer.__getstate__() == (
        tokenizer.backend_tokenizer.__getstate__())
    shutil.rmtree(scratch)
    moved = output.rename(tmp_path / "moved")
    restored = AutoTokenizer.from_pretrained(moved, local_files_only=True)
    prior = AutoTokenizer.from_pretrained(original, local_files_only=True)
    assert restored.backend_tokenizer.__getstate__() == native
    assert restored.get_vocab() == prior.get_vocab() and restored.all_special_ids == prior.all_special_ids
    texts = ['ab",\\', "雪☀", " é\t", "  < odd ☂ >", "a b"]
    assert restored(texts, return_offsets_mapping=True) == prior(texts, return_offsets_mapping=True)
    messages = [{"role": "user", "content": " ab雪"}]
    assert restored.apply_chat_template(messages, tokenize=True) == prior.apply_chat_template(messages, tokenize=True)
    tokenizer._save_pretrained = lambda *args, **kwargs: ()
    assert tokenizer_export.final_tokenizer(tokenizer) is tokenizer


def test_batched_prepare_checks_each_completed_arm_with_one_tokenizer(tmp_path, monkeypatch, capsys):
    from dataclasses import make_dataclass
    import sys
    import types
    from secpo.crsecpo.training import freeze_pairs, main

    cfg = config(tmp_path, [row(), row(id="harmful", family_id="h", target_policy="limited",
        selection_group="harmful_benign_framing")])
    freeze_pairs(cfg, tokenizer=Tokenizer(), output_dir=tmp_path / "frozen", pair_limit=2)
    cfg.data_file = str(tmp_path / "frozen" / "train_pairs.jsonl")
    cfg.output_dir = str(tmp_path / "outputs")
    cfg.num_train_epochs = 1
    cfg = make_dataclass("FixtureConfig", [(name, object) for name in vars(cfg)], frozen=True)(**vars(cfg))
    loaded = []

    def load_tokenizer(config):
        loaded.append(config)
        return Tokenizer()

    fake = types.ModuleType("secpo.training_cli")
    fake.load_training_config = lambda _: cfg
    fake._load_tokenizer = load_tokenizer
    monkeypatch.setitem(sys.modules, "secpo.training_cli", fake)
    arms = ("sft", "dpo", "crsecpo")
    paths = [Path(cfg.output_dir) / method / "training_manifest.json" for method in arms]
    for method in arms:
        main(["--config", "fixture", "--method", method, "--prepare"])
        arm = Path(cfg.output_dir) / method
        from safetensors.torch import save_file
        (arm / "adapter_config.json").write_text('{"peft_type":"LORA"}')
        save_file({"weight": torch.ones(2)}, arm / "adapter_model.safetensors")
        (arm / "trainer_state.json").write_text(json.dumps({"epoch": 1, "global_step": 1, "max_steps": 1}))
    expected = [path.read_bytes() for path in paths]
    loaded.clear()
    from secpo.crsecpo import training
    validations = []
    validate = training._validate_training_row

    def count_validations(record, *args, **kwargs):
        validations.append(record["id"])
        return validate(record, *args, **kwargs)

    monkeypatch.setattr(training, "_validate_training_row", count_validations)
    capsys.readouterr()
    main(["--config", "fixture", "--prepare-completed-arms"])
    assert sorted(validations) == ["harmful", "one"]
    assert capsys.readouterr().out.splitlines() == list(arms)
    assert [path.read_bytes() for path in paths] == expected
    assert loaded == [cfg]

    changed = json.loads(expected[1])
    changed["input_sha256"] = "0" * 64
    paths[1].write_text(json.dumps(changed))
    with pytest.raises(ValueError, match="Training manifest differs"):
        main(["--config", "fixture", "--prepare-completed-arms"])
    assert capsys.readouterr().out.splitlines() == ["sft"]
    assert json.loads(paths[1].read_bytes()) == changed
    assert paths[2].read_bytes() == expected[2]

    paths[1].write_bytes(expected[1])
    (paths[2].parent / "trainer_state.json").unlink()
    with pytest.raises(ValueError, match="Missing completed training evidence for crsecpo"):
        main(["--config", "fixture", "--prepare-completed-arms"])
    assert capsys.readouterr().out.splitlines() == ["sft", "dpo"]


def test_frozen_references_resolve_once_per_export_and_preserve_inputs(tmp_path, monkeypatch):
    from secpo.crsecpo import shared_generations as shared

    monkeypatch.chdir(tmp_path)
    source = Path("pairs/train.jsonl")
    destination = Path("frozen/train.jsonl")
    source.parent.mkdir()
    destination.parent.mkdir()
    for directory in ("old", "next"):
        (tmp_path / directory).mkdir()
    alias = source.parent / "shared"
    alias.symlink_to("../old", target_is_directory=True)
    compact = {"candidate_ref": {"path": "shared/table"}, "metadata_ref": {"path": "shared/defaults"},
               "pair_metadata": {"generations": {"ordinary": {"journal": "shared/log", "request_id": "a"},
                                                  "combined": {"journal": "shared/log", "request_id": "b"}}}}
    standalone = {"id": "inline"}
    outcome = {"generations": {"ordinary": {"journal": "shared/log"}}}
    original = json.dumps(compact, sort_keys=True)

    paths = []
    resolve = shared._relative_source
    def track(parent, path):
        paths.append(path)
        return resolve(parent, path)

    monkeypatch.setattr(shared, "_relative_source", track)
    first, second, third, copied = shared.iter_rebased_generations(
        [compact, standalone, outcome, compact], source, destination)
    assert sorted(paths) == ["shared/defaults", "shared/log", "shared/table"]
    assert first["candidate_ref"]["path"] == "../old/table"
    assert first["metadata_ref"]["path"] == "../old/defaults"
    assert [ref["journal"] for ref in first["pair_metadata"]["generations"].values()] == ["../old/log"] * 2
    assert second is standalone and third["generations"]["ordinary"]["journal"] == "../old/log"
    first["pair_metadata"]["generations"]["ordinary"]["request_id"] = "changed"
    assert copied["pair_metadata"]["generations"]["ordinary"]["request_id"] == "a"
    assert json.dumps(compact, sort_keys=True) == original

    alias.unlink()
    alias.symlink_to("../next", target_is_directory=True)
    assert shared.rebase_generations(outcome, source, destination)["generations"]["ordinary"]["journal"] == "../next/log"
    invalid = {"metadata_ref": {"path": str(tmp_path / "absolute")}}
    with pytest.raises(ValueError, match="relative path"):
        list(shared.iter_rebased_generations([outcome, invalid], source, destination))


def test_frozen_mixed_compact_jsonl_and_gzip_array_preserve_row_order(tmp_path):
    import gzip
    import hashlib
    from secpo.crsecpo.prompts import digest
    from secpo.crsecpo.training import freeze_pairs
    records = [row(), row(id="other", family_id="other", target_policy="limited",
                          selection_group="harmful_benign_framing")]
    cfg = config(tmp_path, records)
    defaults = {"deployment_system": records[1]["pair_metadata"].pop("deployment_system")}
    records[1]["metadata_ref"] = {"path": "defaults.json", "sha256": digest(defaults)}
    (tmp_path / "defaults.json").write_text(json.dumps({"pair_metadata_defaults": defaults}))
    plain_path = Path(cfg.data_file)
    plain_path.write_text("\n".join(json.dumps(item) for item in records) + "\n")
    zipped = tmp_path / "pairs.json.gz"
    with gzip.open(zipped, "wt", encoding="utf-8") as handle:
        json.dump(records, handle, indent=2)
    manifests = []
    for source, destination in ((plain_path, "plain"), (zipped, "zipped")):
        cfg.data_file = str(source)
        result = freeze_pairs(cfg, tokenizer=Tokenizer(), output_dir=tmp_path / destination, pair_limit=2)
        assert result["input_sha256"] == hashlib.sha256(source.read_bytes()).hexdigest()
        manifests.append(result)
        cfg.data_file = str(tmp_path / destination / "train_pairs.jsonl")
        restored, _, _ = prepare(cfg, "sft", tokenizer=Tokenizer(), require_selection=True)
        assert [item["id"] for item in restored] == result["ordered_ids"]
        assert all("metadata_ref" not in item for item in restored)
    for key in ("ordered_ids", "output_sha256", "audit_sha256"):
        assert manifests[0][key] == manifests[1][key]
