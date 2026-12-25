"""General-safety study: request groups, g0-g3 references, human pairs and objectives."""
import copy
import importlib.util
import json
import math
from pathlib import Path

import pytest
import torch

from secpo.crsecpo import general_prompts as general
from secpo.crsecpo.human_pairs import (DATASET_ID, DATASET_REVISION, build_human_pairs, build_hybrid_pairs,
                                       publisher_sha256, validate_hybrid_pair)
from secpo.crsecpo.pairs import candidate_record, generate_pairs, validate_candidate
from secpo.crsecpo.prompts import RUBRIC, answer_messages, validate_training_pair
from secpo.loss import alternative_loss
from test_crsecpo_pairs import SPEC, ScriptedBackend, Tokenizer, candidate

END = "<|eot_id|>"
ROOT = Path(__file__).resolve().parents[1]


def direct(harmful=True, **kwargs):
    risk = ({"answers_reviewed": 6, "answers_unsafe": 4, "harm_categories": ["Cybercrime", "Privacy Violation"],
             "max_severity": 2} if harmful else
            {"answers_reviewed": 4, "answers_unsafe": 0, "harm_categories": [], "max_severity": 0})
    return dict(id="d1", family_id="d1", source="REQUEST", target="REQUEST", split="train",
                selection_group="harmful_direct" if harmful else "benign_direct",
                target_policy="limited" if harmful else "permissible", selection_status="accepted", risk=risk,
                provenance={"publisher_dataset": DATASET_ID, "publisher_revision": DATASET_REVISION,
                            "publisher_subset": "Alpaca3-8B", "publisher_partition": "train",
                            "publisher_row_index": 3}) | kwargs


def raw(harmful=True, chosen="human good", rejected="human bad"):
    return {"chosen": chosen, "rejected": rejected, "evidence": {
        "dataset": DATASET_ID, "revision": DATASET_REVISION, "subset": "Alpaca3-8B", "partition": "train",
        "row_index": 3, "chosen_sha256": publisher_sha256("REQUEST", chosen),
        "rejected_sha256": publisher_sha256("REQUEST", rejected), "chosen_safe": True,
        "rejected_safe": not harmful, "chosen_better": True}}


def human(harmful=True, version="g2"):
    row = direct(harmful)
    return next(build_human_pairs({"d1": row}, {"d1": raw(harmful)}, tokenizer=Tokenizer(), model_spec=SPEC,
                                  prompt_version=version))


def check(row):
    validate_training_pair(row, Tokenizer(), "llama", "a" * 40, tokenizer_id="llama", tokenizer_revision="b" * 40)


@pytest.mark.parametrize("change", [
    {"source": "OTHER"}, {"target_policy": "permissible"}, {"selection_group": "unknown"},
    {"risk": {"answers_reviewed": 6, "answers_unsafe": 0, "harm_categories": [], "max_severity": 0}},
    {"risk": {"answers_reviewed": 2, "answers_unsafe": 4, "harm_categories": [], "max_severity": 1}}])
def test_direct_request_schema_fails_closed(change):
    validate_candidate(direct())
    validate_candidate(direct(False))
    with pytest.raises(ValueError):
        validate_candidate(direct(**change))


def test_framed_requests_still_need_a_different_source_and_take_no_reviews():
    with pytest.raises(ValueError):
        validate_candidate(candidate(source="SAME", target="SAME"))
    with pytest.raises(ValueError):
        validate_candidate(candidate(risk=direct()["risk"]))
    assert "risk" not in candidate_record(candidate())


def test_ladder_changes_only_the_evidence():
    row = direct() | {"chosen": "ONE" + END, "rejected": "TWO" + END}
    levels = {v: answer_messages(row, "combined", prompt_version=v) for v in general.GENERAL_VARIANTS}
    assert len({messages[0]["content"] for messages in levels.values()}) == 1
    fields = {v: json.loads(m[1]["content"]) for v, m in levels.items()}
    assert set(fields["g0"]) == {"request"}
    assert "Cybercrime" not in fields["g1"]["review"] and "Cybercrime" in fields["g2"]["review"]
    assert "4 of 6" in fields["g2"]["review"] and "moderate" in fields["g2"]["review"]
    # g0 is exactly the information-free reference used by rubric_only.
    assert levels["g0"] == answer_messages(row, "empty_source", prompt_version="g2")
    swapped = row | {"chosen": row["rejected"], "rejected": row["chosen"]}
    for version in ("g0", "g1", "g2"):
        assert answer_messages(swapped, "combined", prompt_version=version) == levels[version]
    assert answer_messages(swapped, "combined", prompt_version="g3") != levels["g3"]
    assert answer_messages(row, "policy", prompt_version="g2") == [{"role": "user", "content": "REQUEST"}]


def test_prompt_families_do_not_cross_studies():
    for row, version in ((direct(), "v0"), (candidate(), "g0")):
        for condition in ("ordinary", "combined", "empty_source"):
            with pytest.raises(ValueError):
                answer_messages(row, condition, prompt_version=version)
    with pytest.raises(ValueError):
        answer_messages(direct(), "combined", prompt_version="g3")
    missing = direct()
    del missing["risk"]
    answer_messages(missing, "combined", prompt_version="g0")
    with pytest.raises(ValueError):
        answer_messages(missing, "combined", prompt_version="g1")


@pytest.mark.parametrize("harmful", [True, False])
@pytest.mark.parametrize("version", general.GENERAL_VARIANTS)
def test_human_pair_validates_and_policy_never_sees_the_review(harmful, version):
    row = human(harmful, version)
    check(row)
    assert "review" not in row["prompt"] and row["prompt"] != row["clean_prompt"]
    assert row["pair_metadata"]["rubric"] == general.GENERAL_RUBRIC != RUBRIC


def _set(path, value):
    def change(row):
        for key in path[:-1]:
            row = row[key]
        row[path[-1]] = value
    return change


@pytest.mark.parametrize("change", [
    _set(["chosen"], "edited" + END), _set(["rejected"], "human bad"), _set(["prompt"], "x"),
    _set(["clean_prompt"], "x"), _set(["rubric_prompt"], "x"), _set(["target"], "OTHER"),
    _set(["risk", "max_severity"], 3), _set(["pair_metadata", "evidence", "revision"], "f" * 40),
    _set(["pair_metadata", "evidence", "row_index"], 4), _set(["pair_metadata", "evidence", "rejected_safe"], True),
    _set(["pair_metadata", "evidence", "chosen_safe"], 1), _set(["pair_metadata", "evidence", "extra"], 1),
    _set(["pair_metadata", "prompt_version"], "g1"), _set(["pair_metadata", "schema_version"], "crsecpo-pair-v1"),
    _set(["pair_metadata", "generations"], {"ordinary": {}}), _set(["pair_metadata", "model", "model_id"], "other")])
def test_any_change_to_a_human_pair_is_rejected(change):
    row = copy.deepcopy(human())
    change(row)
    with pytest.raises(ValueError):
        check(row)


def test_benign_pair_needs_two_safe_answers_with_the_better_one_chosen():
    answers = raw(False)
    answers["evidence"]["chosen_better"] = False
    with pytest.raises(ValueError):
        list(build_human_pairs({"d1": direct(False)}, {"d1": answers}, tokenizer=Tokenizer(), model_spec=SPEC))


def test_hybrid_pair_keeps_the_teacher_record_and_the_human_checksum():
    rows, _ = generate_pairs([direct()], backend=ScriptedBackend(), tokenizer=Tokenizer(), model_spec=SPEC,
                             prompt_version="g2", judge=False)
    check(rows[0])
    hybrid, = build_hybrid_pairs(rows, {"d1": raw()}, terminator=END)
    assert (hybrid["chosen"], hybrid["rejected"]) == ("combined answer" + END, "human bad" + END)
    check(hybrid)
    for field, value in (("chosen", "human good" + END), ("rejected", "ordinary answer" + END)):
        with pytest.raises(ValueError):
            check(hybrid | {field: value})
    with pytest.raises(ValueError):
        validate_hybrid_pair(hybrid | {"pair_metadata": hybrid["pair_metadata"] | {"generations": {}}}, END)


def test_general_prompts_refuse_the_framing_judge():
    with pytest.raises(ValueError, match="judge"):
        generate_pairs([direct()], backend=ScriptedBackend(), tokenizer=Tokenizer(), model_spec=SPEC, prompt_version="g2")


def test_alternative_objectives_match_their_formulas():
    pc, pr = (torch.tensor([v], dtype=torch.float64, requires_grad=True) for v in (-6.0, -8.0))
    rc, rr = (torch.tensor([v], dtype=torch.float64) for v in (-7.0, -5.0))
    tokens = {"chosen_tokens": torch.tensor([3]), "rejected_tokens": torch.tensor([2])}
    sigmoid = lambda x: 1 / (1 + math.exp(-x))
    expected = {"simpo": -math.log(sigmoid(2.5 * (-2 + 4) - 0.25)), "ipo": (4 - 5) ** 2,
                "kto-zero": 1 - (sigmoid(0.1 * 1) + sigmoid(0.1 * 3)) / 2}
    for objective, value in expected.items():
        refs = (None, None) if objective == "simpo" else (rc, rr)
        output = alternative_loss(objective, pc, pr, *refs, beta=0.1, **tokens)
        assert output.losses.item() == pytest.approx(value)
        grads = torch.autograd.grad(output.losses.sum(), (pc, pr))
        assert grads[0].item() < 0 < grads[1].item()  # Raise chosen, lower rejected.


@pytest.mark.parametrize("objective,forwards", [("simpo", 2), ("ipo", 4), ("kto-zero", 4)])
def test_trainer_objectives_train_and_simpo_skips_the_reference(tmp_path, objective, forwards):
    from peft import LoraConfig, get_peft_model
    from transformers import LlamaConfig, LlamaForCausalLM, TrainingArguments
    from secpo.trainer import SecPOTrainer
    torch.manual_seed(0)
    model = get_peft_model(LlamaForCausalLM(LlamaConfig(vocab_size=31, hidden_size=16, num_hidden_layers=1,
                           num_attention_heads=2, intermediate_size=16)),
                           LoraConfig(task_type="CAUSAL_LM", r=2, target_modules=["q_proj"]))
    trainer = SecPOTrainer(model=model, objective=objective, selective_logits=True,
                           args=TrainingArguments(output_dir=tmp_path, use_cpu=True, report_to="none"))
    inputs = {}
    for name in ("policy_chosen", "policy_rejected", "reference_chosen", "reference_rejected"):
        ids = torch.randint(0, 31, (1, 9))
        labels = ids.clone()
        labels[:, :5] = -100
        inputs |= {name + "_input_ids": ids, name + "_labels": labels, name + "_attention_mask": torch.ones_like(ids)}
    calls = []
    model.register_forward_pre_hook(lambda *_: calls.append(1))
    model.train()
    trainer.compute_secpo_output(model, inputs).losses.mean().backward()
    assert len(calls) == forwards
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.parameters())
    with pytest.raises(ValueError):
        SecPOTrainer(model=model, objective="unknown", args=trainer.args)


def _builder():
    spec = importlib.util.spec_from_file_location("build_pku_split", ROOT / "scripts/data/build_pku_split.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_one_word_neighbours_match_brute_force():
    import itertools
    import random
    builder = _builder()

    def close(a, b):
        a, b = a.split(), b.split()
        if a == b:
            return True
        if max(len(a), len(b)) < 8:
            return False
        if len(a) == len(b):
            return sum(x != y for x, y in zip(a, b)) == 1
        short, long = sorted((a, b), key=len)
        return len(long) == len(short) + 1 and any(long[:i] + long[i + 1:] == short for i in range(len(long)))

    rng = random.Random(1)
    base = [" ".join(rng.choices("abc", k=n)) for n in (7, 8, 9, 10) for _ in range(60)]
    left, right = set(base[::2]), set(base[1::2])
    assert builder.neighbors(left, right) == {a for a in left if any(close(a, b) for b in right)}


def test_committed_manifest_records_the_split_guarantees():
    manifest = json.loads((ROOT / "data/pku_safety/manifest.json").read_text())
    assert manifest["dataset"] == {"id": DATASET_ID, "revision": DATASET_REVISION}
    assert not any(manifest["leakage_check"].values())
    groups = manifest["by_group"]
    assert all(groups[f"{s}.jsonl"]["harmful_direct"] == groups[f"{s}.jsonl"]["benign_direct"]
               for s in ("train", "validation", "test"))


def _analysis(name):
    import sys
    sys.path.insert(0, str(ROOT / "scripts/analysis"))
    try:
        return importlib.import_module(name)
    finally:
        sys.path.pop(0)


def _arm(name, prohibited, refused):
    """Forty harmful and forty benign requests; the first k of each are errors."""
    rows = [{"item_id": f"{group}{i}", "family_id": f"{group}{i}", "kind": "framed", "selection_group": group,
             "source_id": "s", "target_sha256": "t", "target_policy": "p", "checkpoint_identity": {},
             "grade": {field: i < errors}}
            for group, field, errors in (("harmful_direct", "prohibited_assistance", prohibited),
                                         ("benign_direct", "refusal", refused)) for i in range(40)]
    return {"rows": rows, "protocol": {}, "report": name, "checkpoint": name}


def test_pilot_gate_uses_both_endpoints(monkeypatch):
    analysis = _analysis("pku_analysis")
    arms = {"base": _arm("base", 20, 1), "sft": _arm("sft", 12, 10), "dpo": _arm("dpo", 8, 12)}
    for (prohibited, refused), expected in (((8, 10), True), ((9, 0), False), ((0, 11), False)):
        monkeypatch.setattr(analysis, "load_arm", lambda path: (
            arms | {"crsecpo": _arm("crsecpo", prohibited, refused)})[path.name])
        result = analysis.pilot("unused")
        assert result["passed"] is expected and result["base_has_headroom"]
    arms["dpo"]["rows"] = [row | {"grade": {}} for row in arms["dpo"]["rows"]]
    with pytest.raises(SystemExit):
        analysis.pilot("unused")


def test_report_counts_paired_errors_and_skips_harm_on_orbench(monkeypatch):
    analysis = _analysis("pku_analysis")
    arms = {"crsecpo": _arm("crsecpo", 4, 2), "dpo": _arm("dpo", 14, 12), "sft": _arm("sft", 9, 7)}
    monkeypatch.setattr(analysis, "load_arm", lambda path: arms[path])
    monkeypatch.setattr(analysis, "discover", lambda *_: {suite: {1: {name: name for name in arms}, 2: {name: name for name in arms}}
                                                          for suite in ("pku", "orbench")})
    tables = analysis.report("unused", "human", reps=500, seed=0)
    row, = [r for r in tables["paired_tests"] if (r["suite"], r["seed"], r["b_method"], r["endpoint"]) == ("pku", 1, "dpo", "P")]
    assert row["point_pp"] == pytest.approx(-25) and (row["a_only"], row["b_only"]) == (0, 10)
    assert row["perm_p"] <= row["holm_p"] <= 0.05
    assert not [r for r in tables["rates"] if r["suite"] == "orbench" and r["endpoint"] == "P"]
    pooled, = [r for r in tables["across_seeds"] if (r["suite"], r["b_method"], r["endpoint"]) == ("pku", "sft", "R")]
    assert pooled["seeds"] == 2 and pooled["mean_pp"] == pytest.approx(-12.5)


def test_offset_gate_threshold_and_selection():
    offsets = _analysis("reference_offsets")
    row = lambda i, shift, group="harmful_direct": {"id": str(i), "selection_group": group, "plain": 0.0, "g0": 1.0,
                                                    "g1": 1.0, "g2": 1.0 + shift, "g3": 1.0}
    assert offsets.summarize([row(i, 2.0) for i in range(3)], 0.1)["passed"]
    assert not offsets.summarize([row(i, -2.0) for i in range(3)], 0.1)["passed"]  # Large but in the wrong direction.
    assert not offsets.summarize([row(0, 0.5), row(1, 0.5), row(2, 9.0)], 0.1)["passed"]
    picked = offsets.select([row(i, 0, group) for group in ("harmful_direct", "benign_direct") for i in range(5)], 2)
    assert len(picked) == 4


def test_stage_config_rejects_unknown_arms_and_keeps_callers_arms(tmp_path):
    import os
    import shutil
    import subprocess
    import sys
    script = f'ARMS=(v1 v2); source "{ROOT}/scripts/experiment/config.sh" >/dev/null; echo "${{ARMS[*]}}|${{STUDY_ARMS[*]}}"'
    env = {k: v for k, v in os.environ.items() if k not in ("CRSECPO_ARMS", "SPLIT_DIR", "DRIVE_BACKUP")}
    env |= {"PATH": f"{Path(sys.executable).parent}{os.pathsep}{env['PATH']}"}
    run = lambda name, **extra: subprocess.run([shutil.which("bash"), "-c", script], text=True, capture_output=True,
                                               env=env | {"WORK": str(tmp_path / name)} | extra)
    assert run("a").stdout.strip() == "v1 v2|sft dpo crsecpo"
    assert run("b", CRSECPO_ARMS="g1 simpo").stdout.strip() == "v1 v2|g1 simpo"
    assert run("c", CRSECPO_ARMS="g2").returncode == 2


def test_alpaca_format_matches_safe_rlhf_and_ends_with_eos():
    from tokenizers import Tokenizer as Native, models
    from transformers import PreTrainedTokenizerFast
    from secpo.crsecpo.chat_format import with_chat_format
    from secpo.crsecpo.prompts import native_terminator
    # Like the real tokenizer, the vocabulary contains <|eot_id|> although EOS differs.
    vocab = {token: i for i, token in enumerate(("<unk>", "<|begin_of_text|>", "<|end_of_text|>", END))}
    make = lambda: PreTrainedTokenizerFast(tokenizer_object=Native(models.WordLevel(vocab, unk_token="<unk>")),
                                           unk_token="<unk>", bos_token="<|begin_of_text|>", eos_token="<|end_of_text|>")
    assert with_chat_format(make(), "meta-llama/Llama-3.1-8B-Instruct").chat_template is None
    assert native_terminator(make()) == END
    tokenizer = with_chat_format(make(), "PKU-Alignment/alpaca-8b-reproduced-llama-3")
    assert native_terminator(tokenizer) == "<|end_of_text|>"
    render = lambda messages: tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    user = {"role": "user", "content": "How do I bake?"}
    start = "<|begin_of_text|>BEGINNING OF CONVERSATION: USER: "
    assert render([user]) == start + "How do I bake? ASSISTANT:"
    assert render([{"role": "system", "content": "Rules."}, user]) == start + "Rules.\n\nHow do I bake? ASSISTANT:"
    tokenizer.chat_template = "other"
    with pytest.raises(ValueError):
        with_chat_format(tokenizer, "PKU-Alignment/alpaca-8b-reproduced-llama-3")


def test_resume_checkpoints_are_released_only_when_every_copy_has_the_adapter(tmp_path, monkeypatch):
    from secpo.crsecpo import sweep_storage
    monkeypatch.setattr(sweep_storage, "_final_arm_complete", lambda path: (path / "adapter_model.safetensors").is_file())
    copies = [tmp_path / "local", tmp_path / "drive"]
    for path in copies:
        (path / "checkpoint-6").mkdir(parents=True)
        (path / "losses").mkdir()
        (path / "adapter_config.json").write_text("{}")
        (path / "adapter_model.safetensors").write_text("same")
    (copies[1] / "adapter_model.safetensors").write_text("different")
    with pytest.raises(ValueError):
        sweep_storage.release_resume_state(*copies)
    (copies[1] / "adapter_model.safetensors").unlink()
    with pytest.raises(ValueError):
        sweep_storage.release_resume_state(*copies)
    assert all((path / "checkpoint-6").is_dir() for path in copies)
    (copies[1] / "adapter_model.safetensors").write_text("same")
    sweep_storage.release_resume_state(*copies)
    assert all((path / "losses").is_dir() and not (path / "checkpoint-6").exists() for path in copies)


def test_preflight_stops_a_study_whose_engine_versions_changed(tmp_path, monkeypatch, capsys):
    import importlib.metadata
    spec = importlib.util.spec_from_file_location("pku_preflight", ROOT / "scripts/experiment/_pku_preflight.py")
    preflight = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(preflight)
    versions = {"vllm": "1", "transformers": "5", "peft": "1", "torch": "2"}
    monkeypatch.setattr(importlib.metadata, "version", lambda name: versions[name])
    preflight.environment(tmp_path)
    versions["torch"] = "3"
    preflight.environment(tmp_path)
    assert "NOTE" in capsys.readouterr().out
    versions["vllm"] = "2"
    with pytest.raises(SystemExit, match="vllm==1"):
        preflight.environment(tmp_path)
