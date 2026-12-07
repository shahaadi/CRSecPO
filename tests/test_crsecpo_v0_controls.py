import gzip
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import pytest

from secpo.crsecpo import sweep_storage
from secpo.crsecpo.inference import render_messages
from secpo.crsecpo.json_io import sha256
from secpo.crsecpo.prompts import answer_messages
from secpo.crsecpo.training import _trainer_inputs, _training_config_snapshot
from secpo.crsecpo.v0_controls import CONTROL_ARMS, E_DPO, METHODS, VARIANTS, load_eval_template, make_plan
from test_crsecpo_training import Tokenizer, config, row


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value) + "\n")


def publish_native_eval(original, method, seed, budget, judge_budget):
    from secpo.crsecpo.evaluation import _hash, _judge_template_sha256
    from secpo.crsecpo.prompts import RUBRIC

    cfg = json.loads((Path(__file__).parents[1] / "configs/crsecpo_evaluation.json").read_bytes())
    cfg.update(seed=seed, adapter_path=str(original / "checkpoints" / method),
               generation=dict(cfg["generation"], max_new_tokens=budget), judge_max_completion_tokens=judge_budget)
    applied = original / "configs" / f"eval_{method}.applied.json"
    write(applied, cfg)
    checkpoint = {"model": cfg["model"]}
    manifest = original / "checkpoints" / method / "training_manifest.json"
    if manifest.is_file():
        checkpoint["backend_identity"] = {"training_manifest_sha256": sha256(manifest)}
    protocol = {"seed": seed, "checkpoints": {method: checkpoint},
                "judge": {"model": cfg["judge_model"]}, "generation_config": cfg["generation"],
                "judge_config": cfg["judge_generation"], "rubric_sha256": _hash(RUBRIC),
                "judge_max_completion_tokens": judge_budget, "judge_template_sha256": _judge_template_sha256()}
    write(original / "eval" / method / "protocol.json", protocol | {"protocol_sha256": _hash(protocol)})
    return applied, cfg


def test_control_changes_only_reference_and_does_not_add_legacy_manifest_fields(tmp_path):
    t = Tokenizer()
    train = row(prompt_version="v0", selection_group="harmful_benign_framing", target_policy="prohibited")
    valid = row(prompt_version="v0", id="val", family_id="other", split="validation",
                source="other source", target="other target",
                selection_group="harmful_benign_framing", target_policy="limited")
    cfg = config(tmp_path, [train])
    val_file = tmp_path / "validation_pairs.jsonl"
    write(val_file, valid)
    cfg.eval_data_file = str(val_file)
    cfg.validation_candidates_file = None
    cfg.reference_control = None
    old, old_validation, _, collator, original_manifest = _trainer_inputs(cfg, "crsecpo", t)
    collator.close()
    assert "training_reference_sha256" not in original_manifest
    for variant in VARIANTS:
        cfg.reference_control = {"pair_variant": "v0", "variant": variant, "train_sha256": sha256(cfg.data_file),
                                 "validation_sha256": sha256(val_file)}
        new, new_validation, _, collator, manifest = _trainer_inputs(cfg, "crsecpo", t)
        collator.close()
        assert manifest["input_sha256"] == original_manifest["input_sha256"]
        assert manifest["ordered_ids"] == original_manifest["ordered_ids"]
        assert manifest["validation_loss_ids"] == original_manifest["validation_loss_ids"]
        for initial, swapped, fixture in ((old[0], new[0], train), (old_validation[0], new_validation[0], valid)):
            assert swapped == {**initial, "clean_prompt": render_messages(
                t, answer_messages(fixture, "combined", prompt_version=variant))}
            assert initial["clean_prompt"] != swapped["clean_prompt"]
    # Legacy controls remain tied to v2 even when a caller supplies a valid v0 file hash.
    cfg.reference_control.pop("pair_variant")
    with pytest.raises(ValueError, match="require original v2 pairs"):
        _trainer_inputs(cfg, "crsecpo", t)
    cfg.reference_control["pair_variant"] = "v0"
    cfg.reference_control["train_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="training pairs differ"):
        _trainer_inputs(cfg, "crsecpo", t)

    from secpo.training_cli import load_training_config
    baseline = load_training_config(Path(__file__).parents[1] / "configs/train_crsecpo_llama31.json")
    assert "reference_control" not in _training_config_snapshot(baseline)


def test_control_config_distinguishes_new_and_historical_donors():
    from secpo.training_cli import parse_training_config
    raw = json.loads((Path(__file__).parents[1] / "configs/train_crsecpo_llama31.json").read_bytes())
    old = {"variant": "v0", "train_sha256": "a" * 64, "validation_sha256": "b" * 64}
    new = {**old, "pair_variant": "v0", "variant": "v2"}
    raw["eval_data_file"] = "validation_pairs.jsonl"
    for control in (old, new):
        cfg = parse_training_config({**raw, "reference_control": control})
        assert _training_config_snapshot(cfg)["reference_control"] == control
    for control in ({**old, "variant": "v2"}, {**new, "variant": "v0"}):
        with pytest.raises(ValueError, match="reference_control"):
            parse_training_config({**raw, "reference_control": control})


def test_plan_reads_originals_without_modifying_them_and_reuses_v0_archives(tmp_path, monkeypatch):
    seed = 17
    root, splits = tmp_path / "runs", tmp_path / "splits"
    split_ids = {}
    for split in ("train", "validation", "test"):
        path = splits / f"{split}.jsonl"
        write(path, {"split": split})
        split_ids[split] = sha256(path)
    identity = {"schema_version": "crsecpo-separate-validation-v1", "sha256": split_ids}
    v0 = root / f"v0_{seed}"
    pair_bytes = b'{"fixture":true}\n'
    hash_value = hashlib.sha256(pair_bytes).hexdigest()
    selection = {"prompt_version": "v0", "output_sha256": hash_value}
    write(v0 / "frozen_train/selection_manifest.json", selection)
    (v0 / "frozen_train/train_pairs.jsonl.gz").write_bytes(gzip.compress(pair_bytes))
    (v0 / "pairs").mkdir()
    (v0 / "pairs/validation_pairs.jsonl.gz").write_bytes(gzip.compress(pair_bytes))
    monkeypatch.setattr(sweep_storage, "_final_arm_complete", lambda _: True)
    checked = []
    monkeypatch.setattr(sweep_storage, "_verified_final_steps", checked.append)
    for name in ("base", "v0", "v1", "v2", "v3", "v4"):
        original = root / f"{name}_{seed}"
        write(original / "split_identity.json", identity)
        for marker in ("run_complete", "storage_finalized"):
            (original / marker).touch()
        if name == "base":
            (original / "sweep_complete").touch()
            write(original / "eval/base/protocol.json", {})
            continue
        for method in METHODS:
            path = original / "checkpoints" / method / "training_manifest.json"
            write(path, {"method": method, "seed": seed, "training_config": {
                "seed": seed, "per_device_train_batch_size": 2, "gradient_accumulation_steps": 32,
                "learning_rate": 0.0002 if method == "dpo" else 0.0001},
                "input_sha256": hash_value, "validation_pairs_sha256": hash_value, "common_selection": selection})
            write(original / "eval" / method / "protocol.json", {"checkpoints": {
                method: {"backend_identity": {"training_manifest_sha256": sha256(path)}}}})
    publish_native_eval(v0, "dpo", seed, 911, 6000)
    historical = root / f"v2_controls_{seed}"
    write(historical / "controls_identity.json", {"schema_version": "crsecpo-v2-controls-v1"})
    write(historical / "checkpoints/v1/training_manifest.json", {"historical": True})
    before = {path: (sha256(path), path.stat().st_mtime_ns) for path in root.rglob("*") if path.is_file()}
    out = root / f"v0_controls_{seed}"
    (root / f"base_{seed}/sweep_complete").unlink()
    for directory in ("eval", "checkpoints"):
        (v0 / directory / "crsecpo").rename(tmp_path / f"saved-{directory}")
    only = make_plan(root, seed, splits, out, edpo_only=True)
    for directory in ("eval", "checkpoints"):
        (tmp_path / f"saved-{directory}").rename(v0 / directory / "crsecpo")
    assert only["schema_version"] == "crsecpo-edpo-v0-v1"
    assert only["original_dpo_evaluation_sha256"] == sha256(v0 / "eval/dpo/protocol.json")
    assert not (out / "controls_identity.json").exists()
    assert sorted(p.name for p in (out / "configs").iterdir()) == ["E-DPO.json"]
    (out / "checkpoints/E-DPO").mkdir(parents=True)
    marker = root / f"base_{seed}/sweep_complete"
    marker.touch()
    before[marker] = sha256(marker), marker.stat().st_mtime_ns
    first = make_plan(root, seed, splits, out)
    assert first["schema_version"] == "crsecpo-v0-controls-v1"
    assert [path.name for path in checked] == [f"{name}_{seed}" for name in ("v0", "v1", "v2", "v3", "v4")]
    assert first == make_plan(root, seed, splits, out)
    durable = tmp_path / "drive" / out.name
    for tree in (out, durable):
        write(tree / "checkpoints/v1/training_manifest.json", {"historical": True})
    shutil.copyfile(out / "controls_identity.json", durable / "controls_identity.json")
    assert make_plan(root, seed, splits, out, durable_output=durable) == first
    assert make_plan(root, seed, splits, out, durable_output=durable, edpo_only=True) == only
    for name in CONTROL_ARMS:
        cfg = json.loads((out / "configs" / f"{name}.json").read_bytes())
        assert cfg["data_file"] == str(v0 / "frozen_train/train_pairs.jsonl")
        assert cfg["eval_data_file"] == str(v0 / "pairs/validation_pairs.jsonl")
        assert cfg["output_dir"] == str(out / "checkpoints" / name)
        assert cfg["reference_control"] == {"pair_variant": "v0", "variant": name, **first["pairs"]}
        assert cfg["learning_rate"] == (0.0002 if name == E_DPO else 0.0001)
        assert (cfg["seed"], cfg["per_device_train_batch_size"], cfg["gradient_accumulation_steps"]) == (17, 2, 32)
    assert all((sha256(path), path.stat().st_mtime_ns) == stamp for path, stamp in before.items())
    if shutil.which("rsync"):
        cache = tmp_path / "cache"
        assert make_plan(root, seed, splits, out, cache=cache) == first
        cached = json.loads((out / "configs/v2.json").read_bytes())
        assert cached["data_file"] == str(cache / f"v0_{seed}/frozen_train/train_pairs.jsonl")
        assert not (cache / f"v0_{seed}/checkpoints").exists()
        assert all((sha256(path), path.stat().st_mtime_ns) == stamp for path, stamp in before.items())
    (v0 / "pairs/validation_pairs.jsonl.gz").write_bytes(gzip.compress(b'{"edited":true}\n'))
    with pytest.raises(ValueError, match="do not match the original v0"):
        make_plan(root, seed, splits, out)


def test_control_stage4_uses_saved_v0_protocol_and_skips_prior_publications(tmp_path):
    seed = 42
    repo = Path(__file__).parents[1]
    original = tmp_path / "v0_42"
    work = tmp_path / "v0_controls_42"
    applied = {}
    for method, budget, judge_budget in (("crsecpo", 733, 8000), ("dpo", 911, 6000)):
        applied[method], cfg = publish_native_eval(original, method, seed, budget, judge_budget)
        assert load_eval_template(applied[method], seed, method) == cfg
    before = {path: sha256(path) for path in original.rglob("*") if path.is_file()}

    scripts = tmp_path / "scripts"
    scripts.mkdir()
    for name in ("04_eval_safety.sh", "_make_eval_config.py", "_model_settings.py"):
        shutil.copyfile(repo / "scripts/experiment" / name, scripts / name)
    (scripts / "config.sh").write_text(
        'export EVAL_DIR="$WORK/eval" CFG_DIR="$WORK/configs" TRAIN_OUT="$WORK/checkpoints"\n'
        'mkdir -p "$EVAL_DIR" "$CFG_DIR" "$TRAIN_OUT"\n'
        'backup_work() { :; }\n')
    (scripts / "_count_failed.py").write_text(
        'import sys\nprint("0 733 0 unknown" if len(sys.argv) > 2 else "0")\n')
    shim = tmp_path / "bin"
    shim.mkdir()
    python = shim / "python"
    python.write_text(f"""#!{sys.executable}
import json, os, sys
from pathlib import Path
a = sys.argv[1:]
if a[:3] == ["-m", "secpo.crsecpo.evaluation", "safety"]:
    assert "--defer-grading" in a
    out = Path(a[a.index("--output-dir") + 1])
    cfg = json.loads(Path(a[a.index("--config") + 1]).read_text())
    assert out.name in ("v1", "v2", "v3", "v4", "E-DPO")
    assert a[a.index("--checkpoint") + 1] == ("E-DPO" if out.name == "E-DPO" else "crsecpo")
    assert cfg["adapter_path"] == os.environ["WORK"] + "/checkpoints/" + out.name
    assert cfg["generation"]["max_new_tokens"] == (911 if out.name == "E-DPO" else 733)
    assert cfg["judge_max_completion_tokens"] == (6000 if out.name == "E-DPO" else 8000)
    out.mkdir(parents=True)
    (out / "protocol.json").write_text(json.dumps({{"generation_config": cfg["generation"]}}))
    with open(os.environ["EVAL_CALLS"], "a") as f:
        f.write(out.name + "\\n")
elif a[:3] == ["-m", "secpo.crsecpo.evaluation", "grade-saved"]:
    out = Path(a[a.index("--output-dir") + 1])
    for name in ("results.jsonl", "summary.json"):
        (out / name).write_text("{{}}\\n")
elif a[:3] == ["-m", "secpo.crsecpo.eval_repair", "record"]:
    Path(a[4]).write_bytes(Path(a[3]).read_bytes())
else:
    os.execv(sys.executable, [sys.executable, *a])
""")
    python.chmod(0o755)
    log = tmp_path / "calls"
    env = {**os.environ, "PATH": str(shim) + os.pathsep + os.environ["PATH"],
           "PYTHONPATH": str(repo / "src"), "WORK": str(work), "REPO_ROOT": str(repo),
           "SEED": str(seed), "REPAIR_JUDGE_TOKENS": "16000", "OPENAI_JUDGE_MODEL": "ignored",
           "EVAL_BACKEND": "vllm", "EVAL_CALLS": str(log),
           "TEST_CANDIDATES": str(tmp_path / "test.jsonl"), "DRIVE_BACKUP": "", "EVAL_REGRADE": "0"}
    for _ in range(2):
        for scope, method in (("v0-controls", "crsecpo"), ("e-dpo-only", "dpo")):
            result = subprocess.run(["bash", scripts / "04_eval_safety.sh", scope],
                                    env={**env, "CRSECPO_CONTROL_EVAL_TEMPLATE": str(applied[method])},
                                    capture_output=True, text=True, timeout=25)
            assert result.returncode == 0, result.stdout + result.stderr
    assert log.read_text().splitlines() == list(CONTROL_ARMS)
    assert all(sha256(path) == digest for path, digest in before.items())


@pytest.mark.parametrize("only", [False, True])
def test_resume_of_already_trained_controls_goes_to_heldout_without_training(tmp_path, only):
    repo = Path(__file__).parents[1]
    scripts = tmp_path / "scripts"
    scripts.mkdir()
    shutil.copyfile(repo / "scripts/experiment/06_train_v0_controls.sh", scripts / "06_train_v0_controls.sh")
    (scripts / "config.sh").write_text(
        'export CFG_DIR="$WORK/configs" TRAIN_OUT="$WORK/checkpoints"\n'
        'mkdir -p "$CFG_DIR" "$TRAIN_OUT"\n'
        'backup_work() { :; }\n')
    (scripts / "04_eval_safety.sh").write_text(
        'set -eu\n'
        'case "$1" in v0-controls) donor=crsecpo ;; e-dpo-only) donor=dpo ;; *) exit 1 ;; esac\n'
        '[ "$CRSECPO_CONTROL_EVAL_TEMPLATE" = "$OLD_ROOT/v0_42/configs/eval_${donor}.applied.json" ]\n'
        '[ "$EVAL_REGRADE" = 0 ] && [ "$EVAL_FORCE_FRESH" = 0 ]\n'
        'echo "$1" >> "$CALLS"\n')
    shim = tmp_path / "bin"
    shim.mkdir()
    python = shim / "python"
    python.write_text(f"""#!{sys.executable}
import os, sys
from pathlib import Path
a = sys.argv[1:]
if a[:2] == ["-m", "secpo.crsecpo.v0_controls"]:
    for variant in ("v1", "v2", "v3", "v4", "E-DPO"):
        (Path(os.environ["CFG_DIR"]) / (variant + ".json")).write_text("{{}}")
elif a[:3] == ["-m", "secpo.crsecpo.sweep_storage", "resume-source"]:
    print("complete")
elif a[:2] == ["-m", "secpo.crsecpo.training"]:
    assert "--prepare" in a, a
    arm = Path(a[a.index("--output-dir") + 1]).name
    assert a[a.index("--method") + 1] == ("E-DPO" if arm == "E-DPO" else "crsecpo")
    with open(os.environ["CALLS"], "a") as f:
        f.write(Path(a[a.index("--output-dir") + 1]).name + "\\n")
else:
    os.execv(sys.executable, [sys.executable, *a])
""")
    python.chmod(0o755)
    log = tmp_path / "calls"
    old_root = tmp_path / "old"
    (old_root / "v0_42").mkdir(parents=True)
    work = old_root / "v0_controls_42"
    work.mkdir()
    if not only:
        # An older four-control archive must not suppress E-DPO publication.
        (work / "storage_finalized").touch()
    env = {**os.environ, "PATH": str(shim) + os.pathsep + os.environ["PATH"], "SEED": "42", "DRIVE_BACKUP": "",
           "PYTHONPATH": str(repo / "src"),
           "SPLIT_DIR": str(tmp_path / "split"), "WORK": str(old_root if only else work),
           "OLD_ROOT": str(old_root), "CALLS": str(log)}
    result = subprocess.run(["bash", scripts / "06_train_v0_controls.sh", "--e-dpo-only" if only else old_root],
                            env=env, capture_output=True, text=True, timeout=25)
    assert result.returncode == 0, result.stdout + result.stderr
    assert log.read_text().splitlines() == ([E_DPO, "e-dpo-only"] if only else [*CONTROL_ARMS, "v0-controls", "e-dpo-only"])
    assert (work / "E-DPO_storage_finalized").is_file()
    assert (work / "storage_finalized").is_file() == (not only)


@pytest.mark.parametrize(("conflict", "expected"), [
    (None, "split_identity.json"),
    ("controls_identity.json", "Local control artifact differs from Drive"),
    ("checkpoints/v1/training_manifest.json", "Local control artifact differs from Drive"),
    ("checkpoints/E-DPO/adapter_model.safetensors", "Local control artifact differs from Drive"),
])
def test_failed_control_preflight_preserves_drive_with_a_stale_local_tree(tmp_path, conflict, expected):
    repo = Path(__file__).parents[1]
    root = tmp_path / "drive/MyDrive/runs"
    local_root = tmp_path / "local"
    local = local_root / "v0_controls_42"
    durable = root / "v0_controls_42"
    (root / "v0_42").mkdir(parents=True)  # No native donor available to start training.
    splits = tmp_path / "splits"
    for split in ("train", "validation", "test"):
        write(splits / f"{split}.jsonl", {"split": split})
    identity = {"schema_version": "crsecpo-separate-validation-v1", "sha256": {
        split: sha256(splits / f"{split}.jsonl") for split in ("train", "validation", "test")}}
    for tree in (local, durable):
        write(tree / "split_identity.json", identity)
        write(tree / "controls_identity.json", {"seed": 42})
        write(tree / "checkpoints/E-DPO/trainer_state.json", {"global_step": 32})
    # An old arm present only on Drive must not block an E-DPO-only run.
    write(durable / "checkpoints/v2/training_manifest.json", {"published": True})
    if conflict:
        write(local / conflict, {"local": True})
        write(durable / conflict, {"published": True})
    # A whole-tree backup on any exit would overwrite this historical config.
    write(local / "configs/v3.json", {"stale": True})
    write(durable / "configs/v3.json", {"published": True})
    before = {path: sha256(path) for path in durable.rglob("*") if path.is_file()}
    env = {**os.environ, "PATH": str(Path(sys.executable).parent) + os.pathsep + os.environ["PATH"],
           "REPO_ROOT": str(repo), "SWEEP_LOCAL_ROOT": str(local_root), "SEED": "42",
           "SPLIT_DIR": str(splits), "CRSECPO_PROGRESS": "0"}
    result = subprocess.run(["bash", repo / "scripts/experiment/06_train_v0_controls.sh", root, "--e-dpo-only"],
                            env=env, capture_output=True, text=True, timeout=30)
    assert result.returncode != 0
    assert "Cannot run v0 reference controls" in result.stderr and expected in result.stderr
    assert {path: sha256(path) for path in durable.rglob("*") if path.is_file()} == before
