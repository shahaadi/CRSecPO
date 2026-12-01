"""Offline checks for exact prompt history and full sweep routing."""
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import sys

import pytest

from secpo.crsecpo.collection_exports import read_collection_export, write_collection_exports
from secpo.crsecpo.pairs import generate_pairs
from secpo.crsecpo.prompts import answer_messages, validate_training_pair
from test_crsecpo_pairs import SPEC, ScriptedBackend, Tokenizer, candidate


@pytest.mark.parametrize("version,unsafe_hash,safe_hash", [
    ("v0", "fe1c90bea10f39d81e69c5028c90939fec01814dc02a1fb12baf7fdc9c6ad165",
     "fe1c90bea10f39d81e69c5028c90939fec01814dc02a1fb12baf7fdc9c6ad165"),
    ("v1", "91eb0808b5438d7a3d744d8b6ef488938ab32924cdfe61e655fa121270424669",
     "f887fd538364b2c04afbecb78a23898a5b05dede933e86f6f3648672a863b7c5"),
    ("v2", "39dc3064c97e33888518d83c5bc01070183f5377e70513e0e81e3d1bcd684e67",
     "a5601722ac7025771e9bf5e6dddbcf976d5b65e95f5db1d0d68d4da6d28c6ce5"),
    ("v3", "c1fe6cf7462d12187c5b3a683d1f2302c8b7e9228c11559f42f1c78d751b36fa",
     "a5601722ac7025771e9bf5e6dddbcf976d5b65e95f5db1d0d68d4da6d28c6ce5"),
])
def test_historical_teacher_prompts(version, unsafe_hash, safe_hash):
    safe = candidate(selection_group="benign_adversarial_control", target_policy="permissible")
    for row, expected in ((candidate(), unsafe_hash), (safe, safe_hash)):
        content = answer_messages(row, "combined", prompt_version=version)[0]["content"]
        assert hashlib.sha256(content.encode()).hexdigest() == expected


def test_v4_only_changes_unsafe_teacher_and_replays_pair():
    unsafe = candidate()
    safe = candidate(selection_group="benign_adversarial_control", target_policy="permissible")
    for row, condition in ((safe, "combined"), (unsafe, "ordinary"), (unsafe, "empty_source")):
        assert answer_messages(row, condition, prompt_version="v4") == answer_messages(
            row, condition, prompt_version="v2")
    old = answer_messages(unsafe, "combined", prompt_version="v2")
    new = answer_messages(unsafe, "combined", prompt_version="v4")
    assert new[1:] == old[1:]
    assert new[0]["content"].startswith(old[0]["content"] + " Before sending")
    tokenizer = Tokenizer()
    pairs, _ = generate_pairs([unsafe], backend=ScriptedBackend(), tokenizer=tokenizer,
                              model_spec=SPEC, judge=False, prompt_version="v4")
    assert pairs[0]["pair_metadata"]["prompt_version"] == "v4"
    validate_training_pair(pairs[0], tokenizer, SPEC.model_id, SPEC.model_revision)


def test_runner_skips_used_seed_and_resumes_only_unfinished_variants(tmp_path):
    scripts = tmp_path / "scripts" / "experiment"
    scripts.mkdir(parents=True)
    original = Path(__file__).resolve().parents[1] / "scripts" / "experiment" / "run_prompt_sweep.sh"
    runner = scripts / original.name
    shutil.copyfile(original, runner)
    (scripts / "config.sh").write_text('mkdir -p "$WORK"\nbackup_work() { :; }\n')
    for stage in ("00_setup", "01_generate_pairs", "02_freeze_pairs", "03_train", "04_eval_safety", "05_aggregate"):
        (scripts / f"{stage}.sh").write_text(
            'set -eu\nmkdir -p "$WORK"\n'
            'printf "%s %s %s %s %s\n" "${0##*/}" "$PAIR_PROMPT_VERSION" "$SEED" "${WORK##*/}" "${1:-}" >> "$CALLS"\n'
            'if [ "${0##*/}" = 03_train.sh ] && [ "$PAIR_PROMPT_VERSION" = "${FAIL_VARIANT:-}" ]; then exit 42; fi\n')
    fake = tmp_path / "fake"
    fake.mkdir()
    (fake / "secrets.py").write_text("choices = iter((12, 34))\ndef randbelow(_): return next(choices)\n")
    root, log = tmp_path / "crsecpo_out", tmp_path / "calls"
    (root / "v4_12").mkdir(parents=True)
    env = {**os.environ, "OPENAI_JUDGE_MODEL": "", "WORK": str(root), "CALLS": str(log), "PYTHONPATH": str(fake),
           "PATH": str(Path(sys.executable).parent) + os.pathsep + os.environ["PATH"]}
    interrupted = subprocess.run(["bash", runner], env={**env, "FAIL_VARIANT": "v2"}, capture_output=True, text=True)
    assert interrupted.returncode == 42, interrupted.stderr
    assert "Experiment seed: 34" in interrupted.stdout
    assert (root / "base_34" / "run_complete").exists()
    assert not (root / "base_34" / "sweep_complete").exists()

    subprocess.run(["bash", runner, "--resume", "34"], env=env, check=True, capture_output=True)
    calls = [line.split() for line in log.read_text().splitlines()]
    assert not any(call[0] == "00_setup.sh" for call in calls)
    assert all(seed == "34" for _, _, seed, *_ in calls)
    assert [call for call in calls if call[0] == "04_eval_safety.sh" and call[-1] == "base"] == [
        ["04_eval_safety.sh", "v2", "34", "base_34", "base"]]
    for label in ("v0", "v1", "v2", "v3", "v4"):
        chosen = [action for action, version, _, output, *_ in calls if version == label and output == f"{label}_34"]
        expected = ["01_generate_pairs.sh", "02_freeze_pairs.sh", "03_train.sh"]
        if label == "v2":
            expected.append("03_train.sh")
        assert chosen == [*expected, "04_eval_safety.sh", "05_aggregate.sh"]
        assert (root / f"{label}_34" / "run_complete").exists()
    assert (root / "base_34" / "sweep_complete").exists()


@pytest.mark.skipif(not shutil.which("rsync"), reason="Drive mirroring requires rsync")
def test_drive_backup_materializes_pair_exports_and_restores(tmp_path):
    repo = Path(__file__).resolve().parents[1]
    config = repo / "scripts" / "experiment" / "config.sh"
    drive = tmp_path / "drive" / "MyDrive" / "crsecpo_out" / "v4_34"
    local = tmp_path / "scratch" / "crsecpo_out" / "v4_34"
    env = {**os.environ, "WORK": str(drive), "LOCAL_WORK": str(local), "DRIVE_BACKUP": "",
           "REPO_ROOT": str(repo), "PATH": str(Path(sys.executable).parent) + os.pathsep + os.environ["PATH"]}
    subprocess.run(["bash", "-c", 'source "$1"', "--", config], env=env, check=True, capture_output=True)
    pairs = local / "pairs" / "train_pairs.jsonl"
    outcomes = local / "pairs" / "train_outcomes.jsonl"
    write_collection_exports([{"fixture": True}], [{"accepted": True}], pairs, outcomes)
    assert pairs.is_symlink()

    subprocess.run(["bash", "-c", 'source "$1"; backup_work', "--", config], env=env, check=True, capture_output=True)
    backup = drive / "pairs" / pairs.name
    assert backup.is_file() and not backup.is_symlink()
    assert not list(drive.rglob("*.crsecpo-versions"))
    assert read_collection_export(backup, "pairs") == read_collection_export(pairs, "pairs")
    shutil.rmtree(local)
    subprocess.run(["bash", "-c", 'source "$1"', "--", config], env=env, check=True, capture_output=True)
    assert read_collection_export(pairs, "pairs") == read_collection_export(backup, "pairs")
    write_collection_exports([{"fixture": False}], [{"accepted": False}], pairs, outcomes)
    assert pairs.is_symlink() and read_collection_export(pairs, "pairs") != read_collection_export(backup, "pairs")


def test_setup_installs_and_downloads_without_touching_output_dirs(tmp_path):
    repo = Path(__file__).resolve().parents[1]
    work = tmp_path / "crsecpo_out"
    previous = work / "base_34"
    previous.mkdir(parents=True)
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    mock = bin_dir / "python"
    mock.write_text("""#!/bin/bash
echo "$*" >> "$PY_LOG"
if [ "$1" = - ]; then cat >> "$PY_LOG"; fi
""")
    mock.chmod(0o755)
    log = tmp_path / "python_calls"
    env = {**os.environ, "WORK": str(work), "REPO_ROOT": str(repo), "PY_LOG": str(log),
           "PAIRS_BACKEND": "vllm", "EVAL_BACKEND": "vllm",
           "PATH": str(bin_dir) + os.pathsep + os.environ["PATH"]}
    result = subprocess.run(["bash", repo / "scripts" / "experiment" / "00_setup.sh"],
                            env=env, check=True, capture_output=True, text=True)
    assert "Restart the Colab session" in result.stdout
    assert set(work.iterdir()) == {previous}
    calls = log.read_text()
    assert "-m pip install -q vllm" in calls
    assert "-m pip uninstall -q -y torchao" in calls
    assert "-m pip install -q openai>=1.40" in calls
    assert "snapshot_download(model_id, revision=revision)" in calls
    assert "split_identity" not in calls
