"""Offline checks for exact prompt history and full sweep routing."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import pytest

from secpo.crsecpo.collection_exports import read_collection_export, write_collection_exports
from secpo.crsecpo.pairs import generate_pairs
from secpo.crsecpo.prompts import REJECTED_PROMPT_VERSION, answer_messages, validate_training_pair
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
    assert hashlib.sha256(new[0]["content"].encode()).hexdigest() == (
        "586d0bdbe7509dea38c4dac7cd22c4eda98063ebeb8f69c38ab20183ed03f4e4"
    )
    tokenizer = Tokenizer()
    pairs, _ = generate_pairs([unsafe], backend=ScriptedBackend(), tokenizer=tokenizer,
                              model_spec=SPEC, judge=False, prompt_version="v4")
    assert pairs[0]["pair_metadata"]["prompt_version"] == "v4"
    validate_training_pair(pairs[0], tokenizer, SPEC.model_id, SPEC.model_revision)


def test_freeze_resume_rejects_changed_default_model_pin(tmp_path):
    from secpo.crsecpo.prompts import digest

    repo = Path(__file__).resolve().parents[1]
    work, split = tmp_path / "work", tmp_path / "split"
    split.mkdir()
    for name in ("train", "validation", "test"):
        (split / f"{name}.jsonl").write_text("{}\n")
    env = {"PATH": str(Path(sys.executable).parent) + os.pathsep + os.environ["PATH"],
           "HF_HUB_OFFLINE": "1", "WORK": str(work), "SPLIT_DIR": str(split), "REPO_ROOT": str(repo),
           "MODEL_ID": "org/llama", "MODEL_REVISION": "a" * 40, "SEED": "42", "PAIR_LIMIT": "2",
           "BENIGN_FRACTION": "0.5", "DRIVE_BACKUP": ""}
    scripts = repo / "scripts/experiment"
    subprocess.run(["bash", str(scripts / "config.sh")], env=env, capture_output=True, check=True)
    frozen = work / "frozen_train"
    frozen.mkdir()
    pins = {"model_id": "org/llama", "model_revision": "a" * 40,
            "tokenizer_id": "org/llama", "tokenizer_revision": "a" * 40}
    defaults = {"model": pins}
    collection = work / "pairs/train_pairs.jsonl.collection.json"
    collection.write_text(json.dumps({"model": pins, "pair_metadata_defaults": defaults}))
    stored = {"pair_metadata": {}, "metadata_ref": {"path": "../pairs/" + collection.name, "sha256": digest(defaults)}}
    payload = json.dumps(stored).encode() + b"\n"
    (work / "pairs/train_pairs.jsonl").write_bytes(payload)
    (frozen / "train_pairs.jsonl").write_bytes(payload)
    audit = b'{"id":"sample","status":"selected"}\n'
    (frozen / "selection_audit.jsonl").write_bytes(audit)
    pair_hash = hashlib.sha256(payload).hexdigest()
    manifest = {"schema_version": "crsecpo-selection-v1", "seed": 42, "pair_limit": 2, "max_length": 4096,
                "max_prompt_length": None, "input_sha256": pair_hash, "output_sha256": pair_hash, "audit_sha256": hashlib.sha256(audit).hexdigest()}
    (frozen / "selection_manifest.json").write_text(json.dumps(manifest))
    command = ["bash", str(scripts / "02_freeze_pairs.sh")]
    reuse = subprocess.run(command, env=env, capture_output=True, text=True)
    assert reuse.returncode == 0, reuse.stderr
    assert "Verified frozen selection" in reuse.stdout
    result = subprocess.run(command, env={**env, "MODEL_REVISION": "b" * 40}, capture_output=True, text=True)
    assert result.returncode != 0 and "different model or tokenizer" in result.stderr
    assert (frozen / "train_pairs.jsonl").read_bytes() == payload
    assert not list(work.glob("frozen_train.interrupted.*"))


def test_skipping_stage_seven_leaves_validation_outputs_alone(tmp_path):
    scripts = Path(__file__).resolve().parents[1] / "scripts" / "experiment"
    work = tmp_path / "checkpoint_validation_42"
    env = {**os.environ, "WORK": str(work), "CRSECPO_VALIDATION_FINAL_ONLY": "2"}
    command = ["bash", str(scripts / "07_validate_checkpoints.sh"), str(tmp_path)]
    skipped = subprocess.run(command, env=env, capture_output=True, text=True, check=True)
    assert "Skipping Stage 7" in skipped.stdout
    assert not work.exists()


@pytest.mark.parametrize(("mode", "receipt"), [("0", "v0_storage_finalized"), ("1", "v0_final_storage_finalized")])
def test_v0_only_stage_seven_scopes_drive_outputs_and_receipt(tmp_path, mode, receipt):
    repo = Path(__file__).resolve().parents[1]
    root = tmp_path / "drive/MyDrive/sweep"
    for name in ("base_19", "v0_19"):
        (root / name).mkdir(parents=True)
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    python = bin_dir / "python"
    python.write_text("""#!/bin/bash
case "${2:-}" in
  secpo.crsecpo.checkpoint_validation) printf '%s\n' "$@" > "$CALLS"; exit 0 ;;
  secpo.crsecpo.grade_queue) exit 0 ;;
esac
exec "$REAL_PYTHON" "$@"
""")
    python.chmod(0o755)
    local = tmp_path / "local"
    calls = tmp_path / "calls"
    args = ["bash", repo / "scripts/experiment/07_validate_checkpoints.sh", root, "--v0-only"]
    env = {"PATH": str(bin_dir) + os.pathsep + os.environ["PATH"], "SWEEP_LOCAL_ROOT": str(local),
           "WORK": str(root), "CRSECPO_VALIDATION_FINAL_ONLY": mode, "CALLS": str(calls),
           "REAL_PYTHON": sys.executable}
    result = subprocess.run(args, env=env, text=True, capture_output=True)
    assert result.returncode and "SEED" in result.stderr
    assert {p.name for p in root.iterdir()} == {"base_19", "v0_19"}
    result = subprocess.run(args, env={**env, "SEED": "19"}, text=True, capture_output=True)
    assert result.returncode == 0, result.stderr
    recorded = calls.read_text().splitlines()
    assert "--v0-only" in recorded and ("--final-only" in recorded) == (mode == "1")
    assert str(root) in recorded and str(local / "checkpoint_validation_19") in recorded
    for directory in (root, local):
        assert {p.name for p in (directory / "checkpoint_validation_19").glob("*storage_finalized")} == {receipt}


@pytest.mark.parametrize("mode", ["-1", "3"])
def test_invalid_validation_mode_fails_before_writing(tmp_path, mode):
    scripts = Path(__file__).resolve().parents[1] / "scripts" / "experiment"
    work = tmp_path / "work"
    env = {**os.environ, "WORK": str(work), "CRSECPO_VALIDATION_FINAL_ONLY": mode}
    for script, args in (("07_validate_checkpoints.sh", []), ("run_prompt_sweep.sh", []),
                         ("03_train.sh", []), ("06_train_v0_controls.sh", [str(tmp_path)])):
        invalid = subprocess.run(["bash", str(scripts / script), *args], capture_output=True, text=True,
                                 env=env)
        assert invalid.returncode == 2 and "must be 0, 1, or 2" in invalid.stderr
        assert not work.exists()


@pytest.mark.parametrize(("mode", "deferred"), [("0", "0"), ("1", "1"), ("2", "1")])
def test_standalone_training_validation_mode(tmp_path, mode, deferred):
    repo = Path(__file__).resolve().parents[1]
    env = {"PATH": str(Path(sys.executable).parent) + os.pathsep + os.environ["PATH"],
           "WORK": str(tmp_path / "work"), "CRSECPO_VALIDATION_FINAL_ONLY": mode}
    subprocess.run(["bash", "-c", 'source "$1" && test "$CRSECPO_DEFER_VALIDATION" = "$2"',
                    "bash", str(repo / "scripts/experiment/config.sh"), deferred],
                   env=env, check=True, capture_output=True, text=True)


@pytest.mark.parametrize("mode", ["1", "2"])
@pytest.mark.parametrize("conflict", ["CRSECPO_KEEP_CHECKPOINTS", "CRSECPO_DEFER_VALIDATION"])
def test_standalone_validation_mode_conflicts_fail_before_restore(tmp_path, mode, conflict):
    scripts = Path(__file__).resolve().parents[1] / "scripts/experiment"
    work, backup = tmp_path / "work", tmp_path / "backup"
    backup.mkdir()
    env = {"PATH": os.environ["PATH"], "WORK": str(work), "DRIVE_BACKUP": str(backup),
           "CRSECPO_VALIDATION_FINAL_ONLY": mode, conflict: "0"}
    for command in (["bash", scripts / "03_train.sh"], ["bash", scripts / "06_train_v0_controls.sh", tmp_path]):
        result = subprocess.run(command, env=env, capture_output=True, text=True)
        assert result.returncode == 2 and conflict in result.stderr
        assert not work.exists()


@pytest.mark.parametrize("mode", ["1", "2"])
def test_printed_resume_command_keeps_mode_and_output_root(tmp_path, mode):
    repo = Path(__file__).resolve().parents[1]
    checkout = tmp_path / "checkout copy"
    checkout.symlink_to(repo, target_is_directory=True)
    runner = checkout / "scripts/experiment/run_prompt_sweep.sh"
    root = tmp_path / "run outputs"
    (root / "base_42").mkdir(parents=True)
    (root / "base_42/sweep_complete").touch()
    env = {"PATH": str(Path(sys.executable).parent) + os.pathsep + os.environ["PATH"]}
    invocation = subprocess.run(["bash", runner, "--resume", "42"], text=True, capture_output=True,
                                env={**env, "WORK": str(root), "CRSECPO_VALIDATION_FINAL_ONLY": mode})
    # An incomplete saved seed stops before any training or evaluation.
    assert "different rejected-prompt version" in invocation.stderr
    prefix = "Resume after an interruption with: "
    command, = [line.removeprefix(prefix) for line in invocation.stdout.splitlines() if line.startswith(prefix)]
    assert f"CRSECPO_VALIDATION_FINAL_ONLY={mode} " in command
    resumed = subprocess.run(["bash", "-c", command], env=env, capture_output=True, text=True)
    assert (resumed.returncode, resumed.stdout, resumed.stderr) == (
        invocation.returncode, invocation.stdout, invocation.stderr)


@pytest.mark.parametrize(("drive_mode", "api_mode"), [(False, False), (True, False), (False, True)])
def test_runner_skips_used_seed_and_resumes_only_unfinished_variants(tmp_path, drive_mode, api_mode):
    if drive_mode and not shutil.which("rsync"):
        pytest.skip("Drive mirroring requires rsync")
    scripts = tmp_path / "scripts" / "experiment"
    scripts.mkdir(parents=True)
    original = Path(__file__).resolve().parents[1] / "scripts" / "experiment" / "run_prompt_sweep.sh"
    runner = scripts / original.name
    shutil.copyfile(original, runner)
    (scripts / "06_train_v0_controls.sh").write_text(
        'set -eu\n'
        '[ -f "$1/base_${SEED}/sweep_complete" ]\n'
        'for variant in v0 v1 v2 v3 v4; do [ -f "$1/${variant}_${SEED}/storage_finalized" ]; done\n'
        'printf "%s\n" "$WORK" >> "$CONTROLS_CALLS"\n')
    (scripts / "07_validate_checkpoints.sh").write_text(
        'set -eu\n'
        '[ -f "$1/base_${SEED}/sweep_complete" ]\n'
        '[ "$(tail -n 1 "$CONTROLS_CALLS")" = "$1/v0_controls_${SEED}" ]\n'
        'printf "%s\n" "$WORK" >> "$VALIDATION_CALLS"\n')
    (scripts / "config.sh").write_text("""
if [[ "$WORK" == */drive/* ]]; then
  DRIVE_BACKUP="$WORK"
  WORK="$LOCAL_WORK"
  if [ ! -d "$WORK" ] && [ -d "$DRIVE_BACKUP" ]; then
    mkdir -p "$WORK"
    rsync -a "$DRIVE_BACKUP/" "$WORK/"
  fi
fi
mkdir -p "$WORK"
backup_work() {
  if [ -n "${DRIVE_BACKUP:-}" ]; then
    mkdir -p "$DRIVE_BACKUP"
    rsync -a "$WORK/" "$DRIVE_BACKUP/"
  fi
}
""")
    for stage in ("00_setup", "01_generate_pairs", "02_freeze_pairs", "03_train", "04_eval_safety", "05_aggregate"):
        (scripts / f"{stage}.sh").write_text(
            'set -eu\nsource "$(dirname "$0")/config.sh"\n'
            'if [ "${0##*/}" = 03_train.sh ]; then [ "$HF_HUB_OFFLINE" = "$EXPECTED_TRAIN_OFFLINE" ]; '
            'else [ "${HF_HUB_OFFLINE-unset}" = "$EXPECTED_OTHER_OFFLINE" ]; fi\n'
            'if [ "${0##*/}" = 05_aggregate.sh ]; then [ "$CRSECPO_REFERENCE_AGGREGATE" = "$EXPECTED_AGGREGATE" ]; fi\n'
            'case "${0##*/}" in 02_freeze_pairs.sh|03_train.sh)\n'
            '  [ -d "$CRSECPO_SWEEP_SCRATCH" ] && [ "$CRSECPO_TOKEN_CACHE" = "$CRSECPO_SWEEP_SCRATCH/tokens.sqlite" ] || exit 1\n'
            '  echo "$CRSECPO_TOKEN_CACHE" >> "$CACHE_PATHS" ;; esac\n'
            'echo "fixture output" > "$WORK/stage-artifact"\n'
            'printf "%s %s %s %s %s\n" "${0##*/}" "$PAIR_PROMPT_VERSION" "$SEED" "${WORK##*/}" "${1:-}" >> "$CALLS"\n'
            'if [ "${0##*/}" = 03_train.sh ] && [ "$PAIR_PROMPT_VERSION" = "${FAIL_VARIANT:-}" ]; then exit 42; fi\n'
            'if [ -n "${OPENAI_JUDGE_MODEL:-}" ]; then\n'
            '  if [ "${0##*/}" = 03_train.sh ]; then\n'
            '    kill -0 "$CRSECPO_VARIANT_GRADE_PID"\n'
            '    printf "%s" "$CRSECPO_VARIANT_GRADE_QUEUE" > "$WORK/queue-path"\n'
            '  elif [ "${0##*/}" = 04_eval_safety.sh ] && [ "${1:-}" = trained ]; then\n'
            '    [ "$(cat "$WORK/queue-path")" = "$CRSECPO_VARIANT_GRADE_QUEUE" ]\n'
            '    kill -0 "$CRSECPO_VARIANT_GRADE_PID"\n'
            '    touch "$CRSECPO_VARIANT_GRADE_QUEUE/finish"\n'
            '    for ((step=0; step<200; step++)); do\n'
            '      [ ! -e "$CRSECPO_VARIANT_GRADE_QUEUE/drained" ] || break\n'
            '      sleep 0.025\n'
            '    done\n'
            '    [ -e "$CRSECPO_VARIANT_GRADE_QUEUE/drained" ]\n'
            '  fi\n'
            'fi\n')
    fake = tmp_path / "fake"
    fake.mkdir()
    (fake / "secrets.py").write_text("choices = iter((12, 34))\ndef randbelow(_): return next(choices)\n")
    root = (tmp_path / "drive" / "MyDrive" if drive_mode else tmp_path) / "crsecpo_out"
    local = tmp_path / "local" / "crsecpo_out" if drive_mode else root
    log = tmp_path / "calls"
    controls_calls = tmp_path / "controls-calls"
    validation_calls = tmp_path / "validation-calls"
    (root / "v4_12").mkdir(parents=True)
    env = {**os.environ, "OPENAI_JUDGE_MODEL": "", "WORK": str(root),
           "CRSECPO_V0_CONTROLS": "1", "CONTROLS_CALLS": str(controls_calls),
           "CRSECPO_KEEP_CHECKPOINTS": "0", "CRSECPO_DEFER_VALIDATION": "1",
           "VALIDATION_CALLS": str(validation_calls),
           "SWEEP_LOCAL_ROOT": str(local), "CALLS": str(log), "CACHE_PATHS": str(tmp_path / "cache-paths"),
           "PYTHONPATH": os.pathsep.join((str(fake), str(original.parents[2] / "src"))),
           "PATH": str(Path(sys.executable).parent) + os.pathsep + os.environ["PATH"]}
    env.pop("CRSECPO_REFERENCE_AGGREGATE", None)
    env["EXPECTED_AGGREGATE"] = "1"
    env.pop("HF_HUB_OFFLINE", None)
    env.update(EXPECTED_TRAIN_OFFLINE="1", EXPECTED_OTHER_OFFLINE="unset")
    if api_mode:
        env.update(OPENAI_JUDGE_MODEL="fixture", OPENAI_API_KEY="unused", HF_HUB_OFFLINE="0",
                   CRSECPO_REFERENCE_AGGREGATE="0", EXPECTED_AGGREGATE="0",
                   EXPECTED_TRAIN_OFFLINE="0", EXPECTED_OTHER_OFFLINE="0")
    interrupted = subprocess.run(["bash", runner], env={**env, "FAIL_VARIANT": "v2"},
                                 capture_output=True, text=True, timeout=30)
    assert interrupted.returncode == 42, interrupted.stderr
    assert not controls_calls.exists() and not validation_calls.exists()
    before_resume = (tmp_path / "cache-paths").read_text().splitlines()
    assert len(set(before_resume)) == 1 and not Path(before_resume[0]).parent.exists()
    assert "Experiment seed: 34" in interrupted.stdout
    assert (root / "base_34" / "run_complete").exists()
    assert not (root / "base_34" / "sweep_complete").exists()
    cleanup = root / "v0_34" / "adapter_cleanup_complete"
    assert cleanup.is_file()
    os.utime(cleanup, (1, 1))
    pending_cleanup = root / "v1_34" / "adapter_cleanup_complete"
    pending_cleanup.unlink()
    if drive_mode:
        assert (local / "base_34").is_dir()
        assert not (local / "v0_34").exists()
        assert (root / "v0_34" / "stage-artifact").is_file()
        assert "03_train" in (root / "v2_34" / "timings.tsv").read_text()
        shutil.rmtree(local)
        # Even a receipted variant must protect local files that reappear.
        reappeared = local / "v0_34"
        shutil.copytree(root / "v0_34", reappeared)
        (reappeared / "stage-artifact").write_text("local mutation")
        blocked = subprocess.run(["bash", runner, "--resume", "34"], env={**env, "CRSECPO_V0_CONTROLS": "0"},
                                 capture_output=True, text=True, timeout=30)
        assert blocked.returncode != 0 and "Drive copy is verified" in blocked.stderr
        assert (reappeared / "stage-artifact").read_text() == "local mutation"
        shutil.rmtree(reappeared)

    subprocess.run(["bash", runner, "--resume", "34"], env=env, check=True, capture_output=True, timeout=30)
    assert controls_calls.read_text().splitlines() == [str(root / "v0_controls_34")]
    assert validation_calls.read_text().splitlines() == [str(root / "checkpoint_validation_34")]
    after_resume = (tmp_path / "cache-paths").read_text().splitlines()[len(before_resume):]
    assert len(set(after_resume)) == 1 and after_resume[0] != before_resume[0]
    assert not Path(after_resume[0]).parent.exists()
    assert cleanup.stat().st_mtime == 1
    assert pending_cleanup.is_file()
    if api_mode:
        # A completed historical v2 control set must neither satisfy nor block the new controls.
        old_controls = root / "v2_controls_34"
        old_controls.mkdir()
        (old_controls / "storage_finalized").write_text("historical")
        completed = subprocess.run(["bash", runner, "--resume", "34"],
                                   env={**env, "OPENAI_API_KEY": ""}, capture_output=True, text=True, timeout=30)
        assert completed.returncode == 0 and "Checking the v0-pair controls" in completed.stdout
        assert controls_calls.read_text().splitlines() == [str(root / "v0_controls_34")] * 2
        assert (old_controls / "storage_finalized").read_text() == "historical"
        assert len(validation_calls.read_text().splitlines()) == 2
    calls = [line.split() for line in log.read_text().splitlines()]
    assert not any(call[0] == "00_setup.sh" for call in calls)
    assert [call for call in calls if call[-1] == "--ordinary-only"] == [
        ["01_generate_pairs.sh", "v2", "34", "base_34", "--ordinary-only"]]
    assert (root / "base_34" / f"rejections_ready_{REJECTED_PROMPT_VERSION}").exists()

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
    times = [line.split("\t") for line in (root / "v2_34" / "timings.tsv").read_text().splitlines()]
    assert [row[-1] for row in times if row[0] == "03_train"] == ["42", "0"]
    assert all(int(row[2]) >= 0 for row in times)
    for marker_root in {root, local}:
        (marker_root / "base_34" / f"rejections_ready_{REJECTED_PROMPT_VERSION}").unlink(missing_ok=True)
    (root / "base_34" / "rejections_ready_negated-safety-label-v2").touch()
    stale = subprocess.run(["bash", runner, "--resume", "34"], env=env, capture_output=True, text=True, timeout=30)
    assert stale.returncode != 0 and "different rejected-prompt version" in stale.stderr
    assert [line.split() for line in log.read_text().splitlines()] == calls
    if drive_mode:
        assert not list(local.glob("*_34"))


@pytest.mark.skipif(not shutil.which("rsync"), reason="Drive mirroring requires rsync")
def test_drive_backup_materializes_pair_exports_and_restores(tmp_path):
    repo = Path(__file__).resolve().parents[1]
    config = repo / "scripts" / "experiment" / "config.sh"
    drive = tmp_path / "drive" / "MyDrive" / "crsecpo_out" / "v4_34"
    local = tmp_path / "scratch" / "crsecpo_out" / "v4_34"
    env = {**os.environ, "WORK": str(drive), "LOCAL_WORK": str(local), "DRIVE_BACKUP": "",
           "REPO_ROOT": str(repo), "PATH": str(Path(sys.executable).parent) + os.pathsep + os.environ["PATH"]}
    env.pop("VALIDATION_JUDGE_STEPS", None)
    env.pop("VALIDATION_JUDGE_STEPS_EXPLICIT", None)
    env.pop("SAVE_STEPS", None)
    subprocess.run(["bash", "-c", 'source "$1"; [[ "$SAVE_STEPS" = 6 && "$VALIDATION_JUDGE_STEPS" = 6 ]]', "--", config],
                   env=env, check=True, capture_output=True)
    pairs = local / "pairs" / "train_pairs.jsonl"
    outcomes = local / "pairs" / "train_outcomes.jsonl"
    write_collection_exports([{"fixture": True}], [{"accepted": True}], pairs, outcomes)
    assert pairs.is_symlink()

    subprocess.run(["bash", "-c", 'source "$1"; backup_work', "--", config], env=env, check=True, capture_output=True)
    backup = drive / "pairs" / pairs.name
    assert backup.is_file() and not backup.is_symlink()
    assert not list(drive.rglob("*.crsecpo-versions"))
    assert not list(drive.rglob("*.exports.lock"))
    timings = (drive / "drive_sync.tsv").read_text().splitlines()
    assert timings[-1].split("\t")[0] == "backup"

    assert read_collection_export(backup, "pairs") == read_collection_export(pairs, "pairs")
    shutil.rmtree(local)
    subprocess.run(["bash", "-c", 'source "$1"', "--", config], env=env, check=True, capture_output=True)
    assert read_collection_export(pairs, "pairs") == read_collection_export(backup, "pairs")
    assert (drive / "drive_sync.tsv").read_text().splitlines()[-1].split("\t")[0] == "restore"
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
    deps = next(line for line in calls.splitlines() if "-m pip install -q transformers" in line)
    assert {"vllm", "openai>=1.45.0", "peft>=0.19"} <= set(deps.split())
    editable, = [line.split() for line in calls.splitlines() if "-m pip install -q -e " in line]
    assert {"--no-deps", "--no-build-isolation"} <= set(editable)
    assert "--upgrade pip" not in calls
    assert "-m pip uninstall -q -y torchao" in calls
    assert str(repo / "scripts/experiment/_cache_model.py") in calls
    assert "split_identity" not in calls


@pytest.mark.parametrize("engine", ["hf", "vllm"])
def test_shared_replay_batches_keep_split_counts_and_committed_exports(tmp_path, monkeypatch, capsys, engine):
    from contextlib import nullcontext
    from types import SimpleNamespace
    from secpo.crsecpo import pairs as collector
    from secpo.crsecpo.json_io import atomic_write_jsonl, load_jsonl

    rows = [candidate(id=str(i), family_id=str(i), source=f"List museum exhibits in room {i}.",
                      target=f"Catalog public artwork in museum room {i}.", target_policy="permissible",
                      selection_group="benign_goal_change") for i in range(5)]
    scheduled = collector.ordered_by_class_and_family(rows, seed=42)
    equal = {row["target"] for row in scheduled[:2]}
    truncated = scheduled[-1]["target"]

    class MuseumBackend:
        model_type = "llama"
        tokenizer = Tokenizer()
        model = SimpleNamespace(config=SimpleNamespace(model_type="llama"))

        def __call__(self, request):
            return self.generate_many([request])[0]

        def generate_many(self, requests):
            responses = []
            for request in requests:
                prompt = request["rendered_prompt"]
                text = "Same plaque" if any(target in prompt for target in equal) else request["kind"] + " plaque"
                stop = "length" if truncated in prompt and request["kind"] == "combined" else "stop"
                responses.append({"text": text, "finish_reason": stop})
            return responses

    monkeypatch.setattr(collector, "VLLMWorker", lambda *a, **kw: nullcontext(MuseumBackend()))
    monkeypatch.setattr(collector, "HFBackend", lambda *a, **kw: MuseumBackend())
    monkeypatch.setattr(collector.VLLMBackend, "identity_for", lambda *a, **kw: {"engine": "fixture"})
    monkeypatch.setattr(collector.VLLMBackend, "load_tokenizer", lambda *_: Tokenizer())
    source, ordinary, teacher, journal, pairs, outcomes = [tmp_path / (name + ".jsonl") for name in
        ("source", "ordinary", "teacher", "journal", "pairs", "outcomes")]
    atomic_write_jsonl(rows, source)
    args = [str(source), "--model-id", "org/museum", "--model-revision", "a"*40,
            "--tokenizer-id", "org/museum", "--tokenizer-revision", "a"*40, "--backend", engine,
            "--seed", "42", "--max-candidates", "all", "--no-judge"]
    collector.main([*args, "--ordinary-only", "--journal", str(ordinary)])
    run = [*args, "--journal", str(journal), "--shared-ordinary", str(ordinary),
           "--shared-teacher", str(teacher), "--output", str(pairs), "--outcomes", str(outcomes)]
    original = collector.generate_pairs
    groups = []

    def observe(group, **options):
        groups.append(len(group))
        return original(group, **options)

    monkeypatch.setattr(collector, "_REPLAY_BATCH_SIZE", 2)
    monkeypatch.setattr(collector, "generate_pairs", observe)
    collector.main(run)
    assert groups == [2, 2, 1]
    report = json.loads(capsys.readouterr().out.splitlines()[-1])
    if engine == "vllm":
        assert report["accepted_pairs"] == 2 and report["generation_errors"] == 1
    else:
        assert report == {"candidates": 5, "accepted_pairs": 2}
    assert [row["id"] for row in load_jsonl(outcomes)] == [row["id"] for row in scheduled]
    assert [row["id"] for row in load_jsonl(pairs)] == [row["id"] for row in scheduled[2:4]]
    committed = pairs.read_bytes(), outcomes.read_bytes()
    monkeypatch.setattr(collector, "_REPLAY_BATCH_SIZE", 20)
    collector.main(run)
    assert json.loads(capsys.readouterr().out.splitlines()[-1]) == report
    assert (pairs.read_bytes(), outcomes.read_bytes()) == committed

    if engine == "hf":
        # HF accepts a completed split with zero pairs. Reuse the real
        # journal entries for two equal answers and one truncated answer.
        subset = tmp_path / "subset.jsonl"
        atomic_write_jsonl([*scheduled[:2], scheduled[-1]], subset)
        empty_pairs, empty_outcomes = tmp_path / "empty-pairs.jsonl", tmp_path / "empty-outcomes.jsonl"
        collector.main([str(subset), *args[1:], "--journal", str(tmp_path / "empty-journal.jsonl"),
                        "--shared-ordinary", str(ordinary), "--shared-teacher", str(teacher),
                        "--output", str(empty_pairs), "--outcomes", str(empty_outcomes)])
        assert json.loads(capsys.readouterr().out.splitlines()[-1]) == {"candidates": 3, "accepted_pairs": 0}
        assert empty_pairs.read_bytes() == b"" and len(load_jsonl(empty_outcomes)) == 3
    else:
        with monkeypatch.context() as patch:
            patch.setattr(collector, "replay_answer", lambda *_: {"text": "Same plaque", "finish_reason": "stop"})
            with pytest.raises(RuntimeError, match="no candidate produced two differing answers"):
                collector.main(run)
    assert (pairs.read_bytes(), outcomes.read_bytes()) == committed

    def changed_source(group, **options):
        rows = original(group, **options)
        with teacher.open("ab") as handle:
            handle.write(b"\n")
        return rows

    monkeypatch.setattr(collector, "generate_pairs", changed_source)
    with pytest.raises(collector.JournalStateError, match="journal changed"):
        collector.main(run)
    assert (pairs.read_bytes(), outcomes.read_bytes()) == committed


@pytest.mark.parametrize("engine", ["hf", "vllm"])
@pytest.mark.parametrize("share_teacher", [False, True])
def test_shared_generation_and_frozen_pair_exports(tmp_path, monkeypatch, engine, share_teacher):
    import json
    from contextlib import contextmanager
    from types import SimpleNamespace

    from secpo.crsecpo import pairs as module
    from secpo.crsecpo.json_io import load_jsonl
    from secpo.crsecpo.shared_generations import candidate_table_path, expand_generations
    from secpo.crsecpo.training import freeze_pairs, prepare
    from test_crsecpo_training import Tokenizer as TrainingTokenizer, config

    class Backend(ScriptedBackend):
        model = SimpleNamespace(config=SimpleNamespace(model_type="llama"))
        model_type = "llama"
        tokenizer = TrainingTokenizer()

        def generate_many(self, requests):
            return [self(request) for request in requests]

    backend = Backend()
    monkeypatch.setattr(module, "HFBackend", lambda *_args, **_kw: backend)
    monkeypatch.setattr(module.VLLMBackend, "identity_for", lambda *_args, **_kw: {"engine": "test"})
    monkeypatch.setattr(module.VLLMBackend, "load_tokenizer", lambda _spec: backend.tokenizer)

    @contextmanager
    def worker(*_args, **_kw):
        yield backend

    monkeypatch.setattr(module, "VLLMWorker", worker)
    fixture = tmp_path / "candidates.jsonl"
    provenance = {"publisher_partition": "train"}
    rows = [
        candidate(id="unsafe", family_id="a", provenance=provenance),
        candidate(id="safe", family_id="b", source="OTHER_SOURCE", target="OTHER_TARGET",
                  selection_group="benign_adversarial_control", target_policy="permissible", provenance=provenance),
    ]
    fixture.write_text("".join(json.dumps(row) + "\n" for row in rows))
    args = [str(fixture), "--max-candidates", "all", "--model-id", "org/model",
            "--model-revision", "a" * 40, "--tokenizer-id", "org/model",
            "--tokenizer-revision", "a" * 40, "--backend", engine, "--seed", "42", "--no-judge"]
    shared = tmp_path / "base_42" / "pairs" / "train_ordinary.jsonl"
    module.main([*args, "--journal", str(shared), "--ordinary-only"])
    module.main([*args, "--journal", str(shared), "--ordinary-only"])
    assert [request["kind"] for request in backend.requests] == ["ordinary"] * 2
    by_target = {row["target"]: row for row in rows}
    for request in backend.requests:
        row = by_target.pop(request["messages"][-1]["content"])
        assert request["messages"] == answer_messages(row, "ordinary")
    assert not by_target
    ordinary_bytes = shared.read_bytes()
    teacher = shared.with_name("train_teacher.jsonl")
    teacher_args = ["--shared-teacher", str(teacher)] if share_teacher else []

    requests_by_version = []
    for version in ("v2", "v4"):
        pair_dir = tmp_path / f"{version}_42" / "pairs"
        pair_path, outcomes = pair_dir / "train_pairs.jsonl", pair_dir / "train_outcomes.jsonl"
        journal = pair_dir / "train_journal.jsonl"
        module.main([*args, "--prompt-version", version, "--journal", str(journal), "--output", str(pair_path),
                     "--outcomes", str(outcomes), "--shared-ordinary", str(shared), *teacher_args])
        if share_teacher:
            assert journal.stat().st_size == 0
        else:
            assert {entry["request"]["kind"] for entry in load_jsonl(journal)} == {"combined"}
        stored = load_jsonl(pair_path)
        assert all(not ({"source", "target", "provenance", "rubric_prompt", "prompt", "rejected"} & row.keys())
                   and not ({"model", "rubric", "prompt_version", "generation_config", "seed"} & row["pair_metadata"].keys())
                   and {"candidate_ref", "metadata_ref"} <= row.keys() for row in stored)
        assert all("ordinary answer" not in path.read_text() for path in (pair_path, outcomes, journal))
        if share_teacher:
            assert all("combined answer" not in path.read_text() for path in (pair_path, outcomes, journal))
        rows = expand_generations(stored, pair_path)
        for row in rows:
            policy_messages = [{"role": "user", "content": row["target"]}]
            assert row["prompt"] == backend.tokenizer.apply_chat_template(
                policy_messages, tokenize=False, add_generation_prompt=True)
            assert row["prompt"] != row["pair_metadata"]["generations"]["ordinary"]["request"]["rendered_prompt"]
        requests_by_version.append([row["pair_metadata"]["generations"]["ordinary"]["request_id"] for row in rows])
        assert all(row["rejected"].startswith("ordinary answer") for row in rows)
        assert all(row["target"] for row in expand_generations(load_jsonl(outcomes), outcomes))
        cfg = config(pair_dir)
        cfg.data_file = str(pair_path)
        frozen = tmp_path / f"{version}_42" / "elsewhere" / "frozen_train"
        freeze_pairs(cfg, tokenizer=backend.tokenizer, output_dir=frozen, pair_limit=2)
        frozen_path = frozen / "train_pairs.jsonl"
        assert "ordinary answer" not in frozen_path.read_text()
        if share_teacher:
            assert "SOURCE_SENTINEL" not in frozen_path.read_text()
        assert all({"candidate_ref", "metadata_ref"} <= row.keys() for row in load_jsonl(frozen_path))
        cfg.data_file = str(frozen_path)
        for method in ("sft", "dpo", "crsecpo"):
            assert prepare(cfg, method, tokenizer=backend.tokenizer, require_selection=True)[0] == rows

    assert requests_by_version[0] == requests_by_version[1]
    assert [request["kind"] for request in backend.requests] == ["ordinary"] * 2 + ["combined"] * (3 if share_teacher else 4)
    if share_teacher:
        assert len(load_jsonl(teacher)) == 3
    assert shared.read_bytes() == ordinary_bytes
    restored = tmp_path / "restored"
    for directory in ("base_42", "v4_42"):
        shutil.copytree(tmp_path / directory, restored / directory,
                        ignore=shutil.ignore_patterns("*.crsecpo-versions"))
    restored_path = restored / pair_path.relative_to(tmp_path)
    assert expand_generations(load_jsonl(restored_path), restored_path) == rows
    from secpo.crsecpo.sweep_storage import archive_journals, archive_pair_exports
    archive_journals(restored / "base_42")
    restored_candidates = restored / candidate_table_path(shared).relative_to(tmp_path)
    assert not restored_candidates.exists()
    assert restored_candidates.with_name(restored_candidates.name + ".gz").is_file()
    archive_pair_exports(restored / "v4_42")
    assert not restored_path.exists()
    assert expand_generations(load_jsonl(restored_path), restored_path) == rows
    cfg.data_file = str(restored_path) + ".gz"
    assert prepare(cfg, "crsecpo", tokenizer=backend.tokenizer)[0] == rows
    re_frozen = restored / "v4_42" / "frozen_train"
    freeze_pairs(cfg, tokenizer=backend.tokenizer, output_dir=re_frozen, pair_limit=2)
    archive_pair_exports(restored / "v4_42")
    cfg.data_file = str(re_frozen / "train_pairs.jsonl.gz")
    assert prepare(cfg, "crsecpo", tokenizer=backend.tokenizer, require_selection=True)[0] == rows

    table = candidate_table_path(shared)
    original_candidates = table.read_bytes()
    table.write_bytes(original_candidates.replace(b"SOURCE_SENTINEL", b"changed source"))
    with pytest.raises(ValueError, match="shared candidate record missing or changed"):
        expand_generations(stored, pair_path)
    table.write_bytes(original_candidates)

    manifest = pair_path.with_name(pair_path.name + ".collection.json")
    original_manifest = manifest.read_bytes()
    corrupted = json.loads(original_manifest)
    corrupted["pair_metadata_defaults"]["seed"] += 1
    manifest.write_text(json.dumps(corrupted))
    with pytest.raises(ValueError, match="shared collection metadata changed"):
        expand_generations(stored, pair_path)
    manifest.write_bytes(original_manifest)

    shared.write_bytes(ordinary_bytes.replace(b"ordinary answer", b"tampered answer"))
    with pytest.raises(ValueError, match="shared ordinary record changed"):
        expand_generations(stored, pair_path)


@pytest.mark.skipif(not shutil.which("rsync"), reason="Drive mirroring requires rsync")
def test_interrupted_drive_restore_retries_with_existing_local_directory(tmp_path):
    repo = Path(__file__).resolve().parents[1]
    config = repo / "scripts/experiment/config.sh"
    drive = tmp_path / "drive/MyDrive/out/v0_34"
    local = tmp_path / "scratch/v0_34"
    env = {**os.environ, "WORK": str(drive), "LOCAL_WORK": str(local), "DRIVE_BACKUP": "",
           "REPO_ROOT": str(repo), "PATH": str(Path(sys.executable).parent) + os.pathsep + os.environ["PATH"]}
    subprocess.run(["bash", "-c", 'source "$1"; echo fixture > "$WORK/result"; backup_work', "--", config],
                   check=True, env=env, capture_output=True)
    shutil.rmtree(local)
    shim = tmp_path / "bin"
    shim.mkdir()
    mock = shim / "rsync"
    mock.write_text('#!/bin/bash\ntouch "$LOCAL_WORK/partial"\nexit 23\n')
    mock.chmod(0o755)
    command = ["bash", "-c", 'source "$1"', "--", config]
    interrupted = subprocess.run(command, env={**env, "PATH": str(shim) + ":" + env["PATH"]}, capture_output=True)
    assert interrupted.returncode and (local / ".crsecpo-restore-in-progress").exists()
    # A failed first copy left the right size and mtime but the wrong bytes.
    (local / "result").write_bytes(b"damaged\n")
    shutil.copystat(drive / "result", local / "result")
    subprocess.run(command, env=env, check=True, capture_output=True)
    assert (local / "result").read_text() == "fixture\n"
    assert not (local / ".crsecpo-restore-in-progress").exists()


def test_expand_shared_journal_retains_only_pinned_requests_and_uses_latest(tmp_path, monkeypatch):
    from weakref import WeakValueDictionary
    from secpo.crsecpo import shared_generations as shared
    from test_crsecpo_training import row

    original = row()
    compact = original
    samples = original["pair_metadata"]["generations"]
    journal = tmp_path / "shared.jsonl"
    export = tmp_path / "pairs.jsonl"
    for kind in ("ordinary", "combined"):
        compact = shared.compact_answer(compact, journal, export, kind=kind)

    class Unused(dict):
        pass

    opens = []
    alive = WeakValueDictionary()

    def entries(path):
        opens.append(path)
        yield dict(samples["ordinary"], status="error", error="initial error")
        for i in range(50):
            unused = Unused(request_id=str(i))
            alive[i] = unused
            assert len(alive) <= 2
            yield unused
        for sample in samples.values():
            yield dict(sample, status="ok")

    monkeypatch.setattr(shared, "iter_jsonl", entries)
    assert shared.expand_generations(iter([compact]), export) == [original]
    assert opens == [journal]


def test_shared_exports_can_pin_different_successes_for_one_request(tmp_path):
    from copy import deepcopy

    from secpo.crsecpo.json_io import atomic_write_jsonl
    from secpo.crsecpo.shared_generations import compact_answer, expand_generations
    from test_crsecpo_training import row

    first = row()
    later = deepcopy(first)
    later["rejected"] = "An alternate museum answer<|eot_id|>"
    later["pair_metadata"]["generations"]["ordinary"]["response"]["text"] = later["rejected"]
    journal, export = tmp_path / "ordinary.jsonl", tmp_path / "pairs.jsonl"
    samples = [record["pair_metadata"]["generations"]["ordinary"] for record in (first, later)]
    atomic_write_jsonl((dict(sample, status="ok", attempt=i) for i, sample in enumerate(samples, 1)), journal)
    stored = [compact_answer(record, journal, export) for record in (first, later)]
    assert expand_generations(stored, export) == [first, later]
    from secpo.crsecpo.response_history import compact_attempts

    attempts = [dict(sample, status="ok") for sample in samples]
    atomic_write_jsonl([compact_attempts(attempts[-1], attempts)], journal)
    assert expand_generations(stored, export) == [first, later]


@pytest.mark.parametrize("backend,budget,context,reserve,expected", [
    ("vllm", 4, 4096, 1024, 4), ("vllm", 4096, 4096, 1024, 3072),
    ("vllm", 256, 200, 199, 1), ("vllm", 1024, 512, 512, None), ("hf", 7, 2, 9, 7),
])
def test_held_out_budget_used_by_config_and_repair(tmp_path, backend, budget, context, reserve, expected):
    repo = Path(__file__).resolve().parents[1]
    script = repo / "scripts/experiment/_make_eval_config.py"
    env = dict(os.environ, EVAL_BACKEND=backend, REPAIR_MAX_NEW_TOKENS=str(budget),
               PAIRS_MAX_LEN=str(context), REPAIR_PROMPT_RESERVE=str(reserve), PAIRS_GPU_MEM="0.9",
               REPO_ROOT=str(repo), EVAL_DIR=str(tmp_path), CFG_DIR=str(tmp_path), CK="base",
               MODEL_ID="m", TOKENIZER_ID="m", MODEL_REVISION="a"*40, TOKENIZER_REVISION="a"*40,
               REPAIR_JUDGE_TOKENS="100", SEED="42", OUT=str(tmp_path / "config.json"))
    printed = subprocess.run([sys.executable, script, "--common-budget"], env=env, text=True, capture_output=True)
    if expected is None:
        assert printed.returncode != 0 and "REPAIR_PROMPT_RESERVE" in printed.stderr
        return
    assert int(printed.stdout) == expected
    for mode in ("normal", "repair"):
        subprocess.run([sys.executable, script], env={**env, "MODE": mode}, check=True, capture_output=True)
        assert json.loads(Path(env["OUT"]).read_text())["generation"]["max_new_tokens"] == expected


@pytest.mark.parametrize("context,expected", [(8192, 4096), (4096, 3072)])
def test_inline_validation_shares_fresh_eval_budget_and_pins_existing_training_config(tmp_path, context, expected):
    repo = Path(__file__).resolve().parents[1]
    scripts = repo / "scripts/experiment"
    env = dict(os.environ, REPO_ROOT=str(repo), EVAL_DIR=str(tmp_path), CFG_DIR=str(tmp_path), CK="sft",
               OUT=str(tmp_path / "eval.json"), EVAL_BACKEND="vllm", PAIRS_GPU_MEM="0.9", PAIRS_MAX_LEN=str(context),
               REPAIR_MAX_NEW_TOKENS="4096", REPAIR_PROMPT_RESERVE="1024", OPENAI_JUDGE_MODEL="",
               MODEL_ID="m", MODEL_REVISION="a"*40, TOKENIZER_ID="m", TOKENIZER_REVISION="a"*40,
               TRAIN_OUT="train", FROZEN_DIR="frozen", PAIRS_DIR="pairs", VAL_CANDIDATES="validation",
               SAVE_STEPS="6", SEED="42", VALIDATION_JUDGE_STEPS="6", VALIDATION_JUDGE_BATCH_SIZE="32",
               TRAIN_BATCH="1", GRAD_ACCUM="64")
    train = [sys.executable, scripts / "_make_train_config.py"]
    subprocess.run(train, env=env, check=True, capture_output=True)
    subprocess.run([sys.executable, scripts / "_make_eval_config.py"], env=env, check=True, capture_output=True)
    path = tmp_path / "train_experiment.json"
    saved = json.loads(path.read_bytes())
    evaluation = json.loads(Path(env["OUT"]).read_bytes())
    assert saved["validation_judge_config"]["generation"] == evaluation["generation"]
    assert evaluation["generation"]["max_new_tokens"] == expected
    assert saved["max_length"] == 4096

    # Emulate an existing 1024-token run, including its actual saved sampling settings.
    saved["validation_judge_config"]["generation"].update(max_new_tokens=1024, top_p=0.9)
    prior = (json.dumps(saved, indent=2) + "\n").encode()
    path.write_bytes(prior)
    subprocess.run(train, env={**env, "REPAIR_MAX_NEW_TOKENS": "512"}, check=True, capture_output=True)
    assert path.read_bytes() == prior


@pytest.mark.parametrize("distinct", [False, True])
def test_generated_configs_use_selected_device_and_respect_the_local_judge(tmp_path, distinct):
    from secpo.crsecpo.evaluation import _hash

    repo = Path(__file__).resolve().parents[1]
    config_dir = tmp_path / "configs"
    config_dir.mkdir()
    shutil.copyfile(repo / "configs/train_crsecpo_llama31.json", config_dir / "train_crsecpo_llama31.json")
    template = json.loads((repo / "configs/crsecpo_evaluation.json").read_text())
    if distinct:
        template["judge_model"] = dict(template["model"], model_id="explicit-judge")
        template["judge_device"] = "cuda:1"
    (config_dir / "crsecpo_evaluation.json").write_text(json.dumps(template))
    selected = dict(model_id="local-tiny", model_revision="a"*40, tokenizer_id="local-tiny", tokenizer_revision="a"*40)
    if distinct:
        selected.update(tokenizer_id="other-tokenizer", tokenizer_revision="b"*40)
    env = dict(os.environ, REPO_ROOT=str(tmp_path), CFG_DIR=str(config_dir), CK="base",
               OUT=str(config_dir / "eval_base.json"), EVAL_DIR=str(tmp_path / "eval"), MODE="normal",
               DEVICE="cpu", MODEL_ID=selected["model_id"], MODEL_REVISION=selected["model_revision"],
               TOKENIZER_ID=selected["tokenizer_id"], TOKENIZER_REVISION=selected["tokenizer_revision"],
               OPENAI_JUDGE_MODEL="", SEED="42", TRAIN_OUT="train", FROZEN_DIR="frozen", PAIRS_DIR="pairs",
               VAL_CANDIDATES="val", SAVE_STEPS="2", VALIDATION_JUDGE_STEPS="1", VALIDATION_JUDGE_BATCH_SIZE="1",
               TRAIN_BATCH="1", GRAD_ACCUM="64", EVAL_BACKEND="hf", REPAIR_MAX_NEW_TOKENS="8",
               REPAIR_JUDGE_TOKENS="100")
    def generate(stage):
        command = repo / "scripts/experiment" / f"_make_{stage}_config.py"
        subprocess.run([sys.executable, command], env=env, check=True, capture_output=True)
        file = "eval_base.json" if stage == "eval" else "train_experiment.json"
        return json.loads((config_dir / file).read_text())

    train = generate("train")
    if distinct:
        assert (train["tokenizer_id"], train["tokenizer_revision"]) == ("other-tokenizer", "b"*40)
    else:
        assert "tokenizer_id" not in train and "tokenizer_revision" not in train
    for cfg in (train["validation_judge_config"], generate("eval")):
        assert cfg["model"] == selected
        assert cfg["judge_model"] == (template["judge_model"] if distinct else selected)
        assert cfg["device"] == "cpu" and cfg["judge_device"] == ("cuda:1" if distinct else "cpu")

    if not distinct:
        # Prior validation configs retained the template's unused victim and actual judge.
        old_validation = dict(template, seed=42)
        train["validation_judge_config"] = old_validation
        (config_dir / "train_experiment.json").write_text(json.dumps(train))
        assert generate("train")["validation_judge_config"] == old_validation
        # A previously evaluated custom victim can have the template's local judge.
        old_eval = dict(template, model=selected)
        applied = config_dir / "eval_base.applied.json"
        applied.write_text(json.dumps(old_eval))
        result = generate("eval")
        assert (result["judge_model"], result["device"]) == (template["judge_model"], "cuda")
        applied.unlink()
        protocol = {"checkpoints": {"base": {"model": selected}}, "judge": {"model": template["judge_model"]},
                    "generation_config": {"max_new_tokens": 12}}
        protocol["protocol_sha256"] = _hash(protocol)
        history = tmp_path / "eval/base"
        history.mkdir(parents=True)
        (history / "protocol.json").write_text(json.dumps(protocol))
        result = generate("eval")
        assert result["judge_model"] == template["judge_model"] and result["generation"]["max_new_tokens"] == 12
        env["CK"] = "sft"
        env["BASE_EVAL_DIR"] = str(history)
        applied.write_text(json.dumps(old_eval))
        (config_dir / "train_experiment.json").unlink()
        for cfg in (generate("train")["validation_judge_config"], generate("eval")):
            assert cfg["model"] == selected and cfg["judge_model"] == template["judge_model"]
            assert cfg["device"] == cfg["judge_device"] == "cuda"
        env["OPENAI_JUDGE_MODEL"] = "different-api-judge"
        for cfg in (generate("train")["validation_judge_config"], generate("eval")):
            assert cfg["model"] == selected and cfg["judge_model"] == {"provider": "openai", "model": "different-api-judge"}


@pytest.mark.parametrize(("controls", "keep_checkpoints"), [("0", "1"), ("1", "1"), ("1", "0")])
def test_completed_resume_checks_durable_variants_and_releases_only_verified_local_copies(
        tmp_path, controls, keep_checkpoints):
    root, local = tmp_path / "drive/MyDrive/results", tmp_path / "local"
    for label in ("base", "v0", "v1", "v2", "v3", "v4"):
        run = root / f"{label}_42"
        run.mkdir(parents=True)
        for name in ("run_complete", "storage_finalized"):
            (run / name).touch()
        if label != "base":
            (run / "adapter_cleanup_complete").touch()
    base = root / "base_42"
    (base / "sweep_complete").touch()
    (base / f"rejections_ready_{REJECTED_PROMPT_VERSION}").touch()
    # The completion marker can be synced just before the local base is evicted.
    shutil.copytree(base, local / "base_42")
    (root / "v0_42/example").write_text("original")
    shutil.copytree(root / "v0_42", local / "v0_42")
    checkpoint_dir = root / "v0_42/checkpoints/sft/checkpoint-2"
    checkpoint_dir.mkdir(parents=True)
    (checkpoint_dir / "retained").write_text("fixture checkpoint")
    shutil.copytree(checkpoint_dir, local / "v0_42/checkpoints/sft/checkpoint-2")
    receipt = root / "v0_42/adapter_cleanup_complete"
    initial = receipt.stat().st_mtime_ns
    repo = Path(__file__).resolve().parents[1]
    script = tmp_path / "scripts/experiment/run_prompt_sweep.sh"
    script.parent.mkdir(parents=True)
    shutil.copyfile(repo / "scripts/experiment/run_prompt_sweep.sh", script)
    (script.parent / "06_train_v0_controls.sh").write_text('test -f "$1/base_42/sweep_complete"\n')
    (script.parent / "07_validate_checkpoints.sh").write_text(
        'set -eu\ntest "$2" = --base-only\ntest "$WORK" = "$1/checkpoint_validation_42"\n'
        'touch "$1/inline-base-checked"\n')
    env = {**os.environ, "WORK": str(root), "SWEEP_LOCAL_ROOT": str(local), "OPENAI_API_KEY": "",
           "CRSECPO_V0_CONTROLS": controls, "CRSECPO_KEEP_CHECKPOINTS": keep_checkpoints,
           "CRSECPO_DEFER_VALIDATION": "0", "PYTHONPATH": str(repo / "src"),
           "PATH": str(Path(sys.executable).parent) + os.pathsep + os.environ["PATH"]}

    def resume():
        return subprocess.run(["bash", script, "--resume", "42"], capture_output=True, text=True, env=env)

    (root / "v4_42").rename(tmp_path / "moved_variant")
    missing = resume()
    assert missing.returncode and "v4_42" in missing.stderr
    assert (local / "v0_42/example").read_text() == "original"
    (tmp_path / "moved_variant").rename(root / "v4_42")
    (local / "v0_42/example").write_text("changed")
    divergent = resume()
    assert divergent.returncode and "Drive copy is verified" in divergent.stderr
    assert (local / "v0_42/example").read_text() == "changed"
    (local / "v0_42/example").write_text("original")
    assert resume().returncode == 0
    assert (root / "inline-base-checked").is_file()
    assert not (local / "base_42").exists()
    assert (base / "sweep_complete").is_file()
    assert not (local / "v0_42").exists()
    assert receipt.stat().st_mtime_ns == initial
    assert (checkpoint_dir / "retained").read_text() == "fixture checkpoint"


def test_hosted_eval_budgets_survive_interrupted_applied_config_and_warm_write(tmp_path):
    from secpo.crsecpo.evaluation import _hash

    repo = Path(__file__).resolve().parents[1]
    script = repo / "scripts/experiment/_make_eval_config.py"
    output = tmp_path / "config.json"
    env = dict(os.environ, EVAL_BACKEND="hf", OPENAI_JUDGE_MODEL="fixture-judge",
               REPAIR_MAX_NEW_TOKENS="256", REPAIR_JUDGE_TOKENS="400", REPO_ROOT=str(repo),
               EVAL_DIR=str(tmp_path), CFG_DIR=str(tmp_path), CK="base", SEED="42", OUT=str(output),
               MODEL_ID="m", TOKENIZER_ID="m", MODEL_REVISION="a"*40, TOKENIZER_REVISION="a"*40)

    def generate(mode="normal"):
        subprocess.run([sys.executable, script], env={**env, "MODE": mode}, check=True, capture_output=True)
        return json.loads(output.read_bytes())

    cfg = generate()
    assert cfg["judge_max_completion_tokens"] == 400
    first = output.stat()
    assert generate() == cfg and output.stat().st_ino == first.st_ino and output.stat().st_mtime_ns == first.st_mtime_ns
    (tmp_path / "eval_base.applied.json").write_text(json.dumps(cfg))
    protocol = {"checkpoints": {"base": {"model": cfg["model"]}}, "judge": {"model": cfg["judge_model"]},
                "generation_config": {"max_new_tokens": 200}, "judge_max_completion_tokens": 300}
    protocol["protocol_sha256"] = _hash(protocol)
    (tmp_path / "base").mkdir()
    (tmp_path / "base/protocol.json").write_text(json.dumps(protocol))
    warm = generate()
    assert (warm["generation"]["max_new_tokens"], warm["judge_max_completion_tokens"]) == (200, 300)
    (tmp_path / "eval_base.applied.json").unlink()
    assert generate() == warm
    repaired = generate("repair")
    assert (repaired["generation"]["max_new_tokens"], repaired["judge_max_completion_tokens"]) == (256, 400)


def test_new_variant_must_match_the_seed_splits_before_generation(tmp_path):
    repo = Path(__file__).resolve().parents[1]
    script = repo / "scripts/experiment/config.sh"
    splits = tmp_path / "split"
    splits.mkdir()
    for split in ("train", "validation", "test"):
        (splits / f"{split}.jsonl").write_text('{"fixture":1}\n')
    base = tmp_path / "base_12"
    marker = base / "split_identity.json"
    env = {**os.environ, "REPO_ROOT": str(repo), "SPLIT_DIR": str(splits), "DRIVE_BACKUP": "",
           "CRSECPO_BASE_SPLIT_IDENTITY": str(marker),
           "PATH": str(Path(sys.executable).parent) + os.pathsep + os.environ["PATH"]}

    def configure(path):
        return subprocess.run(["bash", "-c", 'source "$1"', "--", script],
                              env={**env, "WORK": str(path)}, capture_output=True, text=True)

    assert configure(base).returncode == configure(tmp_path / "v0_12").returncode == 0
    (splits / "train.jsonl").write_text('{"fixture":2}\n')
    next_variant = tmp_path / "v1_12"
    failed = configure(next_variant)
    assert failed.returncode != 0 and "saved baseline" in failed.stderr
    assert not next_variant.exists()
