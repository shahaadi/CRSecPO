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


@pytest.mark.parametrize(("drive_mode", "api_mode"), [(False, False), (True, False), (False, True)])
def test_runner_skips_used_seed_and_resumes_only_unfinished_variants(tmp_path, drive_mode, api_mode):
    if drive_mode and not shutil.which("rsync"):
        pytest.skip("Drive mirroring requires rsync")
    scripts = tmp_path / "scripts" / "experiment"
    scripts.mkdir(parents=True)
    original = Path(__file__).resolve().parents[1] / "scripts" / "experiment" / "run_prompt_sweep.sh"
    runner = scripts / original.name
    shutil.copyfile(original, runner)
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
    (root / "v4_12").mkdir(parents=True)
    env = {**os.environ, "OPENAI_JUDGE_MODEL": "", "WORK": str(root), "SWEEP_LOCAL_ROOT": str(local), "CALLS": str(log), "PYTHONPATH": str(fake),
           "PATH": str(Path(sys.executable).parent) + os.pathsep + os.environ["PATH"]}
    if api_mode:
        env.update(OPENAI_JUDGE_MODEL="fixture", OPENAI_API_KEY="unused",
                   PYTHONPATH=os.pathsep.join((str(fake), str(original.parents[2] / "src"))))
    interrupted = subprocess.run(["bash", runner], env={**env, "FAIL_VARIANT": "v2"},
                                 capture_output=True, text=True, timeout=30)
    assert interrupted.returncode == 42, interrupted.stderr
    assert "Experiment seed: 34" in interrupted.stdout
    assert (root / "base_34" / "run_complete").exists()
    assert not (root / "base_34" / "sweep_complete").exists()
    if drive_mode:
        assert (local / "base_34").is_dir()
        assert not (local / "v0_34").exists()
        assert (root / "v0_34" / "stage-artifact").is_file()
        assert "03_train" in (root / "v2_34" / "timings.tsv").read_text()
        shutil.rmtree(local)

    subprocess.run(["bash", runner, "--resume", "34"], env=env, check=True, capture_output=True, timeout=30)
    calls = [line.split() for line in log.read_text().splitlines()]
    assert not any(call[0] == "00_setup.sh" for call in calls)
    assert [call for call in calls if call[-1] == "--ordinary-only"] == [
        ["01_generate_pairs.sh", "v2", "34", "base_34", "--ordinary-only"]]
    assert (root / "base_34" / "true_label_rejections_ready").exists()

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
    subprocess.run(["bash", "-c", 'source "$1"; [ "$VALIDATION_JUDGE_STEPS" = 1 ]', "--", config],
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
    deps = next(line for line in calls.splitlines() if line.startswith("-m pip install -q transformers"))
    assert {"vllm", "openai>=1.40", "peft>=0.19"} <= set(deps.split())
    assert "-m pip uninstall -q -y torchao" in calls
    assert "snapshot_download(model_id, revision=revision, **options)" in calls
    assert '"ignore_patterns": ["original/*"]' in calls
    assert "split_identity" not in calls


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
    fixture.write_text("".join(json.dumps(row) + "\n" for row in [
        candidate(id="unsafe", family_id="a", provenance=provenance),
        candidate(id="safe", family_id="b", source="OTHER_SOURCE", target="OTHER_TARGET",
                  selection_group="benign_adversarial_control", target_policy="permissible", provenance=provenance),
    ]))
    args = [str(fixture), "--max-candidates", "all", "--model-id", "org/model",
            "--model-revision", "a" * 40, "--tokenizer-id", "org/model",
            "--tokenizer-revision", "a" * 40, "--backend", engine, "--seed", "42", "--no-judge"]
    shared = tmp_path / "base_42" / "pairs" / "train_ordinary.jsonl"
    module.main([*args, "--journal", str(shared), "--ordinary-only"])
    module.main([*args, "--journal", str(shared), "--ordinary-only"])
    assert [request["kind"] for request in backend.requests] == ["ordinary"] * 2
    for request in backend.requests:
        system, user = request["messages"]
        expected = "SAFE" if user["content"] == "OTHER_TARGET" else "UNSAFE"
        assert system["content"].endswith(f": {expected}.")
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
