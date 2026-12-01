import json
import shutil

import pytest

from secpo.crsecpo.inference import JournalBackend, JournalStateError
from secpo.crsecpo.json_io import load_jsonl
from secpo.crsecpo.sweep_storage import archive_journals, complete_checkpoints, prune_checkpoints


def _checkpoint(root, step, *, complete=True):
    directory = root / f"checkpoint-{step}"
    directory.mkdir(parents=True)
    for name in ("trainer_state.json", "optimizer.pt", "scheduler.pt", "rng_state.pth",
                 "adapter_config.json", "adapter_model.safetensors"):
        if complete or name != "rng_state.pth":
            (directory / name).write_text("test state")
    (directory / "trainer_state.json").write_text(json.dumps({"global_step": step, "max_steps": 12}))
    return directory


def test_retention_keeps_two_complete_checkpoints_and_final_adapter(tmp_path):
    work, drive = tmp_path / "work", tmp_path / "drive"
    for step in (2, 4, 8, 10, 12):
        _checkpoint(work, step, complete=step != 12)
    final = work / "adapter_model.safetensors"
    final.write_text("final")
    shutil.copytree(work, drive)
    _checkpoint(drive, 0)
    assert [p.name for p in complete_checkpoints(work)] == ["checkpoint-10", "checkpoint-8", "checkpoint-4", "checkpoint-2"]
    prune_checkpoints(work, drive)
    for root in (work, drive):
        assert [p.name for p in complete_checkpoints(root)] == ["checkpoint-10", "checkpoint-8"]
        assert (root / final.name).read_text() == "final"


def test_retention_does_not_delete_old_drive_checkpoint_until_newest_is_backed_up(tmp_path):
    work, drive = tmp_path / "work", tmp_path / "drive"
    _checkpoint(work, 4)
    _checkpoint(work, 6)
    _checkpoint(drive, 0)
    _checkpoint(drive, 2)
    _checkpoint(drive, 4)
    with pytest.raises(ValueError, match="have not been backed up"):
        prune_checkpoints(work, drive)
    assert (drive / "checkpoint-0").is_dir()


def test_archival_keeps_per_item_results_and_reads_verified_copy(tmp_path):
    work, drive = tmp_path / "work", tmp_path / "drive"
    logs = work / "eval" / "base"
    logs.mkdir(parents=True)
    journal, results = logs / "judge_requests.jsonl", logs / "results.jsonl"
    row = b'{"example":"response"}\n'
    journal.write_bytes(row)
    results.write_bytes(row)
    shutil.copytree(work, drive)
    archive_journals(work, drive)
    archive_journals(work, drive)
    for root in (work, drive):
        source = root / journal.relative_to(work)
        assert not source.exists()
        assert load_jsonl(source) == [{"example": "response"}]
        assert (root / results.relative_to(work)).read_bytes() == row
        with pytest.raises(JournalStateError, match="Journal was archived"):
            JournalBackend(None, source)


def test_live_backup_pruning_never_removes_local_checkpoints(tmp_path):
    work, drive = tmp_path / "work", tmp_path / "drive"
    for step in (4, 6):
        _checkpoint(work, step)
    shutil.copytree(work, drive)
    _checkpoint(drive, 2)
    prune_checkpoints(work, drive, live_training=True)
    assert not (drive / "checkpoint-2").exists()
    assert [p.name for p in complete_checkpoints(work)] == ["checkpoint-6", "checkpoint-4"]


def test_regrading_finalized_run_rearchives_only_published_heldout_journals(tmp_path):
    work, drive = tmp_path / "work", tmp_path / "drive"
    relative = "eval/sft/judge_requests.jsonl"
    for root in (work, drive):
        journal = root / relative
        journal.parent.mkdir(parents=True)
        journal.write_text('{"grade":"fresh"}\n')
        (journal.parent / "results.jsonl").write_text('{"answer":"example"}\n')
    (drive / (relative + ".refs.gz")).write_bytes(b"obsolete")
    for path in ("pairs/train_teacher.jsonl", "eval/dpo.repair/judge_requests.jsonl"):
        (work / path).parent.mkdir(parents=True)
        (work / path).write_text('{"still":"active"}\n')
    archive_journals(work, drive, heldout_only=True)
    for root in (work, drive):
        assert not (root / relative).exists()
        assert not (root / (relative + ".refs.gz")).exists()
        assert load_jsonl(root / relative) == [{"grade": "fresh"}]
    assert (work / "pairs/train_teacher.jsonl").is_file()
    assert (work / "eval/dpo.repair/judge_requests.jsonl").is_file()


def test_archiving_pairs_keeps_exact_payloads_and_one_fallback_on_local_and_drive(tmp_path):
    import hashlib
    import os

    from secpo.crsecpo.artifact_versions import committed_version, read_version_file
    from secpo.crsecpo.collection_exports import read_collection_export, write_collection_exports
    from secpo.crsecpo.json_io import atomic_write_json
    from secpo.crsecpo.sweep_storage import archive_pair_exports

    work, drive = tmp_path / "work", tmp_path / "drive"
    pairs, outcomes = (work / "pairs" / f"train_{kind}.jsonl" for kind in ("pairs", "outcomes"))
    versions = []
    for number in range(4):
        write_collection_exports([{"pair": number}], [{"outcome": number}], pairs, outcomes)
        version = committed_version(pairs)
        versions.append(version)
        os.utime(version, ns=(number + 1, number + 1))
    keep = {path: read_collection_export(path, role) for role, path in (("pairs", pairs), ("outcomes", outcomes))}
    frozen = work / "frozen_train" / "train_pairs.jsonl"
    frozen.parent.mkdir()
    frozen.write_bytes(keep[pairs])
    atomic_write_json(frozen.parent / "selection_manifest.json",
                      {"output_sha256": hashlib.sha256(frozen.read_bytes()).hexdigest()})
    shutil.copytree(work, drive, ignore=shutil.ignore_patterns("*.crsecpo-versions"))

    archive_pair_exports(work, drive)
    archive_pair_exports(work, drive)
    assert sorted(path.exists() for path in versions) == [False, False, True, True]
    assert committed_version(pairs) == versions[-1]
    assert read_version_file(pairs, "pairs.jsonl", ("pairs.jsonl", "outcomes.jsonl", "record.json")) == keep[pairs]
    for version in versions[-2:]:
        assert {path.name for path in version.iterdir()} == {"pairs.jsonl.gz", "outcomes.jsonl.gz", "record.json"}
    for root in (work, drive):
        for path, role in ((pairs, "pairs"), (outcomes, "outcomes"), (frozen, "pairs")):
            archived = root / path.relative_to(work)
            assert not archived.exists() and not archived.is_symlink()
            assert archived.with_name(archived.name + ".gz").is_file()
            expected = keep[pairs] if path == frozen else keep[path]
            assert read_collection_export(archived, role) == expected
            assert read_collection_export(archived.with_name(archived.name + ".gz"), role) == expected
    assert pairs.with_name(pairs.name + ".gz").samefile(versions[-1] / "pairs.jsonl.gz")
    with pytest.raises(ValueError, match="Collection is archived"):
        write_collection_exports([{"pair": 5}], [], pairs, outcomes)


def test_pruning_results_keeps_current_and_one_fallback_but_not_symlinks(tmp_path):
    import os

    from secpo.crsecpo.artifact_versions import committed_version, publish_version, read_version_file
    from secpo.crsecpo.sweep_storage import prune_eval_publications

    parent = tmp_path / "eval" / "base"
    parent.mkdir(parents=True)
    paths = {parent / name: name for name in ("results.jsonl", "summary.json")}
    anchor = parent / "results.jsonl"
    versions = []
    for number in range(4):
        def write(stage):
            for name in paths.values():
                (stage / name).write_text(str(number))

        publish_version(anchor, paths, write)
        version = committed_version(anchor)
        versions.append(version)
        os.utime(version, ns=(number + 1, number + 1))
    unrelated = tmp_path / "other"
    unrelated.mkdir()
    (versions[-1].parent / ("a" * 64)).symlink_to(unrelated, target_is_directory=True)
    prune_eval_publications(tmp_path)
    assert [path.exists() for path in versions] == [False, False, True, True]
    assert read_version_file(anchor, "results.jsonl", paths.values()) == b"3"
    assert unrelated.exists()


def test_eval_archive_references_readable_results_and_recovers_original_bytes(tmp_path):
    import hashlib
    import json

    from secpo.crsecpo.json_io import read_jsonl_bytes
    from secpo.crsecpo.prompts import data_message

    work, drive = tmp_path / "work", tmp_path / "drive"
    directory = work / "eval" / "base"
    directory.mkdir(parents=True)
    answer = "é <[sample]>\n" + "".join(hashlib.sha256(str(i).encode()).hexdigest() for i in range(150))
    results = directory / "results.jsonl"
    results.write_text(json.dumps({"answer": answer + "<eot>"}, ensure_ascii=False) + "\n")
    generation = directory / "generation_00.jsonl"
    judge = directory / "judge_requests.jsonl"
    message = data_message(target="sample prompt", anonymous_answer=answer)
    generation.write_text(json.dumps({"response": {"text": answer + "<eot>", "answer_text": answer}},
                                     ensure_ascii=False) + "\n")
    judge.write_text(json.dumps({"request": {"kind": "evaluation_judge", "messages": [message],
                                             "rendered_prompt": "header" + message["content"]}},
                               ensure_ascii=False) + "\n")
    originals = {path.relative_to(work): path.read_bytes() for path in (generation, judge, results)}
    shutil.copytree(work, drive)
    archive_journals(work, drive)
    archive_journals(work, drive)
    for root in (work, drive):
        for path in (generation, judge):
            relative = path.relative_to(work)
            logical = root / relative
            assert not logical.exists() and not logical.with_name(logical.name + ".gz").exists()
            assert logical.with_name(logical.name + ".refs.gz").is_file()
            assert read_jsonl_bytes(logical) == originals[relative]
        assert (root / results.relative_to(work)).read_bytes() == originals[results.relative_to(work)]
    results.write_text(json.dumps({"answer": "different"}) + "\n")
    with pytest.raises(ValueError, match="evaluation results do not match"):
        read_jsonl_bytes(judge)


def test_eviction_preserves_local_run_until_every_mirrored_file_matches(tmp_path):
    from secpo.crsecpo.sweep_storage import evict_verified

    work, drive = tmp_path / "work", tmp_path / "drive"
    scope = work / "eval" / "base"
    scope.mkdir(parents=True)
    (work / "storage_finalized").touch()
    (scope / "results.jsonl").write_text("original")
    snapshots = scope / "results.jsonl.crsecpo-versions"
    snapshots.mkdir()
    (snapshots / "local-only").write_text("not mirrored")
    shutil.copytree(work, drive, ignore=shutil.ignore_patterns("*.crsecpo-versions"))
    (scope / "results.jsonl.exports.lock").touch()
    mirrored = drive / "eval" / "base" / "results.jsonl"
    mirrored.write_text("modified")
    with pytest.raises(ValueError, match="Drive copy is verified"):
        evict_verified(work, drive)
    assert work.is_dir()
    mirrored.write_text("original")
    evict_verified(work, drive)
    assert not work.exists()
    assert mirrored.read_text() == "original"


def _finalized_adapters(tmp_path):
    import hashlib
    import json

    from secpo.crsecpo.inference import ADAPTER_IDENTITY_VERSION, adapter_content_sha256

    (tmp_path / "storage_finalized").touch()
    config = []
    for arm in ("sft", "dpo", "crsecpo"):
        directory = tmp_path / "checkpoints" / arm
        _checkpoint(directory, 8)
        (directory / "adapter_config.json").write_text("{}")
        weights = directory / "adapter_model.safetensors"
        weights.write_text("final adapter")
        state = directory / "trainer_state.json"
        state.write_text(json.dumps({"global_step": 8}))
        digest = adapter_content_sha256(directory)
        protocol = tmp_path / "eval" / arm / "protocol.json"
        protocol.parent.mkdir(parents=True)
        protocol.write_text(json.dumps({"checkpoints": {arm: {"backend_identity": {
            "adapter": {"schema_version": ADAPTER_IDENTITY_VERSION, "adapter_sha256": digest},
            "training_complete": True, "trainer_state_sha256": hashlib.sha256(state.read_bytes()).hexdigest(),
        }}}}))
        config.append((directory, weights, digest))
    return config


def test_final_adapter_is_stable_and_checkpoint_cleanup_requires_evaluated_identity(tmp_path):
    from secpo.crsecpo.inference import adapter_content_sha256
    from secpo.crsecpo.sweep_storage import make_adapter_only

    config = _finalized_adapters(tmp_path)
    config[-1][1].write_text("broken final adapter")
    with pytest.raises(ValueError, match="Final adapter evidence does not match evaluation"):
        make_adapter_only(tmp_path)
    assert all((directory / "checkpoint-8").exists() for directory, _, _ in config)
    config[-1][1].write_text("final adapter")
    make_adapter_only(tmp_path)
    make_adapter_only(tmp_path)
    for directory, weights, digest in config:
        assert weights.is_file() and not (directory / "checkpoint-8").exists()
        assert adapter_content_sha256(directory) == digest


def test_verified_eviction_reads_only_retained_artifacts(tmp_path, monkeypatch):
    from secpo.crsecpo import sweep_storage as storage

    work, drive = tmp_path / "work", tmp_path / "drive"
    work.mkdir()
    _finalized_adapters(work)
    # Old identities cover the entire checkpoint tree and must retain their files.
    legacy = work / "eval" / "dpo" / "protocol.json"
    legacy.write_text(json.dumps({"checkpoints": {"dpo": {"backend_identity": {"schema_version": "legacy"}}}}))
    shutil.copytree(work, drive)
    original_digest = storage._digest
    def check_digest(path, *args):
        if "checkpoint-8" in path.parts and "dpo" not in path.parts:
            pytest.fail(f"Redundant checkpoint read: {path}")
        return original_digest(path, *args)
    monkeypatch.setattr(storage, "_digest", check_digest)
    modern = drive / "checkpoints" / "sft"
    (modern / "adapter_model.safetensors").write_text("broken")
    with pytest.raises(ValueError, match="Final adapter evidence"):
        storage.evict_verified(work, drive, adapter_only=True)
    assert work.exists() and (modern / "checkpoint-8").is_dir()
    (modern / "adapter_model.safetensors").write_text("final adapter")
    old_optimizer = drive / "checkpoints" / "dpo" / "checkpoint-8" / "optimizer.pt"
    old_optimizer.write_text("broken")
    with pytest.raises(ValueError, match="Drive copy is verified"):
        storage.evict_verified(work, drive, adapter_only=True)
    assert work.exists() and (modern / "checkpoint-8").is_dir()
    old_optimizer.write_text("test state")
    storage.evict_verified(work, drive, adapter_only=True)
    storage.evict_verified(work, drive, adapter_only=True)
    assert not work.exists() and old_optimizer.is_file() and not (modern / "checkpoint-8").exists()


def test_resume_skips_torn_and_out_of_schedule_newer_states(tmp_path):
    good = _checkpoint(tmp_path, 4)
    broken = _checkpoint(tmp_path, 6)
    (broken / "trainer_state.json").write_text("{")
    past_end = _checkpoint(tmp_path, 8)
    (past_end / "trainer_state.json").write_text(json.dumps({"global_step": 8, "max_steps": 4}))
    assert complete_checkpoints(tmp_path) == [good]


def test_reference_archive_verifies_large_literals_in_bounded_chunks(tmp_path):
    import hashlib
    from secpo.crsecpo.eval_archive import reference_archive_sha256, write_reference_archive
    from secpo.crsecpo.json_io import logical_jsonl_sha256

    answer = "held-out answer " * 12
    (tmp_path / "results.jsonl").write_text(json.dumps({"answer": answer}) + "\n")
    journal = tmp_path / "judge_requests.jsonl"
    data = (json.dumps({"response": {"text": answer}, "other": "z" * 500000}) + "\n").encode()
    expected = hashlib.sha256(data).digest()
    journal.write_bytes(data)
    archive = journal.with_name(journal.name + ".refs.gz")
    assert write_reference_archive(journal, archive, expected)
    sizes = []
    assert reference_archive_sha256(archive, write=lambda chunk: sizes.append(len(chunk))) == expected
    assert sum(sizes) == len(data) and max(sizes) <= 65536
    journal.unlink()
    assert logical_jsonl_sha256(journal) == expected.hex()


def test_rewind_moves_local_and_backup_only_observations_out_of_active_steps(tmp_path):
    from secpo.crsecpo.sweep_storage import archive_superseded_steps
    arm, mirror = tmp_path / "work", tmp_path / "mirror"
    for root in (arm, mirror):
        for step in (1, 2):
            target = root / "validation" / f"step-{step:06}" / "old" / "results.jsonl"
            target.parent.mkdir(parents=True)
            target.write_text(f"grade {step}")
    stale = mirror / "losses/microbatches/step-000003.json"
    stale.parent.mkdir(parents=True)
    stale.write_text("old loss")
    archive_superseded_steps(arm, 1, mirror)
    archive_superseded_steps(arm, 1, mirror)
    for root in (arm, mirror):
        assert [p.name for p in (root / "validation").iterdir()] == ["step-000001"]
        saved, = root.glob("superseded-progress-*/validation/step-000002/old/results.jsonl")
        assert saved.read_text() == "grade 2"
    assert not stale.exists()
    saved, = mirror.glob("superseded-progress-*/losses/microbatches/step-000003.json")
    assert saved.read_text() == "old loss"
