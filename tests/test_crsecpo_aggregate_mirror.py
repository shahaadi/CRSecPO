import hashlib
import json
import os
import shutil

import pytest

from secpo.crsecpo.aggregate_mirror import reconcile_aggregate_mirror
from secpo.crsecpo.aggregate_results import REFERENCE_NAME, build_reference
from secpo.crsecpo.artifact_versions import committed_version, publish_version
from secpo.crsecpo.json_io import _canonical_json
from secpo.crsecpo.sweep_storage import evict_verified, prune_eval_publications


def digest(data):
    return hashlib.sha256(data).hexdigest()


def publish(directory, members):
    directory.mkdir(parents=True, exist_ok=True)
    anchor = directory / "results.jsonl"
    def stage(dest):
        for name, data in members.items():
            (dest / name).write_bytes(data)
    publish_version(anchor, {directory / name: name for name in members}, stage)
    return committed_version(anchor)


def compact_run(root, method="dpo"):
    run = root / "v1_42"
    directory = run / "aggregate"
    payload = b'{"id":1}\n'
    components = [root / "base_42/eval/base/results.jsonl", run / f"eval/{method}/results.jsonl"]
    for path in components:
        path.parent.mkdir(parents=True)
        path.write_bytes(payload)
    reference = build_reference(directory, [(p, digest(payload), digest(payload)) for p in components],
                                results_sha256=digest(payload * 2))
    encoded = _canonical_json(reference).encode()
    common = {"summary.json": b'{}', "aggregate_manifest.json": b'{}'}
    old = publish(directory, {**common, "results.jsonl": b'{"id":0}\n'})
    duplicate = publish(directory, {**common, "results.jsonl": payload * 2})
    current = publish(directory, {"summary.json": b'{}', REFERENCE_NAME: encoded,
                                  "aggregate_manifest.json": json.dumps(
                                      {"results_reference_sha256": digest(encoded)}).encode()})
    (directory / "results.jsonl").unlink()
    (run / "storage_finalized").touch()
    return run, payload * 2, (old, duplicate, current)


def flatten(run, destination):
    shutil.copytree(run.parent, destination, ignore=shutil.ignore_patterns("*.crsecpo-versions"))
    return destination / run.name


@pytest.mark.parametrize("old_differed", [False, True])
def test_full_to_compact_preserves_distinct_history_and_removes_exact_duplicate(tmp_path, old_differed):
    run, payload, versions = compact_run(tmp_path / "work")
    backup = flatten(run, tmp_path / "remote")
    raw = backup / "aggregate/results.jsonl"
    previous = b'distinct earlier result' if old_differed else payload
    raw.write_bytes(previous)
    reconcile_aggregate_mirror(run, backup)
    reconcile_aggregate_mirror(run, backup)
    assert not raw.exists()
    saved = list(raw.parent.glob("*.superseded.jsonl"))
    assert [path.read_bytes() for path in saved] == ([previous] if old_differed else [])
    prune_eval_publications(run)
    assert [p.exists() for p in versions] == [True, False, True]
    old_rows = (versions[0] / "results.jsonl").read_bytes()
    old_hash = digest(old_rows)
    evict_verified(run, backup)
    assert not run.exists()
    assert (raw.parent / f"results.{old_hash}.superseded.jsonl").read_bytes() == old_rows
    for name in ("summary.json", "aggregate_manifest.json"):
        assert (raw.parent / f"{old_hash}.{versions[0].name}.{name}").read_bytes() == b"{}"


@pytest.mark.parametrize("problem", ["missing", "rewritten", "redirected"])
def test_shared_base_checked_before_dropping_mirror_duplicate_or_local_copy(tmp_path, problem):
    run, payload, _ = compact_run(tmp_path / "work")
    backup = flatten(run, tmp_path / "remote")
    raw = backup / "aggregate/results.jsonl"
    raw.write_bytes(payload)
    base = backup.parent / "base_42/eval/base/results.jsonl"
    if problem == "rewritten":
        base.write_bytes(base.read_bytes().replace(b'1', b'2'))
    else:
        base.unlink()
        if problem == "redirected":
            base.symlink_to(run.parent / "base_42/eval/base/results.jsonl")
    with pytest.raises(ValueError):
        reconcile_aggregate_mirror(run, backup)
    with pytest.raises(ValueError):
        evict_verified(run, backup)
    assert raw.read_bytes() == payload
    assert run.exists()


def test_full_aggregate_replaces_stale_flat_descriptor_only_after_copy_is_verified(tmp_path):
    run, _, _ = compact_run(tmp_path / "work")
    directory = run / "aggregate"
    (directory / REFERENCE_NAME).unlink()
    members = {"results.jsonl": b'{"id":2}\n', "summary.json": b'{}', "aggregate_manifest.json": b'{}'}
    publish(directory, members)
    backup = flatten(run, tmp_path / "remote")
    stale = backup / "aggregate" / REFERENCE_NAME
    stale.write_text("{}")
    raw = stale.with_name("results.jsonl")
    raw.write_bytes(b'{"id":9}\n')
    with pytest.raises(ValueError, match="differs"):
        reconcile_aggregate_mirror(run, backup)
    assert stale.is_file()
    raw.write_bytes(members[raw.name])
    reconcile_aggregate_mirror(run, backup)
    assert not os.path.lexists(stale)
    assert raw.read_bytes() == members[raw.name]


def test_regrade_prunes_unreadable_reference_and_keeps_newest_readable_full_fallback(tmp_path):
    run, payload, (old, full, first_ref) = compact_run(tmp_path / "work")
    # Regrade one checkpoint, then publish the new compact result.
    directory = run / "aggregate"
    dpo = run / "eval/dpo/results.jsonl"
    dpo.write_bytes(b'{"id":3}\n')
    base = run.parent / "base_42/eval/base/results.jsonl"
    checksum = digest(base.read_bytes() + dpo.read_bytes())
    refs = build_reference(directory, [(p, digest(p.read_bytes())) for p in (base, dpo)],
                           results_sha256=checksum)
    encoded = _canonical_json(refs).encode()
    latest = publish(directory, {REFERENCE_NAME: encoded, "summary.json": b'{}',
                                 "aggregate_manifest.json": json.dumps(
                                     {"results_reference_sha256": digest(encoded)}).encode()})
    for timestamp, path in enumerate((old, full, first_ref, latest), 1):
        os.utime(path, ns=(timestamp, timestamp))
    prune_eval_publications(run)
    assert [p.exists() for p in (old, full, first_ref, latest)] == [False, True, False, True]
    assert (full / "results.jsonl").read_bytes() == payload


def test_eviction_reuses_verified_checkpoint_hash_and_rechecks_external_base(tmp_path, monkeypatch):
    from secpo.crsecpo import sweep_storage

    run, _, _ = compact_run(tmp_path / "work")
    backup = flatten(run, tmp_path / "remote")
    relative = "eval/dpo/results.jsonl"
    remote_base = backup.parent / "base_42/eval/base/results.jsonl"
    original_digest = sweep_storage._digest

    def replace_base_during_comparison(path):
        assert path != backup / relative, "mirror rows were hashed twice during eviction"
        if path == run / relative:
            remote_base.write_bytes(b'{"id":9}\n')
        return original_digest(path)

    monkeypatch.setattr(sweep_storage, "_digest", replace_base_during_comparison)
    with pytest.raises(ValueError, match="Drive artifact changed"):
        evict_verified(run, backup)
    assert run.is_dir()


@pytest.mark.parametrize("relative", ["eval/crsecpo/results.jsonl", "progress.log"])
def test_eviction_accepts_identical_drive_file_after_metadata_changes(tmp_path, monkeypatch, relative):
    from secpo.crsecpo import sweep_storage

    run, _, _ = compact_run(tmp_path / "work", method="crsecpo")
    (run / "progress.log").write_bytes(b"v0 complete\n")
    backup = flatten(run, tmp_path / "drive")
    source, remote = run / relative, backup / relative
    expected = source.read_bytes()
    original_digest = sweep_storage._digest

    def change_mirror_metadata(path, *args):
        checksum = original_digest(path, *args)
        if path == source:
            if remote.name == "progress.log":
                os.utime(remote, ns=(1_000_000_000, 1_000_000_000))
            else:
                # Aggregate verification previously recorded the result's original inode.
                replacement = remote.with_suffix(".new")
                replacement.write_bytes(expected)
                replacement.replace(remote)
        return checksum

    monkeypatch.setattr(sweep_storage, "_digest", change_mirror_metadata)
    evict_verified(run, backup)
    assert not run.exists()
    assert remote.read_bytes() == expected


def test_torn_report_is_skipped_when_choosing_readable_fallback(tmp_path):
    run, _, (old, duplicate, valid_ref) = compact_run(tmp_path / "work")
    directory = run / "aggregate"
    descriptor = (valid_ref / REFERENCE_NAME).read_bytes()
    # This generation's fingerprint is intact but a partial flat restore mixed
    # the descriptor and manifest from different publications.
    torn = publish(directory, {REFERENCE_NAME: descriptor, "summary.json": b'{}',
                               "aggregate_manifest.json": json.dumps(
                                   {"results_reference_sha256": digest(b"unrelated")}).encode()})
    current = publish(directory, {REFERENCE_NAME: descriptor, "summary.json": b'{"new":true}',
                                  "aggregate_manifest.json": (valid_ref / "aggregate_manifest.json").read_bytes()})
    for timestamp, path in enumerate((old, duplicate, valid_ref, torn, current), 1):
        os.utime(path, ns=(timestamp, timestamp))
    prune_eval_publications(run)
    assert [p.exists() for p in (old, duplicate, valid_ref, torn, current)] == [False, False, True, False, True]
