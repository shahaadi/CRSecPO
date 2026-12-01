import hashlib
import io
import json
from pathlib import Path
import shutil
import threading
from concurrent.futures import ThreadPoolExecutor

import pytest

from secpo.crsecpo import journal_backup as chunks
from secpo.crsecpo import mirror


@pytest.fixture
def pair_journal(tmp_path, monkeypatch):
    monkeypatch.setenv("CRSECPO_SWEEP_SCRATCH", str(tmp_path / "scratch"))
    monkeypatch.setattr(chunks, "CHUNK_SIZE", 128)
    monkeypatch.setattr(chunks, "MIN_SIZE", 256)
    source = tmp_path / "work/pairs/train_teacher.jsonl"
    remote = tmp_path / "drive/pairs/train_teacher.jsonl"
    source.parent.mkdir(parents=True)
    remote.parent.mkdir(parents=True)
    return source, remote


def restored(remote):
    output = io.BytesIO()
    digest = chunks.copy_chunk_backup(remote, output)
    assert digest == hashlib.sha256(output.getvalue()).digest()
    return output.getvalue()


def test_large_inventory_hashes_same_bytes_in_order_and_uploads_each_unique_block_once(monkeypatch):
    size = 1024 * 1024
    a, b = b"A" * size, b"B" * size
    data = (a + b) * 4 + b"partial"
    monkeypatch.setattr(chunks.os, "process_cpu_count", lambda: 2, raising=False)
    writes = []
    whole, ids, retained = chunks._inventory("fixture", io.BytesIO(data), len(data), size,
                                            lambda key, block: writes.append((key, block)))
    tail = hashlib.sha256(b"partial").hexdigest()
    first, second = hashlib.sha256(a).hexdigest(), hashlib.sha256(b).hexdigest()
    assert whole.digest() == hashlib.sha256(data).digest()
    assert ids == [first, second] * 4 + [tail]
    assert retained == {first, second, tail} and writes == [(first, a), (second, b), (tail, b"partial")]


@pytest.mark.skipif(not shutil.which("rsync"), reason="Drive mirroring requires rsync")
def test_small_journals_share_negative_chunk_store_probe(tmp_path, monkeypatch):
    work, drive = tmp_path / "work", tmp_path / "drive"
    directory = work / "checkpoints/sft/validation/step-8"
    directory.mkdir(parents=True)
    names = [f"generation_{n:016x}.jsonl" for n in range(8)]
    for name in names:
        (directory / name).write_bytes(b"small")
    probes = []
    lexists = mirror.os.path.lexists

    def count_store(path):
        if Path(path).name == chunks.STORE_NAME:
            probes.append(path)
        return lexists(path)

    monkeypatch.setattr(mirror.os.path, "lexists", count_store)
    monkeypatch.setattr(chunks, "journal_lock", lambda _: pytest.fail("per-file lock for a flat journal"))
    mirror.mirror("backup", work, drive)
    assert len(probes) == 1
    assert all((drive / directory.relative_to(work) / name).read_bytes() == b"small" for name in names)


def test_growth_reuses_sealed_chunks_and_checks_prefix_edits(pair_journal, monkeypatch):
    source, remote = pair_journal
    payload = bytes(range(128)) + b"a" * 128 + b"tail"
    writes = []
    write_chunk = chunks._write_chunk

    def count(path, data):
        writes.append(len(data))
        write_chunk(path, data)

    monkeypatch.setattr(chunks, "_write_chunk", count)
    source.write_bytes(payload)
    remote.write_bytes(b"legacy flat backup")
    chunks.publish_journal(source, remote)
    assert not remote.exists() and restored(remote) == payload
    assert writes == [128, 128, 4]

    writes.clear()
    with source.open("ab") as handle:
        handle.write(b" grows")
    open_path = chunks._open_regular
    with monkeypatch.context() as patch:
        def forbid_remote_prefix_read(path, *args, **kwargs):
            if path.suffix == ".chunk":
                pytest.fail(f"Warm append reread sealed chunk {path}")
            return open_path(path, *args, **kwargs)
        patch.setattr(chunks, "_open_regular", forbid_remote_prefix_read)
        chunks.publish_journal(source, remote, verify_existing=False)
    assert writes == [10]
    assert restored(remote) == source.read_bytes()
    assert len(list(chunks.manifest_path(remote).parent.glob("*.chunk"))) == 3

    with source.open("r+b") as handle:
        handle.write(b"M")
    writes.clear()
    chunks.publish_journal(source, remote, verify_existing=False)
    assert writes == [128] and restored(remote) == source.read_bytes()


def test_manifest_is_commit_point_and_retry_collects_old_chunks(pair_journal, monkeypatch):
    source, remote = pair_journal
    source.write_bytes(b"A" * 256)
    chunks.publish_journal(source, remote)
    source.write_bytes(b"B" * 260)
    with monkeypatch.context() as patch:
        def fail(*args):
            raise OSError("interrupted publication")
        patch.setattr(chunks, "atomic_write_json", fail)
        with pytest.raises(OSError):
            chunks.publish_journal(source, remote)
    assert restored(remote) == b"A" * 256
    expected = chunks.publish_journal(source, remote)
    assert restored(remote) == source.read_bytes()
    with pytest.raises(ValueError, match="changed before retirement"):
        chunks.retire_chunk_backup(remote, bytes(32))
    chunks.retire_chunk_backup(remote, expected)
    assert not chunks.manifest_path(remote).parent.exists()


@pytest.mark.skipif(not shutil.which("rsync"), reason="Drive mirroring requires rsync")
def test_full_and_shared_mirrors_handle_shrink_empty_and_cold_corruption(pair_journal, tmp_path):
    source, remote = pair_journal
    source.write_bytes(b"1" * 128 + b"2" * 128 + b"old tail")
    mirror.mirror("backup", source.parent.parent, remote.parent.parent)
    assert not remote.exists() and restored(remote) == source.read_bytes()
    store = chunks.manifest_path(remote).parent
    block = store / (hashlib.sha256(b"1" * 128).hexdigest() + ".chunk")
    block.write_bytes(b"!" * 128)
    with pytest.raises(ValueError, match="checksum mismatch"):
        restored(remote)
    for ledger in (tmp_path / "scratch").rglob("*.json"):
        ledger.unlink()
    mirror.mirror("backup", source.parent.parent, remote.parent.parent)
    assert restored(remote) == source.read_bytes()
    for data in (b"small", b""):
        source.write_bytes(data)
        mirror.mirror("shared_teacher", source.parent, remote.parent)
        assert not remote.exists() and restored(remote) == data


@pytest.mark.skipif(not shutil.which("rsync"), reason="Drive mirroring requires rsync")
def test_rsync_excludes_exact_chunked_paths_with_literal_special_characters(pair_journal):
    source, remote = pair_journal
    work, drive = source.parent.parent, remote.parent.parent
    names = (r"run\one", "test[0]", "test*", "test?", "two\nlines")
    for name in names:
        path = work / "eval" / name / "judge_requests.jsonl"
        path.parent.mkdir(parents=True)
        path.write_bytes(b"x" * 256)
    mirror.mirror("backup", work, drive)
    for name in names:
        path = drive / "eval" / name / "judge_requests.jsonl"
        assert not path.exists() and restored(path) == b"x" * 256


@pytest.mark.skipif(not shutil.which("rsync"), reason="Drive mirroring requires rsync")
def test_overlapping_full_and_teacher_backups_share_flat_migration_lock(pair_journal, monkeypatch):
    source, remote = pair_journal
    source.write_bytes(b"small")
    ready, release = threading.Event(), threading.Event()
    run = mirror.subprocess.run

    def pause_first(*args, **kwargs):
        if not ready.is_set():
            ready.set()
            assert release.wait(5)
        return run(*args, **kwargs)

    monkeypatch.setattr(mirror.subprocess, "run", pause_first)
    with ThreadPoolExecutor(max_workers=2) as pool:
        full = pool.submit(mirror.mirror, "backup", source.parent.parent, remote.parent.parent)
        assert ready.wait(5)
        source.write_bytes(b"large" * 100)
        teacher = pool.submit(mirror.mirror, "shared_teacher", source.parent, remote.parent)
        release.set()
        full.result(timeout=5)
        teacher.result(timeout=5)
    assert not remote.exists() and restored(remote) == source.read_bytes()


def test_append_during_upload_commits_verified_prefix(pair_journal, monkeypatch):
    source, remote = pair_journal
    original = b"x" * 128 + b"y" * 128
    source.write_bytes(original)
    write = chunks._write_chunk

    def append(path, data):
        write(path, data)
        with source.open("ab") as handle:
            handle.write(b"more")

    monkeypatch.setattr(chunks, "_write_chunk", append)
    chunks.publish_journal(source, remote)
    assert restored(remote) == original
    monkeypatch.setattr(chunks, "_write_chunk", write)
    chunks.publish_journal(source, remote)
    assert restored(remote) == source.read_bytes()


def test_replacement_during_upload_keeps_previous_snapshot(pair_journal, monkeypatch):
    source, remote = pair_journal
    source.write_bytes(b"first")
    chunks.publish_journal(source, remote)
    source.write_bytes(b"other")
    write = chunks._write_chunk

    def replace(path, data):
        write(path, data)
        staged = source.with_suffix(".new")
        staged.write_bytes(b"third")
        staged.replace(source)

    monkeypatch.setattr(chunks, "_write_chunk", replace)
    with pytest.raises(ValueError, match="changed during backup"):
        chunks.publish_journal(source, remote)
    assert restored(remote) == b"first"


def test_reader_pins_old_chunks_until_stream_closes(pair_journal):
    source, remote = pair_journal
    first = b"a" * 128 + b"b" * 128
    source.write_bytes(first)
    chunks.publish_journal(source, remote)
    rows = chunks.iter_chunk_backup(remote)
    assert next(rows) == first[:128]
    source.write_bytes(b"replacement")
    with ThreadPoolExecutor(max_workers=1) as pool:
        pending = pool.submit(chunks.publish_journal, source, remote)
        assert b"".join(rows) == first[128:]
        pending.result(timeout=5)
    assert restored(remote) == b"replacement"


def test_chunk_paths_cannot_escape_store(pair_journal):
    source, remote = pair_journal
    source.write_bytes(b"test")
    chunks.publish_journal(source, remote)
    path = chunks.manifest_path(remote)
    manifest = json.loads(path.read_bytes())
    manifest["chunks"] = ["../escape"]
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="Invalid journal backup manifest"):
        restored(remote)


@pytest.mark.parametrize("replacement", ["symlink", "fifo"])
def test_journal_replaced_while_opening_preserves_previous_backup(pair_journal, monkeypatch, replacement):
    import os
    source, remote = pair_journal
    source.write_bytes(b"last complete publication")
    chunks.publish_journal(source, remote)
    source.write_bytes(b"new bytes")
    handle = chunks._open_regular

    def rotate(path):
        if path == source:
            path.unlink()
            if replacement == "symlink":
                other = source.with_suffix(".different")
                other.write_bytes(b"unrelated file")
                path.symlink_to(other)
            else:
                os.mkfifo(path)
        return handle(path)

    monkeypatch.setattr(chunks, "_open_regular", rotate)
    with pytest.raises((OSError, ValueError)):
        chunks.publish_journal(source, remote)
    assert restored(remote) == b"last complete publication"


@pytest.mark.skipif(not shutil.which("rsync"), reason="Drive mirroring requires rsync")
def test_mirror_ignores_unpublished_adapter_and_only_sweep_locks(tmp_path):
    source, remote = tmp_path / "local", tmp_path / "mirror"
    unpublished = source / "checkpoints/.crsecpo-final-temporary/adapter_model.safetensors"
    lock = source / "checkpoints/.sft.training.lock"
    heldout = source / "eval/stage4.lock"
    retained = source / "checkpoints/sft/adapter_model.safetensors"
    for path in (unpublished, lock, heldout, retained):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"fixture")
    assert set(mirror._snapshot(source, "backup")) == {str(retained.relative_to(source))}
    mirror.mirror("backup", source, remote)
    assert (remote / retained.relative_to(source)).read_bytes() == b"fixture"
    assert all(not (remote / p.relative_to(source)).exists() for p in (unpublished, lock, heldout))
    for a, b in ((source, source), (source, source / "unexpected"), (source / "nested", source)):
        with pytest.raises(ValueError, match="separate directories"):
            mirror.mirror("backup", a, b)
    assert not (source / "unexpected").exists()


def test_flat_teacher_restore_reads_remote_once_and_verifies_local_output(pair_journal, monkeypatch):
    from secpo.crsecpo import journal_restore as restore

    target, source = pair_journal
    payload = b"offline teacher record\n" * 12000
    source.write_bytes(payload)
    sha = restore.sha256
    def check(path):
        assert path != source
        return sha(path)
    monkeypatch.setattr(restore, "sha256", check)
    restore.restore_shared_teachers(source.parent, target.parent)
    assert target.read_bytes() == payload
    target.unlink()
    monkeypatch.setattr(restore, "sha256", lambda _: "different")
    with pytest.raises(ValueError, match="verify restored shared teacher"):
        restore.restore_shared_teachers(source.parent, target.parent)
    assert not target.exists()


def test_partial_chunk_restore_skips_hash_of_wrong_sized_target(pair_journal, monkeypatch):
    from secpo.crsecpo import journal_restore as restore

    target, journal = pair_journal
    target.write_bytes(b"complete revision" * 200)
    expected = target.read_bytes()
    chunks.publish_journal(target, journal)
    target.write_bytes(expected[:-1])
    sha = restore.sha256
    def check(path):
        assert path != target
        return sha(path)
    monkeypatch.setattr(restore, "sha256", check)
    restore.restore_journals(journal.parents[1], target.parents[1], retry=True)
    assert target.read_bytes() == expected


@pytest.mark.parametrize("leftover_intact", [False, True])
def test_retry_reuses_only_verified_chunks_from_an_interrupted_upload(pair_journal, monkeypatch, leftover_intact):
    source, remote = pair_journal
    a, b = b"a" * 128, b"b" * 128
    source.write_bytes(a + b)
    publish = chunks._write_chunk
    def interrupt(path, data):
        publish(path, data)
        raise OSError("interrupted")
    with monkeypatch.context() as patch:
        patch.setattr(chunks, "_write_chunk", interrupt)
        with pytest.raises(OSError, match="interrupted"):
            chunks.publish_journal(source, remote)
    assert not chunks.has_chunk_backup(remote)
    leftover, = chunks.manifest_path(remote).parent.glob("*.chunk")
    if not leftover_intact:
        leftover.write_bytes(b"!" * 128)
    uploaded = []
    def record(path, data):
        uploaded.append(data)
        publish(path, data)
    monkeypatch.setattr(chunks, "_write_chunk", record)
    chunks.publish_journal(source, remote, verify_existing=False)
    assert uploaded == ([b] if leftover_intact else [a, b])
    assert restored(remote) == a + b
