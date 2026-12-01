import os
import shutil
import subprocess
import threading
from concurrent.futures import ThreadPoolExecutor

import pytest

from secpo.crsecpo import mirror


pytestmark = pytest.mark.skipif(not shutil.which("rsync"), reason="Drive mirroring requires rsync")


@pytest.fixture(autouse=True)
def scratch(tmp_path, monkeypatch):
    monkeypatch.setenv("CRSECPO_SWEEP_SCRATCH", str(tmp_path / "scratch"))


def replace_file(path, value):
    staged = path.with_name(path.name + ".new")
    staged.write_bytes(value)
    os.utime(staged, ns=(1600000000000000000,) * 2)
    staged.replace(path)


def watch(monkeypatch):
    run, calls = subprocess.run, []

    def observed(command, **kwargs):
        calls.append((command, kwargs.get("input", b"")))
        return run(command, **kwargs)

    monkeypatch.setattr(mirror.subprocess, "run", observed)
    return calls


def test_quick_check_collision_and_public_view_do_not_reread_checkpoint(tmp_path, monkeypatch):
    source, backup = tmp_path / "work", tmp_path / "drive"
    source.mkdir()
    weights = source / "optimizer.pt"
    weights.write_bytes(b"checkpoint" * 1000)
    versions = source / "path.crsecpo-versions"
    versions.mkdir()
    for name, value in (("old", b"aaaa"), ("new", b"bbbb")):
        replace_file(versions / name, value)
    (versions / "current").symlink_to("old")
    (source / "view\nfile").symlink_to("path.crsecpo-versions/current")
    exclude = source / "test_answers.json"
    exclude.write_bytes(b"x")
    calls = watch(monkeypatch)
    mirror.mirror("backup", source, backup)
    assert len(calls) == 1 and "--checksum" not in calls[0][0]
    assert not (backup / versions.name).exists() and not (backup / exclude.name).exists()
    (versions / "current").unlink()
    (versions / "current").symlink_to("new")
    calls.clear()
    mirror.mirror("backup", source, backup)
    assert (backup / "view\nfile").read_bytes() == b"bbbb"
    assert [payload for _, payload in calls] == [b"", b"view\nfile\x00"]
    assert "--ignore-times" in calls[1][0] and "--checksum" not in calls[0][0]
    calls.clear()
    mirror.mirror("backup", source, backup)
    assert len(calls) == 1 and "--ignore-times" not in calls[0][0]
    # Losing the local ledger against an existing Drive mirror must also
    # repair public views on rsync implementations that reject -cL symlinks.
    next((tmp_path / "scratch").rglob("*.json")).unlink()
    replace_file(backup / "view\nfile", b"past")
    calls.clear()
    mirror.mirror("backup", source, backup)
    assert [payload for _, payload in calls] == [b"", b"optimizer.pt\0", b"view\nfile\0"]
    assert "--checksum" in calls[1][0] and "--ignore-times" in calls[2][0]
    assert (backup / "view\nfile").read_bytes() == b"bbbb"


def test_changed_size_uses_quick_check_and_new_names_verify_stale_mirror_files(tmp_path, monkeypatch):
    source, backup = tmp_path / "work", tmp_path / "drive"
    source.mkdir()
    replace_file(source / "growing", b"first")
    mirror.mirror("backup", source, backup)
    replace_file(source / "growing", b"first and second")
    checkpoint = source / "checkpoint-8"
    checkpoint.mkdir()
    replace_file(checkpoint / "optimizer.pt", b"new state")
    for directory, data in ((source, b"good"), (backup, b"past")):
        replace_file(directory / "new", data)
    calls = watch(monkeypatch)
    mirror.mirror("backup", source, backup)
    assert [payload for _, payload in calls] == [b"", b"new\0"]
    assert (backup / "checkpoint-8" / "optimizer.pt").read_bytes() == b"new state"
    assert (backup / "new").read_bytes() == b"good"
    assert (backup / "growing").read_bytes() == b"first and second"


def test_cold_or_interrupted_mirror_verifies_existing_bytes(tmp_path, monkeypatch):
    source, backup = tmp_path / "work", tmp_path / "drive"
    source.mkdir()
    backup.mkdir()
    for root, value in ((source, b"aaaa"), (backup, b"bbbb")):
        replace_file(root / "results", value)
    calls = watch(monkeypatch)
    mirror.mirror("backup", source, backup)
    assert "--checksum" in calls[1][0] and (backup / "results").read_bytes() == b"aaaa"
    replace_file(source / "results", b"cccc")
    with monkeypatch.context() as patch:
        def interrupted(command, **kwargs):
            raise subprocess.CalledProcessError(23, command)
        patch.setattr(mirror.subprocess, "run", interrupted)
        with pytest.raises(subprocess.CalledProcessError):
            mirror.mirror("backup", source, backup)
    calls.clear()
    mirror.mirror("backup", source, backup)
    assert "--checksum" in calls[1][0] and (backup / "results").read_bytes() == b"cccc"


def test_escaped_transfer_name_cannot_hide_stale_file(tmp_path):
    source, backup = tmp_path / "work", tmp_path / "drive"
    source.mkdir()
    replace_file(source / "stale", b"aaaa")
    mirror.mirror("backup", source, backup)
    replace_file(source / "stale", b"bbbb")
    tricky = "notes\n>f+++++++ stale"
    replace_file(source / tricky, b"new file")
    mirror.mirror("backup", source, backup)
    assert (backup / "stale").read_bytes() == b"bbbb"
    assert (backup / tricky).read_bytes() == b"new file"


def test_overlapping_backups_and_mutation_during_sync(tmp_path, monkeypatch):
    source, backup = tmp_path / "work", tmp_path / "drive"
    source.mkdir()
    replace_file(source / "results", b"aaaa")
    run = subprocess.run
    copied, proceed = threading.Event(), threading.Event()

    def pause_first(command, **kwargs):
        result = run(command, **kwargs)
        if not copied.is_set():
            copied.set()
            assert proceed.wait(5)
        return result

    monkeypatch.setattr(mirror.subprocess, "run", pause_first)
    with ThreadPoolExecutor(max_workers=2) as pool:
        first = pool.submit(mirror.mirror, "backup", source, backup)
        assert copied.wait(5)
        replace_file(source / "results", b"bbbb")
        second = pool.submit(mirror.mirror, "backup", source, backup)
        proceed.set()
        first.result(timeout=5)
        second.result(timeout=5)
    assert (backup / "results").read_bytes() == b"bbbb"


def test_new_mirror_tokenizers_share_only_verified_bytes_and_keep_metadata(tmp_path, monkeypatch):
    from secpo.crsecpo import sweep_storage

    # A private ordinary copy exercises the same publication path on CI without reflinks.
    monkeypatch.setattr(sweep_storage, "_clone_file", shutil.copyfile)
    first = tmp_path / "mirror/v0_42/checkpoints/sft/tokenizer.json"
    first.parent.mkdir(parents=True)
    replace_file(first, b"vocabulary")
    source, backup = tmp_path / "work/v1_42", tmp_path / "mirror/v1_42"
    names = [f"checkpoints/{arm}/tokenizer.json" for arm in ("sft", "dpo", "crsecpo")]
    for index, (name, content) in enumerate(zip(names, (b"vocabulary", b"different!", b"vocabulary"))):
        path = source / name
        path.parent.mkdir(parents=True)
        replace_file(path, content)
        path.chmod(0o600 + index * 0o020)
        os.utime(path, ns=(1600000000000000000 + (index + 1) * 1000000000,) * 2)
    mirror.mirror("backup", source, backup)
    targets = [backup / name for name in names]
    assert len({p.stat().st_ino for p in [first, *targets]}) == 4
    for name, target in zip(names, targets):
        local = source / name
        assert target.read_bytes() == local.read_bytes()
        assert target.stat().st_mode == local.stat().st_mode
        assert target.stat().st_mtime_ns == local.stat().st_mtime_ns
        assert target.stat().st_nlink == 1
    existing_inode = targets[0].stat().st_ino
    monkeypatch.setattr(sweep_storage, "_clone_file", lambda *_: pytest.fail("cloned on warm retry"))
    mirror.mirror("backup", source, backup)
    assert targets[0].stat().st_ino == existing_inode
    targets[0].write_bytes(b"private edit")
    first.unlink()
    assert targets[2].read_bytes() == b"vocabulary"


@pytest.mark.parametrize("failure", ["unsupported", "corrupt", "interrupted", "concurrent", "conflict"])
def test_tokenizer_clone_failure_or_concurrent_creation_uses_normal_rsync(tmp_path, monkeypatch, failure):
    from secpo.crsecpo import sweep_storage

    source, backup = tmp_path / "work/v0_7", tmp_path / "mirror/v0_7"
    name = "checkpoints/sft/tokenizer.json"
    local, target = source / name, backup / name
    local.parent.mkdir(parents=True)
    replace_file(local, b"complete")
    def clone(original, staged):
        staged.write_bytes(local.read_bytes() if failure in {"concurrent", "conflict"} else b"partial!")
        if failure == "unsupported":
            raise OSError("no reflinks")
        if failure == "interrupted":
            raise KeyboardInterrupt
        if failure in {"concurrent", "conflict"}:
            replace_file(target, b"complete" if failure == "concurrent" else b"partial!")
            concurrent_inodes.append(target.stat().st_ino)
    concurrent_inodes = []
    monkeypatch.setattr(sweep_storage, "_clone_file", clone)
    if failure == "interrupted":
        with pytest.raises(KeyboardInterrupt):
            mirror.mirror("backup", source, backup)
        assert not target.exists() and not list(target.parent.iterdir())
        monkeypatch.setattr(sweep_storage, "_clone_file", shutil.copyfile)
    if failure == "unsupported":
        from secpo.crsecpo import json_io
        monkeypatch.setattr(json_io, "sha256", lambda *_: pytest.fail("hashed on unsupported filesystem"))
    mirror.mirror("backup", source, backup)
    assert target.read_bytes() == b"complete" and list(target.parent.iterdir()) == [target]
    if failure == "concurrent":
        assert concurrent_inodes == [target.stat().st_ino]


@pytest.mark.parametrize("filename", ["adapter_model.safetensors", "adapter_model.bin"])
def test_terminal_weight_clones_verify_payload_on_backup_and_restore(tmp_path, monkeypatch, filename):
    from secpo.crsecpo import sweep_storage

    calls = []
    def clone(original, staged):
        calls.append(original)
        shutil.copyfile(original, staged)
    monkeypatch.setattr(sweep_storage, "_clone_file", clone)
    source, backup, restored = (tmp_path / root / "v1_42" for root in ("local", "mirror", "resumed"))
    raw = b"a" * (1024 * 1024)
    for arm in ("sft", "dpo", "crsecpo"):
        folder = source / "checkpoints" / arm
        (folder / "checkpoint-2").mkdir(parents=True)
        replace_file(folder / "checkpoint-2" / filename, raw)
        (folder / "trainer_state.json").write_text('{"global_step": 2, "max_steps": 2}')
        replace_file(folder / filename, raw if arm != "dpo" else b"b" * len(raw))
    # A mirrored terminal file can come from a previous periodic backup.
    cached = backup / "checkpoints" / "sft" / "checkpoint-2" / filename
    cached.parent.mkdir(parents=True)
    replace_file(cached, raw)
    mirror.mirror("backup", source, backup)
    assert cached in calls
    for arm in ("sft", "dpo", "crsecpo"):
        folder = backup / "checkpoints" / arm
        assert (folder / "checkpoint-2" / filename).read_bytes() == raw
        assert (folder / filename).read_bytes() == (source / "checkpoints" / arm / filename).read_bytes()
        assert (folder / filename).stat().st_ino != (folder / "checkpoint-2" / filename).stat().st_ino
    restored.mkdir(parents=True)
    seeded = mirror._seed_adapter_clones(backup, restored)
    assert f"checkpoints/sft/{filename}" in seeded and f"checkpoints/dpo/{filename}" not in seeded
    subprocess.run(["rsync", "-a", str(backup) + "/", str(restored) + "/"], check=True)
    final = restored / "checkpoints/sft" / filename
    final.write_bytes(b"edit")
    assert (restored / "checkpoints/sft/checkpoint-2" / filename).read_bytes() == raw
    assert (backup / final.relative_to(restored)).read_bytes() == raw
    assert (restored / "checkpoints/dpo" / filename).read_bytes() == b"b" * len(raw)


def test_cross_volume_backup_seeds_one_verified_copy_on_capable_target(tmp_path, monkeypatch):
    from pathlib import Path
    from types import SimpleNamespace
    from secpo.crsecpo import sweep_storage

    source, backup = tmp_path / "work/v0_33", tmp_path / "mirror/v0_33"
    names = [f"checkpoints/{arm}/tokenizer.json" for arm in ("sft", "dpo", "crsecpo")]
    for name in names:
        local = source / name
        local.parent.mkdir(parents=True)
        replace_file(local, b"eight-ID")
    real_stat = Path.stat
    def simulate_cross_volume(path, *args, **kwargs):
        stat = real_stat(path, *args, **kwargs)
        if path == source / names[0]:
            return SimpleNamespace(st_dev=-1, st_mode=stat.st_mode)
        return stat
    monkeypatch.setattr(Path, "stat", simulate_cross_volume)
    candidates = []
    def clone(original, staged):
        candidates.append(original)
        shutil.copyfile(original, staged)
    monkeypatch.setattr(sweep_storage, "_clone_file", clone)
    mirror.mirror("backup", source, backup)
    assert [candidate.name for candidate in candidates] == ["probe", "tokenizer.json", "tokenizer.json"]
    assert candidates[1:] == [backup / names[0]] * 2
    assert all((backup / name).read_bytes() == b"eight-ID" for name in names)
    assert len({(backup / name).stat().st_ino for name in names}) == 3


def test_shared_teacher_only_mirrors_its_public_files(tmp_path, monkeypatch):
    source, backup = tmp_path / "work", tmp_path / "drive"
    source.mkdir()
    (source / "run").mkdir()
    for path in (source / "train_teacher.jsonl", source / "train_teacher.jsonl.exports-reservation.json",
                 source / "other", source / "run/test_teacher.jsonl"):
        replace_file(path, b"old")
    calls = watch(monkeypatch)
    mirror.mirror("shared_teacher", source, backup)
    for path in (source / "other", source / "train_teacher.jsonl"):
        replace_file(path, b"new")
    calls.clear()
    mirror.mirror("shared_teacher", source, backup)
    assert [data for _, data in calls] == [b"", b"train_teacher.jsonl\0"]
    assert sorted(p.name for p in backup.iterdir()) == ["train_teacher.jsonl", "train_teacher.jsonl.exports-reservation.json"]
    assert (backup / "train_teacher.jsonl").read_bytes() == b"new"
