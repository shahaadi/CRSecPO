"""Publish related artifacts through one atomic pointer to immutable files."""
from __future__ import annotations

from contextlib import contextmanager
import fcntl
import gzip
import hashlib
import os
from pathlib import Path
import re
import shutil
import stat
import subprocess
import sys
import tempfile


from .json_io import logical_jsonl_sha256, read_jsonl_bytes


VERSION_SUFFIX = ".crsecpo-versions"


TEMPORARY_ARTIFACT_PREFIX = ".crsecpo-staging-"
_STAGE_MARKER = b"crsecpo-artifact-stage-v1\n"


@contextmanager
def temporary_artifacts(parent, *, members=()):
    """Create a leased stage, optionally reclaiming interrupted writes to known members."""
    if members:
        discard_interrupted_staging(Path(parent).resolve(), members)
    with tempfile.TemporaryDirectory(dir=parent, prefix=TEMPORARY_ARTIFACT_PREFIX) as name:
        root = Path(name)
        with (root / ".owner").open("xb") as marker:
            fcntl.flock(marker, fcntl.LOCK_EX)
            marker.write(_STAGE_MARKER)
            marker.flush()
            stage = root / "files"
            stage.mkdir()
            yield stage


def is_temporary_artifact_directory(path):
    """Distinguish publisher stages from unrelated directories with a similar name."""
    path = Path(path)
    if not path.name.startswith(TEMPORARY_ARTIFACT_PREFIX):
        return False
    try:
        if not stat.S_ISDIR(path.lstat().st_mode) or not has_regular_members(path, (".owner",)):
            return False
        with (path / ".owner").open("rb") as marker:
            return marker.read(len(_STAGE_MARKER) + 1) == _STAGE_MARKER
    except (FileNotFoundError, NotADirectoryError):
        return False


def _stage_has_only_members(stage, members):
    if not os.path.lexists(stage):
        return True  # Its files may already have been renamed into a generation.
    if not stat.S_ISDIR(stage.lstat().st_mode):
        return False
    for entry in stage.iterdir():
        if not stat.S_ISREG(entry.lstat().st_mode):
            return False
        if entry.name not in members and not any(
                entry.name.startswith(f".{name}.") and entry.name.endswith(".tmp") for name in members):
            return False
    return True


def discard_interrupted_staging(root, members):
    """Reclaim abandoned private stages in the version root under the writer lock."""
    if root.is_symlink():
        raise ValueError(f"artifact version directory cannot be a symlink: {root}")
    for candidate in root.glob(TEMPORARY_ARTIFACT_PREFIX + "*"):
        if not is_temporary_artifact_directory(candidate):
            continue
        try:
            with (candidate / ".owner").open("rb") as marker:
                fcntl.flock(marker, fcntl.LOCK_EX | fcntl.LOCK_NB)
                if marker.read(len(_STAGE_MARKER) + 1) != _STAGE_MARKER:
                    continue
                if any(path.name not in {".owner", "files"} for path in candidate.iterdir()):
                    continue
                if _stage_has_only_members(candidate / "files", members):
                    shutil.rmtree(candidate)
        except (BlockingIOError, FileNotFoundError):
            continue


def version_root(anchor):
    return anchor.with_name(anchor.name + VERSION_SUFFIX)


def is_version_view(path):
    if not path.is_symlink():
        return False
    target = Path(os.readlink(path))
    return (len(target.parts) >= 3 and target.parts[-2] == "current"
            and target.parts[-3].endswith(VERSION_SUFFIX))


def version_view_target(anchor, path, name):
    return os.path.relpath(version_root(anchor) / "current" / name, path.parent)


def logical_artifact_path(path):
    """Follow user aliases while keeping our public artifact links as logical names."""
    path = Path(path).absolute()
    seen = set()
    while True:
        path = path.parent.resolve() / path.name
        if not path.is_symlink():
            return path
        if path in seen:
            raise ValueError(f"artifact path contains a symlink cycle: {path}")
        seen.add(path)
        if is_version_view(path):
            return path
        path = path.parent / os.readlink(path)


def committed_version(anchor):
    root = version_root(anchor)
    pointer = root / "current"
    if root.is_symlink():
        raise ValueError(f"artifact version directory cannot be a symlink: {root}")
    try:
        version = os.readlink(pointer)
    except FileNotFoundError:
        return None
    if (not re.fullmatch(r"[0-9a-f]{64}(?:-[0-9a-f]{32})?", version) or (root / version).is_symlink()
            or not (root / version).is_dir()):
        raise ValueError(f"invalid artifact version pointer: {pointer}")
    return root / version


def _sync_directory(path):
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _replace_link(path, target):
    with tempfile.TemporaryDirectory(dir=path.parent) as temporary:
        staged = Path(temporary) / path.name
        staged.symlink_to(target)
        os.replace(staged, path)
    _sync_directory(path.parent)


def version_fingerprint(digests):
    """Combine raw member SHA-256 digests into the committed directory name."""
    fingerprint = hashlib.sha256()
    for name in sorted(digests):
        fingerprint.update(name.encode() + b"\0")
        fingerprint.update(digests[name])
    return fingerprint.hexdigest()


def has_regular_members(directory, members):
    """Require ordinary member files without following a link to another path."""
    try:
        return all(stat.S_ISREG((directory / name).lstat().st_mode) for name in members)
    except (FileNotFoundError, NotADirectoryError):
        return False


def copy_version_member(source, destination):
    """Create an independent file, sharing disk extents when the host supports cloning."""
    if sys.platform == "darwin":
        options = ["-c"]
    elif sys.platform.startswith("linux"):
        options = ["--reflink=auto"]
    else:
        options = []
    # For small members an in-process copy is cheaper than launching cp.
    if options and source.stat().st_size >= 1024 * 1024:
        try:
            result = subprocess.run(["/bin/cp", *options, source, destination],
                                    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False)
        except OSError:
            pass
        else:
            if result.returncode == 0:
                if not stat.S_ISREG(destination.lstat().st_mode):
                    raise ValueError("version copy must be an independent regular file")
                destination.chmod(0o600)
                return
            destination.unlink(missing_ok=True)  # Discard any incomplete private-stage copy.
    shutil.copyfile(source, destination)
    destination.chmod(0o600)


def _has_stored_members(directory, members):
    if directory.is_symlink():
        return False
    for name in members:
        path = directory / name
        if os.path.lexists(path):
            if not stat.S_ISREG(path.lstat().st_mode):
                return False
        elif path.suffix != ".jsonl":
            return False
        else:
            # Logical JSONL may have been archived after this generation committed.
            for suffix in (".gz", ".refs.gz"):
                archived = directory / (name + suffix)
                if os.path.lexists(archived) and not stat.S_ISREG(archived.lstat().st_mode):
                    return False
    return True


def _fingerprint(directory, members, *, sync=False, payloads=None):
    digests = {}
    for name in members:
        if payloads is not None and name in payloads:
            digests[name] = hashlib.sha256(payloads[name]).digest()
            continue
        path = directory / name
        if path.suffix == ".jsonl" and not path.exists():
            digests[name] = bytes.fromhex(logical_jsonl_sha256(path))
        else:
            with path.open("rb") as handle:
                digests[name] = hashlib.file_digest(handle, "sha256").digest()
                if sync:
                    os.fsync(handle.fileno())
    return version_fingerprint(digests)


def _store_version(stage, root, members, expected_hashes=None):
    if not has_regular_members(stage, members):
        raise ValueError("staged generation must contain all expected regular files")
    fingerprint = _fingerprint(stage, members, sync=True)
    if expected_hashes is not None and fingerprint != version_fingerprint(
            {name: bytes.fromhex(value) for name, value in expected_hashes.items()}):
        raise ValueError("staged artifact differs from the bytes written by the publisher")
    version = root / fingerprint
    if os.path.lexists(version):
        # Prefer the current repair. Other valid repairs may exist if publications
        # switched to a different dataset and later returned to these bytes.
        candidates = [version]
        pointer = root / "current"
        if pointer.is_symlink():
            previous = os.readlink(pointer)
            if re.fullmatch(fingerprint + r"-[0-9a-f]{32}", previous):
                candidates.insert(0, root / previous)

        def matches(candidate):
            if not _has_stored_members(candidate, members):
                return False
            try:
                return _fingerprint(candidate, members) == fingerprint
            except (FileNotFoundError, NotADirectoryError, IsADirectoryError, EOFError, gzip.BadGzipFile, ValueError):
                return False

        def restore_views(candidate):
            for name in members:
                member = candidate / name
                if member.suffix == ".jsonl" and not member.exists():
                    os.replace(stage / name, member)
                    _sync_directory(candidate)
            return candidate, False

        for candidate in candidates:
            if matches(candidate):
                return restore_views(candidate)
        for candidate in root.glob(fingerprint + "-*"):
            if (candidate not in candidates and re.fullmatch(fingerprint + r"-[0-9a-f]{32}", candidate.name)
                    and matches(candidate)):
                return restore_views(candidate)
        # Keep the old generation available for diagnosis and stage fresh bytes.
        version = root / f"{fingerprint}-{os.urandom(16).hex()}"
    _sync_directory(stage)
    stage.rename(version)
    _sync_directory(root)
    return version, True


def read_version_file(anchor, name, members):
    """Verify a pinned version using the exact bytes returned to the caller."""
    version = committed_version(anchor)
    if version is None:
        return None
    return read_version_member(version, name, members)


def read_version_member(version, name, members):
    """Verify a member of the exact generation selected by the caller."""
    if not _has_stored_members(version, members):
        raise ValueError(f"corrupt committed artifact version: {version}")
    path = version / name
    try:
        payload = read_jsonl_bytes(path) if path.suffix == ".jsonl" else path.read_bytes()
        fingerprint = _fingerprint(version, members, payloads={name: payload})
    except (OSError, EOFError) as error:
        raise ValueError(f"cannot verify committed artifact version: {version}") from error
    if fingerprint != version.name.split("-", 1)[0]:
        raise ValueError(f"corrupt committed artifact version: {version}")
    return payload


def publish_version(anchor, views, write_files, *, legacy=None, legacy_views=None, verify_source=None):
    """Stage a complete generation and atomically switch all public views.

    The caller holds the writer lock. Old generations remain available to
    readers that already resolved the pointer.
    """
    legacy_views = views if legacy_views is None else legacy_views
    all_views = {**legacy_views, **views}
    for path, name in all_views.items():
        if is_version_view(path) and os.readlink(path) != version_view_target(anchor, path, name):
            raise ValueError(f"artifact view belongs to another publication: {path}")
    root = version_root(anchor)
    if root.is_symlink():
        raise ValueError(f"artifact version directory cannot be a symlink: {root}")
    root.mkdir(parents=True, exist_ok=True)
    _sync_directory(root.parent)
    discard_interrupted_staging(root, all_views.values())
    with temporary_artifacts(root) as stage:
        expected_hashes = write_files(stage)
        if verify_source is not None:
            verify_source()
        version, installed = _store_version(stage, root, views.values(), expected_hashes)

    try:
        # Convert a valid pre-versioned export without changing its visible bytes.
        if committed_version(anchor) is None and legacy is not None and all(path.is_file() for path in legacy_views):
            with temporary_artifacts(root) as stage:
                for path, name in legacy_views.items():
                    copy_version_member(path, stage / name)
                legacy(stage)
                previous, _ = _store_version(stage, root, legacy_views.values())
            _replace_link(root / "current", previous.name)

        for path, name in all_views.items():
            target = version_view_target(anchor, path, name)
            if not path.is_symlink() or os.readlink(path) != target:
                _replace_link(path, target)
        if verify_source is not None:
            verify_source()
        _replace_link(root / "current", version.name)
    except BaseException:
        # No reader can have pinned a new generation before its pointer switches.
        # A failure *after* the switch (e.g. directory fsync) preserves it.
        if installed and committed_version(anchor) != version:
            shutil.rmtree(version)
            _sync_directory(root)
        raise
