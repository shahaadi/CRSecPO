"""Publish related artifacts through one atomic pointer to immutable files."""
from __future__ import annotations

import hashlib
import os
from pathlib import Path
import re
import shutil
import tempfile


from .json_io import logical_jsonl_sha256, read_jsonl_bytes


VERSION_SUFFIX = ".crsecpo-versions"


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


def _store_version(stage, root, members):
    fingerprint = _fingerprint(stage, members, sync=True)
    version = root / fingerprint
    if version.exists():
        try:
            if _fingerprint(version, members) == fingerprint:
                # A writer can republish a previously compressed generation.
                # Restore its ordinary public views from the identical staged bytes.
                for name in members:
                    member = version / name
                    if member.suffix == ".jsonl" and not member.is_file():
                        os.replace(stage / name, member)
                        _sync_directory(version)
                return version
        except FileNotFoundError:
            pass
        # Keep the old generation available for diagnosis and stage fresh bytes.
        version = root / f"{fingerprint}-{os.urandom(16).hex()}"
    _sync_directory(stage)
    stage.rename(version)
    _sync_directory(root)
    return version


def read_version_file(anchor, name, members):
    """Verify a pinned version using the exact bytes returned to the caller."""
    version = committed_version(anchor)
    if version is None:
        return None
    return read_version_member(version, name, members)


def read_version_member(version, name, members):
    """Verify a member of the exact generation selected by the caller."""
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
    with tempfile.TemporaryDirectory(dir=root) as temporary:
        stage = Path(temporary)
        write_files(stage)
        version = _store_version(stage, root, views.values())
    if verify_source is not None:
        verify_source()

    # Preserve the original flat files before replacing their public paths.
    if committed_version(anchor) is None and legacy is not None and all(path.is_file() for path in legacy_views):
        with tempfile.TemporaryDirectory(dir=root) as temporary:
            stage = Path(temporary)
            for path, name in legacy_views.items():
                shutil.copyfile(path, stage / name)
            legacy(stage)
            previous = _store_version(stage, root, legacy_views.values())
        _replace_link(root / "current", previous.name)

    for path, name in all_views.items():
        target = version_view_target(anchor, path, name)
        if not path.is_symlink() or os.readlink(path) != target:
            _replace_link(path, target)
    if verify_source is not None:
        verify_source()
    _replace_link(root / "current", version.name)
