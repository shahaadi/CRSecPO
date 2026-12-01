"""Write a standalone fast tokenizer with the smallest verified standard BPE representation."""
from __future__ import annotations

from copy import copy
import hashlib
import json
import os
from pathlib import Path
import shutil
import stat

from .json_io import atomic_write_json, sha256, stage_file
from .sweep_storage import _clone_file, share_tokenizer_extents


def _cache_directory(scratch, destination):
    if not scratch:
        return None
    root = Path(scratch)
    try:
        for directory in (root, root / ".tokenizer-export"):
            if directory != root:
                directory.mkdir(mode=0o700, exist_ok=True)
            info = directory.lstat()
            if (not stat.S_ISDIR(info.st_mode) or info.st_uid != os.getuid() or info.st_mode & 0o077
                    or directory.resolve().is_relative_to(destination.parent.resolve())):
                return None
        return directory
    except OSError:
        return None


def _copy_tokenizer(source, destination):
    try:
        _clone_file(source, destination)
    except OSError:
        destination.unlink(missing_ok=True)
        shutil.copyfile(source, destination)


def _restore_verified(cache, identity, staged, native_size):
    if cache is None:
        return False
    try:
        record, blob = cache / "verified.json", cache / "tokenizer.json"
        pin_info, blob_info = record.lstat(), blob.lstat()
        if (not stat.S_ISREG(pin_info.st_mode) or pin_info.st_size > 1024
                or not stat.S_ISREG(blob_info.st_mode) or not 0 < blob_info.st_size <= native_size):
            return False
        pin = json.loads(record.read_bytes())
        if isinstance(pin, dict) and pin.get("native") == identity:
            _copy_tokenizer(blob, staged)
            if pin.get("stored") == sha256(staged):
                return True
    except (OSError, ValueError):
        pass
    return False


def _merge_strings(native):
    # The native serde format puts merges last in the BPE model. Reuse all
    # preceding bytes, including the vocabulary and the runtime tokenizer settings.
    prefix, field, rest = native.rpartition(b',"merges":')
    if not field or not rest.startswith(b'[[') or not rest.endswith(b']]}}'):
        return None
    try:
        pairs = json.loads(rest[:-2])
    except ValueError:
        return None
    if any(not isinstance(pair, list) or len(pair) != 2
           or any(not isinstance(token, str) or " " in token for token in pair) for pair in pairs):
        return None
    strings = [" ".join(pair) for pair in pairs]
    del pairs
    return prefix + field + json.dumps(strings, ensure_ascii=False, separators=(",", ":")).encode() + b"}}"


def _save_backend(backend, path):
    from tokenizers import Tokenizer, __version__
    from tokenizers.models import BPE

    scratch = os.environ.get("CRSECPO_SWEEP_SCRATCH")
    with stage_file(path) as staged:
        if not isinstance(backend.model, BPE):
            backend.save(str(staged), pretty=False)
            share_tokenizer_extents(staged, scratch)
            return
        native = backend.__getstate__()
        identity = __version__ + ":" + hashlib.sha256(native).hexdigest()
        cache = _cache_directory(scratch, path)
        if _restore_verified(cache, identity, staged, len(native)):
            return
        candidate = _merge_strings(native)
        verified = False
        if candidate is not None and len(candidate) < len(native):
            staged.write_bytes(candidate)
            del candidate
            try:
                verified = Tokenizer.from_file(str(staged)).__getstate__() == native
            except Exception:  # Native tokenizer parsers also raise plain Exception for invalid merge strings.
                pass
        if not verified:
            staged.write_bytes(native)
        if cache is None:
            share_tokenizer_extents(staged, scratch)
        else:
            try:
                # Keep one conversion for this sweep. Verify the stored bytes before
                # publishing its pin. Interleaved cache updates can only cause a miss.
                checksum = sha256(staged)
                with stage_file(cache / "tokenizer.json") as blob:
                    _copy_tokenizer(staged, blob)
                    if sha256(blob) != checksum:
                        return
                atomic_write_json(cache / "verified.json", {"native": identity, "stored": checksum})
            except OSError:
                pass


def final_tokenizer(tokenizer):
    """Use the upstream metadata writer and replace only its standard fast-backend save."""
    from transformers import PreTrainedTokenizerFast

    if (type(tokenizer) is not PreTrainedTokenizerFast or "_save_pretrained" in vars(tokenizer)
            or "save_pretrained" in vars(tokenizer) or "save" in vars(tokenizer.backend_tokenizer)):
        return tokenizer
    exporter = copy(tokenizer)

    def save_backend(save_directory, file_names, legacy_format=None, filename_prefix=None):
        name = (filename_prefix + "-" if filename_prefix else "") + "tokenizer.json"
        path = Path(save_directory) / name
        _save_backend(tokenizer.backend_tokenizer, path)
        return (*file_names, str(path))

    exporter._save_pretrained = save_backend
    return exporter
