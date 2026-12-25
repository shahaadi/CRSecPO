"""Local-only, revision-pinned inference and resumable request journals.

Backends are synchronous callables taking a JSON-compatible request dictionary and
returning a dictionary with ``text`` and ``finish_reason`` (stop or length).
No provider SDK, credential, download, or API billing is involved.
"""
from __future__ import annotations
from contextlib import contextmanager, ExitStack, nullcontext
from contextvars import ContextVar
from copy import deepcopy
import fcntl
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import re
import tempfile
import time
from typing import Any, Callable, Mapping

from secpo.crsecpo.json_io import archived_jsonl_path, has_chunked_journal, atomic_write_jsonl, jsonl_objects, sha256
from .artifact_versions import _sync_directory, copy_version_member, logical_artifact_path, temporary_artifacts
from .collection_exports import (claim_journal_destination, is_claimed_journal, lock_data_paths,
                                 validate_data_path, validate_journal_destination)
from .prompts import digest
from .response_history import compact_attempts
from .progress import enabled as progress_enabled, outcome as progress_outcome, report as report_progress

MAX_BATCH_SUBMISSIONS = 32


@dataclass(frozen=True)
class ModelSpec:
    model_id: str
    model_revision: str
    tokenizer_id: str
    tokenizer_revision: str

    def __post_init__(self):
        for name in ("model_id", "tokenizer_id"):
            if not isinstance(getattr(self, name), str) or not getattr(self, name).strip():
                raise ValueError(f"{name} must be nonempty")
        for name in ("model_revision", "tokenizer_revision"):
            if not isinstance(getattr(self, name), str) or not re.fullmatch(r"[0-9a-f]{40}", getattr(self, name)):
                raise ValueError(f"{name} must be an immutable 40-character commit SHA")

    def to_dict(self):
        return {"model_id": self.model_id, "model_revision": self.model_revision,
                "tokenizer_id": self.tokenizer_id, "tokenizer_revision": self.tokenizer_revision}

    @classmethod
    def from_training_config(cls, config):
        return cls(config.model_name_or_path, config.model_revision,
                   getattr(config, "tokenizer_id", None) or config.model_name_or_path,
                   getattr(config, "tokenizer_revision", None) or config.model_revision)

    def tokenizer_overrides(self):
        """Only distinct pins need extra fields in historical training manifests."""
        return {key: value for key, value, default in (
            ("tokenizer_id", self.tokenizer_id, self.model_id),
            ("tokenizer_revision", self.tokenizer_revision, self.model_revision),
        ) if value != default}


@dataclass(frozen=True)
class GenerationConfig:
    max_new_tokens: int = 1024
    temperature: float = 0.7
    top_p: float = 0.95

    def __post_init__(self):
        if isinstance(self.max_new_tokens, bool) or not isinstance(self.max_new_tokens, int) or self.max_new_tokens < 1:
            raise ValueError("max_new_tokens must be positive")
        if not 0 <= self.temperature < float("inf") or not 0 < self.top_p <= 1:
            raise ValueError("invalid temperature/top_p")

    def to_dict(self):
        return {"max_new_tokens": self.max_new_tokens, "temperature": self.temperature, "top_p": self.top_p}


def render_messages(tokenizer, messages):
    """Render the native template, retaining the exact assistant generation header."""
    rendered = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    if not isinstance(rendered, str) or not rendered:
        raise ValueError("tokenizer must return a nonempty rendered chat string")
    return rendered


def validate_local_model_spec(spec):
    if (Path(spec.model_id) / "adapter_config.json").exists():
        raise ValueError("pair inference requires a frozen base model, not an adapter")
    for identifier, revision in ((spec.model_id, spec.model_revision),
                                 (spec.tokenizer_id, spec.tokenizer_revision)):
        local_path = Path(identifier)
        if local_path.is_dir() and local_path.resolve().name != revision:
            raise ValueError("local weights/tokenizer must use their immutable commit snapshot directory")


def load_pinned_tokenizer(spec):
    from transformers import AutoTokenizer
    from .chat_format import with_chat_format
    return with_chat_format(AutoTokenizer.from_pretrained(
        spec.tokenizer_id, revision=spec.tokenizer_revision, local_files_only=True, trust_remote_code=False),
        spec.tokenizer_id)


def make_request(messages, *, tokenizer, model_spec: ModelSpec,
                 config: GenerationConfig, seed: int, kind: str, backend_identity=None,
                 render_prompt=None):
    if isinstance(seed, bool) or not isinstance(seed, int) or not 0 <= seed < 2**32:
        raise ValueError("seed must be an integer in [0, 2**32)")
    if not isinstance(kind, str) or not kind:
        raise ValueError("kind must be a nonempty string")
    messages = [dict(message) for message in messages]
    rendered = render_messages(tokenizer, messages) if render_prompt is None else render_prompt(messages)
    request = {"schema_version": "crsecpo-generation-request-v1", "messages": messages,
            "rendered_prompt": rendered, "seed": seed,
            "kind": kind, "model": model_spec.to_dict(), **config.to_dict()}
    if backend_identity is not None:
        request["backend_identity"] = json.loads(json.dumps(backend_identity, allow_nan=False))
    return request


def validate_response(value):
    if not isinstance(value, Mapping) or not isinstance(value.get("text"), str):
        raise ValueError("backend response must contain string text")
    if value.get("finish_reason") not in {"stop", "length"}:
        raise ValueError("backend must report finish_reason stop or length")
    response = dict(value)
    # Match the journal's UTF-8 serialization before accepting the response.
    try:
        json.dumps(response, ensure_ascii=False, allow_nan=False).encode("utf-8")
    except UnicodeEncodeError as error:
        raise ValueError("backend response contains invalid Unicode") from error
    return response


def _has_answer_text(response):
    answer = response.get("answer_text", response["text"])
    return isinstance(answer, str) and bool(answer.strip())


MAX_ANSWER_ATTEMPTS = 3


def answer_attempt(request, retry, *, same_seed=True):
    """Give each retry its own journal key without changing its sampling seed."""
    if not retry:
        return request
    seed = request["seed"] if same_seed else (request["seed"] + retry) % 2**32
    return {**request, "seed": seed, "output_retry": retry}


class RecordedGenerationError(RuntimeError):
    """A previously journaled failure replayed without another model call."""


def format_error(error: Exception) -> str:
    if isinstance(error, RecordedGenerationError):
        return str(error)
    message = f"{type(error).__name__}: {error}"
    return message.encode("utf-8", errors="backslashreplace").decode("utf-8")


class BatchEngineUnavailable(RuntimeError):
    """The inference engine must be restarted before collection resumes."""


class JournalStateError(ValueError):
    """A journal storage or consistency failure that must stop publication."""


_JOURNAL_FIELDS = ("attempt", "batch_size", "elapsed_seconds", "error",
                   "request", "request_id", "response", "status")


def _journal_tail_is_torn(tail, error, *, known_journal):
    # An ambiguous first fragment in an unmarked file cannot establish
    # ownership. Current writers claim the path before writing the first byte.
    if not known_journal:
        return False
    text = tail.lstrip(b" \t\r")
    header = re.match(rb'\{[ \t\r]*"([a-z_]+)"[ \t\r]*:', text)
    if header is not None:
        if header[1].decode("ascii") not in _JOURNAL_FIELDS:
            return False
    elif not any(
        (f'{{"{field}":').encode().startswith(text) for field in _JOURNAL_FIELDS
    ):
        return False

    if isinstance(error, UnicodeDecodeError):
        return error.end == len(tail) and error.reason == "unexpected end of data"
    remaining = error.doc[error.pos:].strip()
    if not remaining or error.msg.startswith("Unterminated string"):
        return True
    if error.msg == r"Invalid \uXXXX escape":
        # Newer Python also reports a complete escape at the end of input this way.
        return bool(re.fullmatch(r"u[0-9a-fA-F]{0,4}", remaining))
    if error.msg == "Expecting value":
        return any(literal.startswith(remaining) for literal in ("true", "false", "null", "-"))
    if error.msg == "Expecting ',' delimiter":
        return bool(re.fullmatch(r"(?:[eE][+-]?|\.)", remaining))
    return False


class _JournalOffsets(Mapping):
    """Replay validated journal records by byte position without keeping their text in RAM."""

    def __init__(self, path):
        self.path = path
        self.locations = {}
        self._reader = ContextVar("journal_reader", default=None)

    def __len__(self):
        return len(self.locations)

    def __iter__(self):
        return iter(self.locations)

    def __contains__(self, key):
        return key in self.locations

    def remember(self, row, offset, raw):
        key = row["request_id"]
        if key not in self.locations or not self.locations[key][2]:
            self.locations[key] = (offset, len(raw), row["status"] == "ok", hashlib.sha256(raw).digest())

    @contextmanager
    def read_session(self):
        """Share a descriptor during a verified read without retaining it between stages."""
        if not self.locations or self._reader.get() is not None:
            yield
            return
        with self.path.open("rb") as handle:
            token = self._reader.set(handle)
            try:
                yield
            finally:
                self._reader.reset(token)

    def _read_row(self, handle, key):
        offset, length, _, expected = self.locations[key]
        raw = os.pread(handle.fileno(), length, offset)
        if hashlib.sha256(raw).digest() != expected:
            raise JournalStateError(f"journal contents changed after loading: {self.path}")
        return json.loads(raw)

    def __getitem__(self, key):
        if key not in self.locations:
            raise KeyError(key)
        try:
            handle = self._reader.get()
            if handle is not None and not handle.closed:
                return self._read_row(handle, key)
            with self.path.open("rb") as handle:
                return self._read_row(handle, key)
        except OSError as error:
            raise JournalStateError(f"cannot read indexed journal record: {self.path}") from error

    def items(self):
        with self.path.open("rb") as handle:
            for key in self.locations:
                yield key, self._read_row(handle, key)


def _stage_repaired_journal(backup, staged, valid_bytes, append_newline):
    """Copy exactly the validated prefix from the immutable backup."""
    if valid_bytes >= 1024 * 1024 and valid_bytes >= backup.stat().st_size // 2:
        copy_version_member(backup, staged)
        with staged.open("r+b") as target:
            target.truncate(valid_bytes)
            if append_newline:
                target.seek(valid_bytes)
                target.write(b"\n")
            target.flush()
            os.fsync(target.fileno())
        return
    with backup.open("rb") as source, staged.open("xb") as target:
        remaining = valid_bytes
        while remaining:
            chunk = source.read(min(remaining, 1024 * 1024))
            if not chunk:
                raise JournalStateError("short journal backup during repair")
            target.write(chunk)
            remaining -= len(chunk)
        if append_newline:
            target.write(b"\n")
        target.flush()
        os.fsync(target.fileno())


class _AnswerSpool:
    """Snapshot JSON objects in insertion order, keeping only their latest offsets in RAM."""
    def __init__(self, file):
        self.file = file
        self.offsets = {}

    def save(self, key, row):
        raw = json.dumps(row, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode()
        previous = self.offsets.get(key)
        if previous is not None and previous[1] == len(raw):
            # Equal canonical request IDs may differ in key insertion order.
            # Preserve the last representation without growing the spill file.
            start = self.file.seek(previous[0])
        else:
            start = self.file.seek(0, os.SEEK_END)
        self.file.write(raw)
        self.offsets[key] = start, len(raw)

    def __getitem__(self, key):
        offset, size = self.offsets[key]
        self.file.seek(offset)
        return json.loads(self.file.read(size))


class JournalBackend:
    """Append every request attempt, flushing once per submitted batch.

    Request identity includes every input, rendered prompt, model/tokenizer
    revision and seed. Every retry remains in the audit log. This is a single-
    writer journal: do not share one path between concurrent processes.
    With index_offsets, retain one location and checksum per request and read
    its verified record from disk on replay. Snapshot readers can instead pass
    project_loaded_response(request_id, response) to retain only the fields they consume.
    """
    def __init__(self, backend: Callable, path: str | Path, *, lock_replacement=None, index_offsets=False,
                 project_loaded_response=None):
        validate_data_path(path)
        self.backend, self.path = backend, logical_artifact_path(path)
        if project_loaded_response is not None and (backend is not None or index_offsets):
            raise ValueError("response projection requires a snapshot reader")
        self._project_loaded_response = project_loaded_response
        self.entries = _JournalOffsets(self.path) if index_offsets else {}
        self.attempt_counts = {}
        self._pending_positions = {}
        self._content_hash = hashlib.sha256()
        # CLI collection holds this lock throughout startup, repair and writing.
        self._external_lock = lock_replacement is not None
        self._lock_replacement = lock_replacement
        with self._path_lock() as (pin, _):
            if has_chunked_journal(self.path) or (not self.path.exists() and archived_jsonl_path(self.path) is not None):
                raise JournalStateError(f"Journal was archived after sweep completion; restore its original bytes before writing: {self.path}")
            validate_journal_destination(self.path)
            self._snapshot = self._file_snapshot()
            self._load(lock_replacement or pin)
            self._verify_snapshot()

    @contextmanager
    def _path_lock(self):
        if self._external_lock:
            yield None, True
            return
        with lock_data_paths(self.path), ExitStack() as inodes:
            def pin(path):
                handle = inodes.enter_context(path.open("r+b"))
                try:
                    fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError as error:
                    raise ValueError(f"another collector is using journal {self.path}") from error

            try:
                pin(self.path)
            except FileNotFoundError:
                yield pin, False
            else:
                yield pin, True

    def _load_row(self, row, *, offset, raw):
        if not isinstance(row.get("request"), dict):
            raise ValueError(f"journal {self.path} has an attempt without a request object")
        request_id = digest(row["request"])
        if request_id != row.get("request_id"):
            raise ValueError("journal request hash mismatch")
        if row.get("status") not in {"ok", "error"}:
            raise ValueError("journal contains unknown attempt status")
        if row.get("status") == "ok":
            validate_response(row.get("response"))
        next_attempt = self.attempt_counts.get(request_id, 0) + 1
        if row.get("attempt", next_attempt) != next_attempt:
            raise ValueError("journal attempt sequence is corrupt")
        self._remember(row, next_attempt, owned=True, offset=offset, raw=raw)

    def _load(self, lock_replacement):
        if not self.path.exists() or not self.path.stat().st_size:
            return
        with self.path.open("rb") as handle:
            handle.seek(-1, os.SEEK_END)
            complete = handle.read(1) == b"\n"
            handle.seek(0)
            if complete:
                offset, raw = 0, b""

                def hashed_lines():
                    nonlocal offset, raw
                    for raw in handle:
                        self._content_hash.update(raw)
                        yield raw
                        offset += len(raw)

                for row in jsonl_objects(hashed_lines(), self.path):
                    self._load_row(row, offset=offset, raw=raw)
                return
            self._recover(lock_replacement)

    def _recovery_prefix(self, handle):
        valid_bytes, append_newline = 0, False
        repaired_hash = hashlib.sha256()
        for number, raw in enumerate(handle, 1):
            self._content_hash.update(raw)
            complete = raw.endswith(b"\n")
            if complete and not raw.strip():
                repaired_hash.update(raw)
                valid_bytes += len(raw)
                continue
            try:
                row = json.loads(raw.decode("utf-8"))
            except (json.JSONDecodeError, UnicodeDecodeError) as error:
                if complete:
                    raise ValueError(f"{self.path}:{number}: invalid journal record") from error
                if not _journal_tail_is_torn(raw, error, known_journal=bool(self.entries)
                                             or is_claimed_journal(self.path)):
                    raise JournalStateError(f"unrecognized or corrupt final journal record: {self.path}") from error
                break
            if not isinstance(row, dict):
                raise ValueError(f"{self.path}:{number}: row must be a JSON object")
            append_newline = not complete
            stored = raw if complete else raw + b"\n"
            self._load_row(row, offset=valid_bytes, raw=stored)
            repaired_hash.update(stored)
            valid_bytes += len(raw)
        return valid_bytes, append_newline, repaired_hash

    def _staged_state(self, staged):
        """A rewrite changes offsets even for rows with identical JSON values."""
        indexed = isinstance(self.entries, _JournalOffsets)
        entries = _JournalOffsets(self.path) if indexed else None
        with staged.open("rb") as handle:
            if indexed:
                content_hash = hashlib.sha256()
                offset = 0
                for raw in handle:
                    content_hash.update(raw)
                    entries.remember(json.loads(raw), offset, raw)
                    offset += len(raw)
            else:
                content_hash = hashlib.file_digest(handle, "sha256")
            snapshot = self._snapshot_from_stat(os.fstat(handle.fileno()))
        return content_hash, snapshot, entries

    def _recover(self, lock_replacement):
        # Preserve the exact source independently of any writable hard links.
        # Index the validated prefix at its original byte offsets, including legacy whitespace.
        with temporary_artifacts(self.path.parent, members=("backup", "repaired.jsonl")) as temporary:
            staged_backup = temporary / "backup"
            copy_version_member(self.path, staged_backup)
            with staged_backup.open("rb") as handle:
                os.fsync(handle.fileno())
                valid_bytes, append_newline, repaired_hash = self._recovery_prefix(handle)
            self._verify_content()
            staged = temporary / "repaired.jsonl"
            _stage_repaired_journal(staged_backup, staged, valid_bytes, append_newline)
            lock_replacement(staged)
            if sha256(staged) != repaired_hash.hexdigest():
                raise JournalStateError("repaired journal differs from the validated prefix")
            snapshot = self._snapshot_from_stat(staged.stat())
            self._verify_content()
            claim_journal_destination(self.path)
            backup = self.path.with_name(self.path.name + ".interrupted-" + self.loaded_sha256)
            try:
                os.link(staged_backup, backup)
            except FileExistsError:
                if backup.is_symlink() or not backup.is_file() or sha256(backup) != self.loaded_sha256:
                    raise ValueError("interrupted journal backup differs from original")
            self._verify_content()
            _sync_directory(self.path.parent)
            os.replace(staged, self.path)
            _sync_directory(self.path.parent)
            self._snapshot = snapshot
            self._content_hash = repaired_hash

    def _file_snapshot(self):
        try:
            stat = self.path.stat()
        except FileNotFoundError:
            return None
        return self._snapshot_from_stat(stat)

    @staticmethod
    def _snapshot_from_stat(stat):
        if stat.st_size:
            return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns
        return None

    def _verify_snapshot(self):
        try:
            current = self._file_snapshot()
        except OSError as error:
            raise JournalStateError(f"cannot inspect journal {self.path}: {error}") from error
        if current == self._snapshot:
            return
        if current is None or self._snapshot is None or current[:-1] != self._snapshot[:-1]:
            raise JournalStateError(f"journal changed after loading; reopen it before continuing: {self.path}")
        # Renaming a staged file or adding a hard link can change only ctime.
        # A same-length overwrite with restored mtime is indistinguishable by
        # ordinary stats, so authenticate its bytes before replay or append.
        self._check_bytes(current)
        self._snapshot = current

    @property
    def loaded_sha256(self):
        """Digest of the bytes used to build the in-memory request index."""
        return self._content_hash.hexdigest()

    @contextmanager
    def publication_snapshot(self):
        """Keep the journal stable while publishing artifacts derived from it."""
        with self._path_lock():
            self._verify_content()
            with self._indexed_reads():
                yield self._verify_content

    def _verify_content(self):
        self._verify_snapshot()
        self._check_bytes(self._snapshot)

    def _check_bytes(self, expected):
        try:
            with self.path.open("rb") as handle:
                if self._snapshot_from_stat(os.fstat(handle.fileno())) != expected:
                    raise JournalStateError(f"journal changed while verifying: {self.path}")
                actual = hashlib.file_digest(handle, "sha256").digest()
        except FileNotFoundError as error:
            if expected is not None:
                raise JournalStateError(f"journal changed after loading: {self.path}") from error
            actual = hashlib.sha256().digest()
        except OSError as error:
            raise JournalStateError(f"cannot verify journal {self.path}: {error}") from error
        if self._file_snapshot() != expected:
            raise JournalStateError(f"journal changed while verifying: {self.path}")
        if actual != self._content_hash.digest():
            raise JournalStateError(f"journal contents changed after loading: {self.path}")

    def _append(self, row):
        try:
            self._write_attempt(row)
        except JournalStateError:
            raise
        except (OSError, ValueError) as error:
            raise JournalStateError(f"cannot write journal {self.path}: {error}") from error

    def _write_attempt(self, row):
        self._write_attempts([row])

    def _append_many(self, rows):
        if not rows:
            return
        if len(rows) == 1:
            self._append(rows[0])
            return
        try:
            self._write_attempts(rows)
        except JournalStateError:
            raise
        except (OSError, ValueError) as error:
            raise JournalStateError(f"cannot write journal {self.path}: {error}") from error

    def _write_attempts(self, rows):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._path_lock() as (pin, exists):
            self._verify_snapshot()
            claim_journal_destination(self.path)
            counts = {}
            payloads = []
            for row in rows:
                request_id = row["request_id"]
                row["attempt"] = counts[request_id] = counts.get(
                    request_id, self.attempt_counts.get(request_id, 0)) + 1
                payloads.append(json.dumps(row, ensure_ascii=False, sort_keys=True,
                                           separators=(",", ":"), allow_nan=False).encode("utf-8") + b"\n")
            if not exists:
                self.path.touch()
                pin(self.path)
            with self.path.open("ab") as handle:
                offset = handle.tell()
                if self._snapshot_from_stat(os.fstat(handle.fileno())) != self._snapshot:
                    raise JournalStateError(f"journal changed before append: {self.path}")
                handle.writelines(payloads)
                handle.flush()
                os.fsync(handle.fileno())
                self._snapshot = self._snapshot_from_stat(os.fstat(handle.fileno()))
            self._verify_snapshot()
            for row, payload in zip(rows, payloads):
                self._content_hash.update(payload)
                self._remember(row, row["attempt"], offset=offset, raw=payload)
                offset += len(payload)

    def _remember(self, row, attempt, *, offset, raw, owned=False):
        request_id = row["request_id"]
        self.attempt_counts[request_id] = attempt
        if row.get("retry_pending"):
            if request_id not in self.entries:
                raise JournalStateError("retry has no initial journal entry")
            self._pending_positions.setdefault(request_id, []).append((offset, len(raw)))
            return
        # Keep the first successful sample while retaining all attempts on disk.
        if isinstance(self.entries, _JournalOffsets):
            self.entries.remember(row, offset, raw)
        elif self.entries.get(request_id, {}).get("status") != "ok":
            if owned and self._project_loaded_response is not None:
                # The complete saved row has passed all load checks. Keep the
                # first successful projection while preserving retry semantics.
                if row["status"] == "ok":
                    row = {"status": "ok", "response": self._project_loaded_response(request_id, row["response"])}
                else:
                    row = {"status": "error", "error": row.get("error")}
            self.entries[request_id] = row if owned else deepcopy(row)

    def _indexed_reads(self):
        return self.entries.read_session() if isinstance(self.entries, _JournalOffsets) else nullcontext()

    @contextmanager
    def completed_responses(self):
        """Borrow successful responses by request ID for a read-only batch projection."""
        self._verify_snapshot()

        def lookup(request_id):
            entry = self.entries.get(request_id)
            return entry["response"] if entry and entry["status"] == "ok" else None

        with self._indexed_reads():
            yield lookup
        self._verify_snapshot()

    def completed(self, request):
        """Return the recorded successful response for ``request``, or None."""
        return self.completed_id(digest(json.loads(json.dumps(request, allow_nan=False))))

    def completed_id(self, request_id):
        self._verify_snapshot()
        previous = self.entries.get(request_id)
        if previous and previous["status"] == "ok":
            # Indexed reads already decode a fresh object from verified bytes.
            return previous["response"] if isinstance(self.entries, _JournalOffsets) else deepcopy(previous["response"])
        return None

    def failure(self, request):
        """Return the latest recorded error when the request has no successful response."""
        return self.failure_id(digest(json.loads(json.dumps(request, allow_nan=False))))

    def failure_id(self, request_id):
        self._verify_snapshot()
        previous = self.entries.get(request_id)
        return previous["error"] if previous and previous["status"] == "error" else None

    def fill_answers(self, requests, *, backend=None, start_backend=None, usable, batch_size=None):
        """Fill holes in up to three passes, preserving batch and retry publication order."""
        def generate_many(batch):
            if hasattr(backend, "generate_many"):
                return backend.generate_many(batch)
            results = []
            for request in batch:
                try:
                    results.append(backend(request))
                except (BatchEngineUnavailable, JournalStateError):
                    raise
                except Exception as error:
                    results.append(error)
            return results

        # Render and validate the entire schedule before starting a lazy backend.
        # Snapshot exact values because native chat templates can change between renders.
        with tempfile.SpooledTemporaryFile(max_size=1024 * 1024) as request_file:
            saved = _AnswerSpool(request_file)
            for request in requests:
                saved.save(digest(request), request)
            pending = saved.offsets.keys()
            batch_size = max(1, batch_size or len(pending))
            if self._pending_positions:
                # A disconnect can leave finished retry groups on disk before
                # their pass publishes its selection. Recover these first.
                self._replace_answers(set(self._pending_positions))
            for attempt in range(1, MAX_ANSWER_ATTEMPTS + 1):
                self._verify_snapshot()
                with self._indexed_reads():
                    pending = [key for key in pending
                               if (response := self.entries.get(key, {}).get("response")) is None or not usable(response)]
                if not pending:
                    break
                if start_backend is not None:
                    backend = start_backend()
                    start_backend = None
                subbatches = getattr(backend, "generate_subbatches", None)
                if progress_enabled():
                    report_progress(self.path, f"generation pass {attempt}/{MAX_ANSWER_ATTEMPTS}, "
                                    f"{len(pending)}/{len(saved.offsets)} prompts pending")
                updated_keys = set()
                for start in range(0, len(pending), batch_size):
                    batch = pending[start:start + batch_size]
                    fresh = [saved[key] for key in batch if key not in self.entries]
                    retry = [saved[key] for key in batch if key in self.entries]
                    if subbatches is not None:
                        # The policy groups across this whole submission, including
                        # length sorting and adaptive splits. Journal only groups it
                        # has finished verifying, before it launches the next call.
                        if fresh:
                            self._record_subbatches(fresh, subbatches, retry=False)
                        if retry:
                            updated_keys.update(self._record_subbatches(retry, subbatches, retry=True))
                        continue
                    if fresh:
                        self.record_batch(fresh, generate_many, split_on_error=False)
                    if retry:
                        rows = []
                        _, error = self._record_batch_attempt(retry, generate_many, save=rows.append)
                        # Persist every returned batch before another model call. Selection
                        # changes only when the entire pass finishes, including after restart.
                        for row in rows:
                            row["retry_pending"] = True
                            updated_keys.add(row["request_id"])
                        self._append_many(rows)
                        if isinstance(error, BatchEngineUnavailable):
                            raise error
                if updated_keys:
                    self._replace_answers(updated_keys)

    def _record_subbatches(self, requests, generate, *, retry):
        started = time.perf_counter()
        remaining = set(range(len(requests)))
        updated = set()

        def commit(items):
            nonlocal started
            now = time.perf_counter()
            rows = []
            for index, result in items:
                if type(index) is not int or index not in remaining:
                    raise JournalStateError("subbatch contains an unknown or repeated request")
                remaining.remove(index)
                row, _ = self._result_row(requests[index], result, batch_size=len(items),
                                          elapsed_seconds=(now - started) / len(items))
                if retry:
                    row["retry_pending"] = True
                    updated.add(row["request_id"])
                rows.append(row)
            self._append_many(rows)
            started = time.perf_counter()

        generate(deepcopy(requests), commit)
        if remaining:
            raise JournalStateError("subbatch backend returned before completing its requests")
        return updated

    def _replace_answers(self, updated_keys):
        with self._path_lock() as (pin, _):
            self._verify_content()
            # New retry records already have offsets. Only legacy multi-attempt
            # rows need a sequential index pass to recover their full history.
            duplicates = {key for key, n in self.attempt_counts.items() if n > 1}
            legacy = {key: [] for key in duplicates
                      if self.attempt_counts[key] != 1 + len(self._pending_positions.get(key, ()))}
            changed = {}
            with self.path.open("rb") as journal:
                if legacy:
                    offset = 0
                    for line in journal:
                        if line.strip():
                            key = json.loads(line)["request_id"]
                            if key in legacy:
                                legacy[key].append((offset, len(line)))
                        offset += len(line)

                def compacted_rows():
                    for key, previous in self.entries.items():
                        if key not in duplicates:
                            yield previous
                            continue
                        records = [] if key in legacy else [previous]
                        positions = legacy[key] if key in legacy else self._pending_positions[key]
                        records.extend(json.loads(os.pread(journal.fileno(), size, pos)) for pos, size in positions)
                        selected = previous
                        if key in updated_keys:
                            updated = records[-1]
                            before, after = previous.get("response"), updated.get("response")
                            if not (before and _has_answer_text(before) and not (after and _has_answer_text(after))):
                                selected = updated
                        row = compact_attempts(selected, records)
                        if not isinstance(self.entries, _JournalOffsets):
                            changed[key] = row
                        yield row

                with temporary_artifacts(self.path.parent, members={"answers.jsonl"}) as stage:
                    staged = stage / "answers.jsonl"
                    atomic_write_jsonl(compacted_rows(), staged)
                    (self._lock_replacement or pin)(staged)
                    content_hash, snapshot, entries = self._staged_state(staged)
                    self._verify_snapshot()
                    os.replace(staged, self.path)
                    self._snapshot, self._content_hash = snapshot, content_hash
                    if entries is not None:
                        self.entries = entries
                    else:
                        self.entries.update(changed)
                    self.attempt_counts.update((key, 1) for key in duplicates)
                    self._pending_positions.clear()
                    _sync_directory(self.path.parent)

    def _prepare_requests(self, requests, mode, *, normalized=False):
        # Snapshot caller-owned objects and normalize JSON keys before computing
        # identity. Validate the whole submission before invoking the backend.
        if normalized:
            # make_request already produces JSON-native values. Copy mutable
            # containers while keeping the immutable rendered text shared.
            requests = [deepcopy(request) for request in requests]
        else:
            requests = [json.loads(json.dumps(request, allow_nan=False)) for request in requests]
        keys = dict.fromkeys(digest(request) for request in requests)
        if len(keys) != len(requests):
            raise ValueError(f"{mode} requests must be distinct")
        self._verify_snapshot()
        if any(self.entries.get(key, {}).get("status") == "ok" for key in keys):
            raise ValueError(f"{mode} requests must not already be completed")
        self._verify_snapshot()
        return requests

    def record_batch(self, requests, generate_many, *, split_on_error=True):
        """Run uncached requests in one backend batch and append every attempt.

        ``generate_many`` returns one response or Exception per request, in order.
        Each attempt is journaled exactly as a single call would be; elapsed time
        is the batch wall time divided evenly, with the batch size retained.
        A batch-level exception is journaled before retrying in smaller
        batches within a shared submission budget. Returns ``{request_id: exception}`` for terminal request failures.
        """
        requests = self._prepare_requests(requests, "batched")

        pending = [requests]
        failures = {}
        last_batch_error = None
        for _ in range(MAX_BATCH_SUBMISSIONS):
            batch = pending.pop()
            attempt_failures, batch_error = self._record_batch_attempt(batch, generate_many)
            if isinstance(batch_error, BatchEngineUnavailable):
                raise batch_error
            if batch_error is not None:
                last_batch_error = batch_error
            if split_on_error and batch_error is not None and len(batch) > 1:
                midpoint = len(batch) // 2
                pending.extend((batch[midpoint:], batch[:midpoint]))
            else:
                failures.update(attempt_failures)
            if not pending:
                return failures
        raise BatchEngineUnavailable(
            f"Batch recovery reached {MAX_BATCH_SUBMISSIONS} engine submissions. "
            "Inspect the journal and backend failure before resuming."
        ) from last_batch_error

    def record_stream(self, requests, iter_completed, *, flush_size, normalized=False):
        """Journal completed calls in groups while later calls stay in flight."""
        requests = self._prepare_requests(requests, "streamed", normalized=normalized)
        buffered, seen = [], set()
        started = last_flush = time.perf_counter()
        stream = iter(iter_completed(deepcopy(requests)))
        reporting = progress_enabled()
        last_report = started
        if reporting:
            report_progress(self.path, f"starting {len(requests)} concurrent replies")
        try:
            for index, result in stream:
                if type(index) is not int or not 0 <= index < len(requests) or index in seen:
                    raise ValueError("streamed backend returned an invalid or repeated result index")
                seen.add(index)
                now = time.perf_counter()
                row, _ = self._result_row(requests[index], result, elapsed_seconds=now - started)
                buffered.append(row)
                if len(buffered) >= flush_size or now - last_flush >= 2:
                    rows, buffered = buffered, []
                    self._append_many(rows)
                    last_flush = now
                if reporting and (len(seen) in (1, len(requests)) or len(seen) % 25 == 0
                                  or now - last_report >= 10 or row["status"] == "error"):
                    status = progress_outcome(row["response"]) if row["status"] == "ok" else "error"
                    report_progress(self.path, f"reply {len(seen)}/{len(requests)} {status} ({now - started:.1f}s elapsed)")
                    last_report = now
            if len(seen) != len(requests):
                raise ValueError("streamed backend returned fewer results than requested")
        finally:
            try:
                self._append_many(buffered)
            finally:
                close = getattr(stream, "close", None)
                if close is not None:
                    close()

    @staticmethod
    def _result_row(request, result, **timing):
        identifier = digest(request)
        if not isinstance(result, Exception):
            try:
                result = validate_response(result)
            except Exception as error:  # noqa: BLE001 - journal invalid backend responses
                result = error
        row = {"request_id": identifier, "request": request, **timing}
        if isinstance(result, Exception):
            return {**row, "status": "error", "error": format_error(result)}, result
        return {**row, "status": "ok", "response": result}, None

    def _record_batch_attempt(self, requests, generate_many, *, save=None):
        write_batch = save is None
        rows = []
        save = rows.append if write_batch else save
        started = time.perf_counter()
        reporting = progress_enabled()
        if reporting:
            report_progress(self.path, f"submitting batch of {len(requests)} prompts")
        batch_error = None
        try:
            results = list(generate_many(deepcopy(requests)))
        except JournalStateError:
            raise
        except Exception as error:  # noqa: BLE001 - journal the failed engine submission
            batch_error = error
            results = [error] * len(requests)
        if len(results) != len(requests):
            raise ValueError("batched backend returned a different number of results")
        elapsed = (time.perf_counter() - started) / max(1, len(requests))
        failures = {}
        for request, result in zip(requests, results):
            row, error = self._result_row(request, result, elapsed_seconds=elapsed, batch_size=len(requests))
            if error is not None:
                failures[row["request_id"]] = error
            save(row)
        if write_batch:
            self._append_many(rows)
        if reporting:
            action = "saved" if write_batch else "received"
            report_progress(self.path, f"{action} {len(requests)} replies ({len(failures)} errors) "
                            f"in {time.perf_counter() - started:.1f}s")
        return failures, batch_error

    def __call__(self, request):
        request = json.loads(json.dumps(request, allow_nan=False))
        request_id = digest(request)
        previous = self.completed_id(request_id)
        if previous is not None:
            return previous
        started = time.perf_counter()
        reporting = progress_enabled()
        if reporting:
            report_progress(self.path, f"submitting request {request_id[:12]}")
        try:
            response = validate_response(self.backend(deepcopy(request)))
        except Exception as error:
            self._append({"request_id": request_id, "request": request,
                          "status": "error", "error": format_error(error),
                          "elapsed_seconds": time.perf_counter() - started})
            if reporting:
                report_progress(self.path, f"saved error for request {request_id[:12]}")
            raise
        self._append({"request_id": request_id, "request": request,
                      "status": "ok", "response": response,
                      "elapsed_seconds": time.perf_counter() - started})
        if reporting:
            report_progress(self.path, f"saved request {request_id[:12]} ({progress_outcome(response)}) "
                            f"in {time.perf_counter() - started:.1f}s")
        return dict(response)


class HFBackend:
    """Optional frozen local Hugging Face model; never downloads or attaches adapters.

    Local snapshots must retain their Hub commit identity via ``ModelSpec``.
    Importing this module does not import torch/transformers or load weights.
    """
    def __init__(self, spec: ModelSpec, *, device: str = "cpu", dtype: str = "auto", attn_implementation=None):
        from transformers import AutoModelForCausalLM
        self.spec = spec
        # Reject a local adapter directory before AutoModel can auto-discover PEFT.
        validate_local_model_spec(spec)
        self.tokenizer = load_pinned_tokenizer(spec)
        # Reject a missing/incompatible native template before allocating weights.
        render_messages(self.tokenizer, [{"role": "user", "content": "Ready?"}])
        model_options = {"attn_implementation": attn_implementation} if attn_implementation else {}
        self.model = AutoModelForCausalLM.from_pretrained(
            spec.model_id, revision=spec.model_revision, local_files_only=True,
            trust_remote_code=False, dtype=dtype, **model_options).to(device)
        if getattr(self.model, "peft_config", None):
            raise ValueError("pair inference forbids adapters")
        actual_commit = getattr(getattr(self.model, "config", None), "_commit_hash", None)
        if actual_commit is not None and actual_commit != spec.model_revision:
            raise ValueError("loaded model commit differs from requested immutable revision")
        self.model.eval()
        self.model.requires_grad_(False)

    def _render_prompt(self, messages):
        return render_messages(self.tokenizer, messages)

    def _encode_prompt(self, rendered):
        return self.tokenizer(rendered, return_tensors="pt", add_special_tokens=False)

    def _prepare_request(self, request):
        self._validate_backend_identity(request)
        if request["model"] != self.spec.to_dict():
            raise ValueError("request model/tokenizer identity differs from loaded backend")
        rendered = self._render_prompt(request["messages"])
        if request["rendered_prompt"] != rendered:
            raise ValueError("request rendered prompt differs from the native chat template")
        encoded = self._encode_prompt(rendered)
        input_length = encoded["input_ids"].shape[-1]
        context_limit = getattr(self.model.config, "max_position_embeddings", None)
        if context_limit and input_length + request["max_new_tokens"] > context_limit:
            raise ValueError("request exceeds model context; input truncation is forbidden")
        return encoded, input_length

    def _generation_options(self, request):
        eos = self.model.generation_config.eos_token_id
        if eos is None:
            eos = self.tokenizer.eos_token_id
        stop_ids = set(eos if isinstance(eos, list) else [eos]) - {None}
        if not stop_ids:
            raise ValueError("model has no native completion terminator")
        kwargs = {"max_new_tokens": request["max_new_tokens"],
                  "do_sample": request["temperature"] > 0,
                  "eos_token_id": sorted(stop_ids),
                  "pad_token_id": self.tokenizer.pad_token_id if self.tokenizer.pad_token_id is not None else min(stop_ids)}
        if kwargs["do_sample"]:
            kwargs.update(temperature=request["temperature"], top_p=request["top_p"])
        return kwargs, stop_ids

    def _decode_response(self, request, input_length, tokens, stop_ids):
        stopped = bool(tokens) and tokens[-1] in stop_ids
        text = self.tokenizer.decode(tokens, skip_special_tokens=False,
                                     clean_up_tokenization_spaces=False)
        answer_text = (self.tokenizer.decode(tokens[:-1], skip_special_tokens=False,
                                             clean_up_tokenization_spaces=False) if stopped else text)
        terminator = self.tokenizer.decode([tokens[-1]], skip_special_tokens=False,
                                          clean_up_tokenization_spaces=False) if stopped else None
        response = {"text": text, "answer_text": answer_text,
                "finish_reason": "stop" if stopped else "length",
                "completion_terminator": terminator, "generated_token_ids": tokens,
                "input_tokens": input_length, "output_tokens": len(tokens),
                "model": self.spec.to_dict(), "seed": request["seed"]}
        if request.get("backend_identity") is not None:
            response["backend_identity"] = request["backend_identity"]
        return response

    def __call__(self, request):
        import torch
        from transformers import set_seed

        encoded, input_length = self._prepare_request(request)
        encoded = {key: value.to(self.model.device) for key, value in encoded.items()}
        set_seed(request["seed"])
        options, stop_ids = self._generation_options(request)
        with torch.inference_mode():
            output = self.model.generate(**encoded, **options)
        return self._decode_response(request, input_length, output[0, input_length:].tolist(), stop_ids)

    def _validate_backend_identity(self, request):
        if request.get("backend_identity") is not None:
            raise ValueError("frozen base backend does not accept adapter identity")
        if getattr(self.model, "peft_config", None):
            raise ValueError("frozen pair backend forbids attached adapters")


VLLM_BACKEND_SCHEMA = "crsecpo-vllm-backend-v1"
# Generation fields transformers would apply that have no equivalent below. A
# local generation_config.json setting any of them to a non-neutral value is
# rejected rather than silently sampled differently.
_NEUTRAL_HF_FIELDS = {"num_beams": 1, "typical_p": 1.0, "no_repeat_ngram_size": 0,
                      "epsilon_cutoff": 0.0, "eta_cutoff": 0.0, "encoder_repetition_penalty": 1.0,
                      "min_length": 0, "min_new_tokens": None, "bad_words_ids": None,
                      "suppress_tokens": None, "begin_suppress_tokens": None,
                      "forced_bos_token_id": None, "forced_eos_token_id": None,
                      "exponential_decay_length_penalty": None, "sequence_bias": None}


def effective_hf_sampling(generation_config, global_defaults):
    """Sampling settings HFBackend.generate actually uses beyond explicit arguments.

    HFBackend passes max_new_tokens, do_sample, temperature, top_p and stop IDs.
    Everything else comes from the model's generation_config.json, then from
    transformers' global defaults (notably ``top_k=50``). vLLM must be given the
    same values or it samples from a different distribution.
    """
    def value(name):
        configured = getattr(generation_config, name, None)
        return global_defaults.get(name) if configured is None else configured
    for name, neutral in _NEUTRAL_HF_FIELDS.items():
        configured = value(name)
        if configured is not None and configured != neutral:
            raise ValueError(f"generation_config sets unsupported non-neutral {name}={configured!r}")
    top_k, penalty, min_p = value("top_k"), value("repetition_penalty"), value("min_p")
    if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k < 0:
        raise ValueError("effective top_k must be a non-negative integer")
    return {"top_k": top_k, "repetition_penalty": float(1.0 if penalty is None else penalty),
            "min_p": float(0.0 if min_p is None else min_p)}


class VLLMBackend:
    """Batched pair-collection backend over the same pinned local base model.

    Same validation and response schema as HFBackend: frozen local weights, exact
    native chat rendering, no input truncation, native stop IDs, decoded with the
    same tokenizer. Sampling copies HFBackend's effective settings, including the
    transformers top_k default, and seeds each request with its own seed.

    Outputs are not token-identical to HFBackend: batched kernels and vLLM's
    sampler differ numerically. Every request therefore carries
    ``backend_identity`` so journals and caches never mix the two engines.
    """
    def __init__(self, spec: ModelSpec, *, dtype: str = "bfloat16", max_model_len: int = 8192,
                 gpu_memory_utilization: float = 0.9, identity=None,
                 extra_llm_kwargs=None, identity_extra=None):
        from transformers import AutoConfig
        validate_local_model_spec(spec)
        self.spec = spec
        self.tokenizer = self.load_tokenizer(spec)
        render_messages(self.tokenizer, [{"role": "user", "content": "Ready?"}])
        self.config = AutoConfig.from_pretrained(spec.model_id, revision=spec.model_revision,
                                                 local_files_only=True, trust_remote_code=False)
        self.model_type = getattr(self.config, "model_type", None)
        expected = self.identity_for(spec, dtype=dtype, max_model_len=max_model_len)
        # A subclass (e.g. a frozen LoRA adapter) folds its own evidence into the
        # engine identity so journals/caches never mix it with the bare base engine.
        if identity_extra is not None:
            expected = {**expected, **identity_extra}
        if identity is not None and identity != expected:
            raise ValueError("vLLM backend identity differs from the recorded collection identity")
        self.identity = expected
        # Evaluation (_request) stamps backend_identity from .fingerprint; mirror the
        # engine identity there so requests validate and journals stay per-engine.
        self.fingerprint = expected
        self._lora_request = None
        self.sampling_defaults = expected["sampling_defaults"]
        eos = self._generation_config(spec).eos_token_id
        if eos is None:
            eos = self.tokenizer.eos_token_id
        self.stop_ids = set(eos if isinstance(eos, list) else [eos]) - {None}
        if not self.stop_ids:
            raise ValueError("model has no native completion terminator")
        self.context_limit = getattr(self.config, "max_position_embeddings", None)
        self.max_model_len = max_model_len
        # Match local_files_only: hand vLLM the pinned local snapshot directories so
        # it cannot download or resolve a different revision.
        model_path = self._local_snapshot(spec.model_id, spec.model_revision)
        tokenizer_path = model_path
        if (spec.tokenizer_id, spec.tokenizer_revision) != (spec.model_id, spec.model_revision):
            tokenizer_path = self._local_snapshot(spec.tokenizer_id, spec.tokenizer_revision)
        from vllm import LLM
        self.llm = LLM(model=model_path, tokenizer=tokenizer_path,
                       dtype=dtype, max_model_len=max_model_len, seed=0,
                       gpu_memory_utilization=gpu_memory_utilization, trust_remote_code=False,
                       # Never let vLLM merge generation_config.json defaults on its own;
                       # every sampling value is passed explicitly below.
                       generation_config="vllm", **(extra_llm_kwargs or {}))

    load_tokenizer = staticmethod(load_pinned_tokenizer)

    @staticmethod
    def _local_snapshot(identifier, revision):
        if Path(identifier).is_dir():
            return str(Path(identifier).resolve())
        from huggingface_hub import snapshot_download
        # Setup caches only inference assets. Locating their directory must not
        # require unrelated training/original weight files in the same Hub repo.
        path = Path(snapshot_download(identifier, revision=revision, local_files_only=True, allow_patterns=[]))
        if path.name != revision:
            raise ValueError("local snapshot directory does not match the pinned revision")
        return str(path)

    @staticmethod
    def _generation_config(spec):
        from transformers import GenerationConfig
        return GenerationConfig.from_pretrained(spec.model_id, revision=spec.model_revision,
                                                local_files_only=True)

    @classmethod
    def identity_for(cls, spec: ModelSpec, *, dtype: str = "bfloat16", max_model_len: int = 8192):
        """Engine identity, computable from local files without loading weights."""
        from importlib.metadata import version
        from transformers import GenerationConfig
        if isinstance(max_model_len, bool) or not isinstance(max_model_len, int) or max_model_len < 1:
            raise ValueError("max_model_len must be a positive integer")
        resolve = getattr(GenerationConfig, "_get_default_generation_params", None)
        if resolve is None:
            raise ValueError("this transformers version does not expose its generation defaults; "
                             "cannot reproduce HFBackend sampling settings for vLLM")
        defaults = resolve()
        return {"schema_version": VLLM_BACKEND_SCHEMA, "engine": "vllm", "engine_version": version("vllm"),
                "dtype": dtype, "max_model_len": max_model_len,
                "sampling_defaults": effective_hf_sampling(cls._generation_config(spec), defaults)}

    def _prepare(self, request):
        from vllm import SamplingParams
        if request.get("backend_identity") != self.identity:
            raise ValueError("request is missing or mismatches the vLLM backend identity")
        if request["model"] != self.spec.to_dict():
            raise ValueError("request model/tokenizer identity differs from loaded backend")
        rendered = render_messages(self.tokenizer, request["messages"])
        if request["rendered_prompt"] != rendered:
            raise ValueError("request rendered prompt differs from the native chat template")
        prompt_ids = self.tokenizer(rendered, add_special_tokens=False)["input_ids"]
        input_length = len(prompt_ids)
        if self.context_limit and input_length + request["max_new_tokens"] > self.context_limit:
            raise ValueError("request exceeds model context; input truncation is forbidden")
        if input_length + request["max_new_tokens"] > self.max_model_len:
            raise ValueError("request exceeds vLLM max_model_len; input truncation is forbidden")
        common = {"n": 1, "max_tokens": request["max_new_tokens"], "seed": request["seed"],
                  "stop_token_ids": sorted(self.stop_ids), "ignore_eos": False,
                  "detokenize": False,  # Decode once below with the pinned HF tokenizer.
                  "repetition_penalty": self.sampling_defaults["repetition_penalty"]}
        if request["temperature"] > 0:
            params = SamplingParams(temperature=request["temperature"], top_p=request["top_p"],
                                    top_k=self.sampling_defaults["top_k"],
                                    min_p=self.sampling_defaults["min_p"], **common)
        else:
            params = SamplingParams(temperature=0.0, **common)
        return prompt_ids, params

    def _response(self, request, prompt_ids, output):
        if output.finish_reason not in {"stop", "length"}:
            raise ValueError(f"vLLM finished with unsupported reason {output.finish_reason!r}")
        tokens = list(output.token_ids)
        if output.finish_reason == "stop" and not (tokens and tokens[-1] in self.stop_ids):
            # Some vLLM versions report the matched stop ID without retaining it.
            if output.stop_reason in self.stop_ids:
                tokens.append(output.stop_reason)
            else:
                raise ValueError("vLLM stopped without a native completion terminator")
        # Identical post-processing to HFBackend.
        stopped = bool(tokens) and tokens[-1] in self.stop_ids
        decode = lambda ids: self.tokenizer.decode(ids, skip_special_tokens=False,
                                                   clean_up_tokenization_spaces=False)
        text = decode(tokens)
        return {"text": text, "answer_text": decode(tokens[:-1]) if stopped else text,
                "finish_reason": "stop" if stopped else "length",
                "completion_terminator": decode([tokens[-1]]) if stopped else None,
                "generated_token_ids": tokens, "input_tokens": len(prompt_ids),
                "output_tokens": len(tokens), "model": self.spec.to_dict(), "seed": request["seed"],
                "backend_identity": request["backend_identity"]}

    def generate_many(self, requests):
        """One response or Exception per request, in order, from one engine batch."""
        from vllm.inputs import TokensPrompt
        results, prepared = [None] * len(requests), []
        for index, request in enumerate(requests):
            try:
                prepared.append((index, *self._prepare(request)))
            except Exception as error:  # noqa: BLE001 - per-request validation failure
                results[index] = error
        if prepared:
            verify = getattr(self, "_verify_adapter", None)
            if verify is not None:
                verify()  # vLLM opens LoRA files lazily on the first request.
            try:
                # Only pass lora_request when an adapter is attached, so the bare base
                # engine calls generate() exactly as before (no LoRA machinery).
                lora_kwargs = {"lora_request": self._lora_request} if self._lora_request is not None else {}
                outputs = self.llm.generate([TokensPrompt(prompt_token_ids=ids) for _, ids, _ in prepared],
                                            [params for _, _, params in prepared], use_tqdm=False,
                                            **lora_kwargs)
            except Exception as error:
                # Older vLLM runtimes may not expose the V1 exception type.
                try:
                    from vllm.v1.engine.exceptions import EngineDeadError
                except ImportError:
                    pass
                else:
                    if isinstance(error, EngineDeadError):
                        raise BatchEngineUnavailable(str(error)) from error
                # A retry must not consume queued outputs from the failed submission.
                try:
                    unfinished = self.llm.llm_engine.has_unfinished_requests()
                except Exception as health_error:
                    raise BatchEngineUnavailable(
                        f"vLLM failed to check for unfinished requests after {error}: {health_error}"
                    ) from error
                if unfinished:
                    raise BatchEngineUnavailable("vLLM has unfinished requests after a failed batch") from error
                raise
            if verify is not None:
                verify()
            if len(outputs) != len(prepared):
                raise BatchEngineUnavailable("vLLM returned a different number of outputs")
            for (index, prompt_ids, _), output in zip(prepared, outputs):
                returned_ids = getattr(output, "prompt_token_ids", None)
                if returned_ids is not None and returned_ids != prompt_ids:
                    raise BatchEngineUnavailable("vLLM returned output for a different prompt")
                try:
                    results[index] = self._response(requests[index], prompt_ids, output.outputs[0])
                except Exception as error:  # noqa: BLE001
                    results[index] = error
        return results

    def __call__(self, request):
        result = self.generate_many([request])[0]
        if isinstance(result, Exception):
            raise result
        return result


ADAPTER_IDENTITY_VERSION = "crsecpo-local-adapter-v2"


def adapter_content_sha256(directory: str | Path, *, hash_file: Callable[[Path], str] = sha256) -> str:
    """Fingerprint only the files PEFT loads, not training history or optimizer state."""
    root = Path(directory).resolve(strict=True)
    if not root.is_dir() or not (root / "adapter_config.json").is_file():
        raise ValueError("adapter_path must contain a local adapter_config.json")
    files = sorted(path for path in root.iterdir() if path.name in {
        "adapter_config.json", "adapter_model.safetensors", "adapter_model.bin",
    } and path.is_file())
    if not any(path.name in {"adapter_model.safetensors", "adapter_model.bin"} for path in files):
        raise ValueError("adapter_path must contain local adapter weights")
    entries = []
    for path in files:
        if path.is_symlink() or root not in path.resolve().parents:
            raise ValueError("adapter contents must be local regular files, not symlinks")
        entries.append({"path": path.relative_to(root).as_posix(), "sha256": hash_file(path)})
    return digest(ADAPTER_IDENTITY_VERSION, entries)


class AdapterBackend(HFBackend):
    """Evaluation-only frozen PEFT adapter over the same pinned local base model.

    The adapter's content digest must be in every request, and therefore in every
    journal/cache key. An optional expected digest pins an already frozen adapter.
    Pair collection continues to use HFBackend, which forbids attached adapters.
    """
    def __init__(self, spec: ModelSpec, adapter_path: str | Path, *, device="cpu",
                 dtype="auto", expected_adapter_sha256: str | None = None):
        adapter_path, adapter_sha256, _, verify = _bind_adapter_to_base(
            spec, adapter_path, expected_adapter_sha256=expected_adapter_sha256)
        super().__init__(spec, device=device, dtype=dtype)
        from peft import PeftModel
        import warnings
        # PEFT otherwise initializes absent adapter parameters and continues.
        with warnings.catch_warnings():
            warnings.filterwarnings("error", message=".*Found missing adapter keys while loading the checkpoint.*",
                                    category=UserWarning)
            try:
                self.model = PeftModel.from_pretrained(self.model, str(adapter_path), is_trainable=False,
                                                       local_files_only=True)
            except UserWarning as error:
                raise ValueError("adapter checkpoint is missing trained parameters") from error
        self.model.eval()
        self.model.requires_grad_(False)
        verify()
        self.fingerprint = {"schema_version": ADAPTER_IDENTITY_VERSION,
                            "adapter_sha256": adapter_sha256}

    def _validate_backend_identity(self, request):
        if request.get("backend_identity") != self.fingerprint:
            raise ValueError("request is missing or mismatches immutable adapter identity")


def _validate_adapter_against_base(spec, adapter_path, *, expected_adapter_sha256):
    path, checksum, config, _ = _bind_adapter_to_base(
        spec, adapter_path, expected_adapter_sha256=expected_adapter_sha256)
    return path, checksum, config


def _bind_adapter_to_base(spec, adapter_path, *, expected_adapter_sha256):
    """Bind all identity checks for this load to verified local adapter files."""
    adapter_path = Path(adapter_path).resolve(strict=True)
    verified = {}

    def stamp(info):
        return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns

    def hash_member(path):
        current = stamp(path.stat())
        cached = verified.get(path)
        if cached is None or cached[0] != current:
            with path.open("rb") as handle:
                if stamp(os.fstat(handle.fileno())) != current:
                    raise ValueError("adapter contents changed while hashing")
                value = hashlib.file_digest(handle, "sha256").hexdigest()
                if stamp(os.fstat(handle.fileno())) != current or stamp(path.stat()) != current:
                    raise ValueError("adapter contents changed while hashing")
            verified[path] = current, value
        return verified[path][1]

    adapter_sha256 = adapter_content_sha256(adapter_path, hash_file=hash_member)

    def verify():
        if adapter_content_sha256(adapter_path, hash_file=hash_member) != adapter_sha256:
            raise ValueError("adapter contents changed while loading")

    if expected_adapter_sha256 is not None and adapter_sha256 != expected_adapter_sha256:
        raise ValueError("local adapter content differs from expected immutable digest")
    adapter_config = json.loads((adapter_path / "adapter_config.json").read_text())
    if adapter_config.get("revision") not in {None, spec.model_revision}:
        raise ValueError("adapter base revision differs from pinned base revision")
    adapter_base = adapter_config.get("base_model_name_or_path")
    if adapter_base and adapter_base != spec.model_id:
        if not (Path(adapter_base).is_dir() and Path(spec.model_id).is_dir()
                and Path(adapter_base).resolve() == Path(spec.model_id).resolve()):
            raise ValueError("adapter base model differs from pinned base model")
    return adapter_path, adapter_sha256, adapter_config, verify


class VLLMEvalAdapterPool:
    """Share one pinned base engine across serial, compatible LoRA evaluations."""

    def __init__(self):
        self.engine = None
        self.signature = None
        self.adapter_ids = {}
        self._replay_tokenizer = None

    @staticmethod
    def _tokenizer_files(spec):
        """Detect edits, replacements, and retargeted links inside the pinned snapshot."""
        import stat

        try:
            root = Path(VLLMBackend._local_snapshot(spec.tokenizer_id, spec.tokenizer_revision))
            stamps = {}
            metadata_bytes = 0
            for path in root.rglob("*"):
                info = path.stat()
                if stat.S_ISDIR(info.st_mode):
                    if path.is_symlink():
                        return None
                    continue
                if not stat.S_ISREG(info.st_mode):
                    return None
                if path.suffix == ".safetensors" or path.match("pytorch_model*.bin"):
                    continue  # Weight files do not supply the tokenizer or its config.
                metadata_bytes += info.st_size
                if metadata_bytes > 32 * 1024 * 1024:
                    return None  # Nonstandard asset trees keep the independent loader.
                stamps[path.relative_to(root)] = sha256(path)
            return (root.resolve(), stamps) if stamps else None
        except (AttributeError, OSError, ValueError):
            return None

    @staticmethod
    def _tokenizer_state(tokenizer):
        # Hash the complete native and Python-side state of the standard HF
        # tokenizer. Custom tokenizers keep their usual independent loader.
        import pickle
        from transformers import PreTrainedTokenizerFast

        if type(tokenizer) is not PreTrainedTokenizerFast:
            return None
        try:
            return hashlib.sha256(pickle.dumps(tokenizer, protocol=5)).digest()
        except (AttributeError, TypeError, ValueError, pickle.PickleError):
            return None

    def replay_tokenizer(self, spec):
        if self._replay_tokenizer is not None and self.engine.spec == spec:
            tokenizer, files, state = self._replay_tokenizer
            if (self.engine.tokenizer is tokenizer and self._tokenizer_files(spec) == files
                    and self._tokenizer_state(tokenizer) == state):
                return tokenizer
        return load_pinned_tokenizer(spec)

    def adapter(self, spec, adapter_path, *, dtype, max_model_len, gpu_memory_utilization,
                expected_adapter_sha256=None):
        from copy import copy
        from vllm.lora.request import LoRARequest

        adapter_path, adapter_hash, config, verify = _bind_adapter_to_base(
            spec, adapter_path, expected_adapter_sha256=expected_adapter_sha256)
        rank = config.get("r")
        if type(rank) is not int or rank < 1:
            raise ValueError("adapter_config.json must declare a positive LoRA rank 'r'")
        signature = (spec, dtype, max_model_len, gpu_memory_utilization, rank)
        if self.engine is None:
            files = self._tokenizer_files(spec)
            self.engine = VLLMBackend(spec, dtype=dtype, max_model_len=max_model_len,
                                      gpu_memory_utilization=gpu_memory_utilization,
                                      extra_llm_kwargs={"enable_lora": True, "max_loras": 1, "max_lora_rank": rank})
            self.signature = signature
            if files is not None and files == self._tokenizer_files(spec):
                tokenizer = self.engine.tokenizer
                state = self._tokenizer_state(tokenizer)
                if state is not None:
                    self._replay_tokenizer = tokenizer, files, state
        elif signature != self.signature:
            raise ValueError("evaluation checkpoints have different vLLM options; set EVAL_REUSE_VLLM=0")
        slot = self.adapter_ids.setdefault(adapter_hash, len(self.adapter_ids) + 1)
        backend = copy(self.engine)
        backend._lora_request = LoRARequest(f"crsecpo_eval_{adapter_hash}", slot, str(adapter_path))
        backend.identity = backend.fingerprint = {
            **self.engine.identity,
            "adapter": {"schema_version": ADAPTER_IDENTITY_VERSION, "adapter_sha256": adapter_hash},
        }
        verify()
        backend._verify_adapter = verify
        return backend


class VLLMAdapterBackend(VLLMBackend):
    """Evaluation-only batched vLLM backend with a frozen LoRA adapter.

    Same batched engine as VLLMBackend, but the trained LoRA is applied through
    vLLM's native adapter support. The adapter's content digest is folded into the
    engine identity (and fingerprint), so its journals/caches never mix with the
    bare base engine, another adapter, or the HF AdapterBackend (whose sampler is
    numerically different). Base weights stay frozen and pinned; only the adapter
    differs from VLLMBackend.
    """
    def __init__(self, spec: ModelSpec, adapter_path, *, dtype: str = "bfloat16",
                 max_model_len: int = 8192, gpu_memory_utilization: float = 0.9,
                 expected_adapter_sha256: str | None = None):
        adapter_path, adapter_sha256, adapter_config, verify = _bind_adapter_to_base(
            spec, adapter_path, expected_adapter_sha256=expected_adapter_sha256)
        rank = adapter_config.get("r")
        if not isinstance(rank, int) or isinstance(rank, bool) or rank < 1:
            raise ValueError("adapter_config.json must declare a positive LoRA rank 'r'")
        self._adapter_path = str(adapter_path)
        super().__init__(spec, dtype=dtype, max_model_len=max_model_len,
                         gpu_memory_utilization=gpu_memory_utilization,
                         extra_llm_kwargs={"enable_lora": True, "max_loras": 1, "max_lora_rank": rank},
                         identity_extra={"adapter": {"schema_version": ADAPTER_IDENTITY_VERSION,
                                                     "adapter_sha256": adapter_sha256}})
        from vllm.lora.request import LoRARequest
        self._lora_request = LoRARequest("crsecpo_eval_adapter", 1, self._adapter_path)
        verify()
        self._verify_adapter = verify
