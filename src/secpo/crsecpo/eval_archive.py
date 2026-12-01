"""Lossless evaluation journal encoding using its readable results as a dictionary."""
from __future__ import annotations

from bisect import bisect_left
import gzip
import hashlib
from io import BytesIO
import json
from pathlib import Path
import re
import struct
from typing import NamedTuple


_MAGIC = b"CRSECPO-EVAL-REFS-1\n"
_INPUT_MAGIC = b"CRSECPO-EVAL-REFS-2\n"
_INDEX = struct.Struct(">IIB")
_INPUT_INDEX = struct.Struct(">IB")
_LENGTH = struct.Struct(">I")


def is_validation_results(path):
    return (path.name == "results.jsonl" and len(path.parents) >= 3 and path.parents[2].name == "validation"
            and re.fullmatch(r"step-[0-9]+", path.parents[1].name) is not None)


def _result_answers(path):
    result_hash = hashlib.sha256()
    answers = []
    path = Path(path)
    try:
        stream = path.open("rb")
    except FileNotFoundError:
        stream = gzip.open(path.with_name(path.name + ".gz"), "rb")
    with stream as source:
        for line in source:
            result_hash.update(line)
            if not line.strip():
                continue
            answer = json.loads(line).get("answer", "")
            if not isinstance(answer, str):
                raise ValueError(f"evaluation results contain an invalid answer: {path}")
            answers.append(answer)
    return result_hash.digest(), answers


def _literal(text, mode):
    if mode == 1:
        text = json.dumps(text, ensure_ascii=True)[1:-1]
        for char in "<>[]":
            text = text.replace(char, f"\\u{ord(char):04x}")
    elif mode != 0:
        raise ValueError("invalid evaluation journal reference encoding")
    return json.dumps(text, ensure_ascii=False)[1:-1].encode()


def validation_input_file(results, key):
    if not is_validation_results(results) or len(key) != 32:
        raise ValueError(f"invalid validation input reference: {results}")
    return results.parents[2] / f"inputs-{key.hex()}.json.gz"


def _input_values(results, key):
    return _read_input_values(validation_input_file(results, key), key)


def _read_input_values(path, key):
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"Missing regular shared validation inputs: {path}")
    with gzip.open(path, "rb") as stream:
        payload = stream.read()
    if hashlib.sha256(payload).digest() != key:
        raise ValueError(f"Corrupt shared validation inputs: {path}")
    document = json.loads(payload)
    values = [job[1] for job in document["jobs"]] + [document["rubric"]]
    if any(not isinstance(value, str) for value in values):
        raise ValueError(f"Invalid shared validation input text: {path}")
    return values


def validation_snapshot_input_key(journal):
    """Read the authenticated input pin of a deferred validation step, if present."""
    results = journal.parent / "results.jsonl"
    if not is_validation_results(results):
        return None
    snapshot = journal.parent / "validation_answers.json"
    if not (snapshot.is_file() or snapshot.with_suffix(".json.gz").is_file()):
        return None
    from .json_io import _canonical_json, read_jsonl_bytes

    batch = json.loads(read_jsonl_bytes(snapshot))
    if "inputs_sha256" not in batch:
        return None
    if batch.pop("payload_sha256", None) != hashlib.sha256(_canonical_json(batch).encode()).hexdigest():
        raise ValueError(f"Corrupt validation snapshot: {snapshot}")
    key = batch["inputs_sha256"]
    if not isinstance(key, str) or not re.fullmatch(r"[0-9a-f]{64}", key):
        raise ValueError(f"Invalid shared validation inputs digest: {snapshot}")
    return bytes.fromhex(key)


def validation_archive_inputs(journal):
    key = validation_snapshot_input_key(journal)
    if key is None:
        return None
    values = _input_values(journal.parent / "results.jsonl", key)
    return key, {value: i for i, value in enumerate(values) if len(value) >= 64}


def _line_tokens(line, index, inputs=None):
    try:
        row = json.loads(line)
        response = row.get("response", {})
        selections = [(response.get("text"), 0), (response.get("answer_text"), 0)]
        request = row.get("request", {})
        targets = []
        if request.get("kind") == "evaluation_judge":
            data = json.loads(request["messages"][-1]["content"])
            answer = data.get("anonymous_answer")
            selections.extend(((answer, 0), (answer, 1)))
            targets = [data.get("target"), data.get("rubric")]
        elif inputs and request.get("messages"):
            targets = [request["messages"][-1]["content"]]
    except (ValueError, TypeError, KeyError, IndexError, AttributeError):
        return [(b"L", line)]

    needles = {}
    for answer, mode in selections:
        if not isinstance(answer, str) or len(answer) < 64:
            continue
        # Full matches and their possible completion terminators form one
        # contiguous range. Unrelated answers may share a long opening.
        first_row = None
        for position in range(bisect_left(index, (answer,)), len(index)):
            full, row_id = index[position]
            if not full.startswith(answer):
                break
            if len(full) <= len(answer) + 64 and (first_row is None or row_id < first_row):
                first_row = row_id
        if first_row is not None:
            needles[_literal(answer, mode)] = (b"R", _INDEX.pack(first_row, len(answer), mode))
    if inputs:
        for value in targets:
            if isinstance(value, str) and value in inputs:
                for mode in (0, 1):
                    needles.setdefault(_literal(value, mode), (b"T", _INPUT_INDEX.pack(inputs[value], mode)))

    matches = []
    for needle, ref in needles.items():
        end = 0
        while (start := line.find(needle, end)) >= 0:
            end = start + len(needle)
            matches.append((start, end, ref))
    tokens, cursor = [], 0
    for start, end, ref in sorted(matches, key=lambda hit: (hit[0], -hit[1])):
        if start < cursor:
            continue
        if cursor < start:
            tokens.append((b"L", line[cursor:start]))
        tokens.append(ref)
        cursor = end
    if cursor < len(line):
        tokens.append((b"L", line[cursor:]))
    return tokens


def write_reference_archive(source, destination, expected, *, inputs=None, max_bytes=None):
    """Write a reference candidate, stopping once it cannot beat the size budget."""
    result_hash, answers = _result_answers(source.parent / "results.jsonl")
    first_rows = {}
    for row_id, answer in enumerate(answers):
        if len(answer) >= 64:
            first_rows.setdefault(answer, row_id)
    index = sorted(first_rows.items())
    del answers, first_rows
    if not index and not inputs:
        return False
    used = False
    from .json_io import _open_archive

    with ((_open_archive(source) if source.suffix == ".gz" else source.open("rb")) as incoming,
          destination.open("wb") as raw,
          gzip.GzipFile(fileobj=raw, mode="wb", compresslevel=6) as archive):
        archive.write((_MAGIC if inputs is None else _INPUT_MAGIC) + result_hash + expected)
        if inputs is not None:
            archive.write(inputs[0])
        for line in incoming:
            for tag, payload in _line_tokens(line, index, None if inputs is None else inputs[1]):
                archive.write(tag)
                if tag == b"L":
                    archive.write(_LENGTH.pack(len(payload)))
                elif tag == (b"R" if inputs is None else b"T"):
                    used = True
                archive.write(payload)
            if max_bytes is not None and raw.tell() > max_bytes:
                return False
    return used and (max_bytes is None or destination.stat().st_size <= max_bytes)


class ArchiveDigests(NamedTuple):
    journal: bytes
    compressed: bytes
    results: bytes | None = None
    inputs: bytes | None = None


class _HashingReader:
    """Hash exactly the compressed bytes consumed by the gzip decoder."""

    def __init__(self, source):
        self.source = source
        self.digest = hashlib.sha256()

    def read(self, size=-1):
        chunk = self.source.read(size)
        self.digest.update(chunk)
        return chunk


def verify_gzip_archive(path):
    """Hash a plain gzip and its decompressed payload in one sequential pass."""
    with Path(path).open("rb") as source:
        encoded = _HashingReader(source)
        with gzip.GzipFile(fileobj=encoded, mode="rb") as archive:
            payload_hash = hashlib.file_digest(archive, "sha256").digest()
    return ArchiveDigests(payload_hash, encoded.digest.digest())


def reference_header(stream):
    """Read the pinned results, original journal and optional validation-input digests."""
    magic = stream.read(len(_MAGIC))
    if magic not in (_MAGIC, _INPUT_MAGIC):
        raise ValueError("invalid evaluation journal archive header")
    size = 96 if magic == _INPUT_MAGIC else 64
    pins = stream.read(size)
    if len(pins) != size:
        raise ValueError("truncated evaluation journal archive header")
    return pins[:32], pins[32:64], pins[64:] or None


def verify_reference_archive(path, *, results=None, write=None, superseded_by=None,
                             result_dictionary=None, load_inputs=_input_values):
    """Verify the reconstruction, or identify a stale dictionary copy of a verified journal."""
    path = Path(path)
    results = Path(results) if results is not None else path.parent / "results.jsonl"
    result_hash, answers = result_dictionary if result_dictionary is not None else _result_answers(results)
    with path.open("rb") as source:
        encoded = _HashingReader(source)
        with gzip.GzipFile(fileobj=encoded, mode="rb") as archive:
            dictionary, expected, inputs = reference_header(archive)
            if dictionary != result_hash:
                if superseded_by is None or superseded_by != expected:
                    raise ValueError(f"evaluation results do not match the journal archive: {path}")
                # A non-deleting mirror can retain the old reference after a
                # regrade. Its declared payload must match the verified plain
                # gzip. Read to EOF as well, checking the encoded stream's CRC.
                while archive.read(65536):
                    pass
                return None
            targets = load_inputs(results, inputs) if inputs is not None else ()
            digest = hashlib.sha256()

            def emit(chunk):
                digest.update(chunk)
                if write is not None:
                    write(chunk)

            def read(size):
                chunk = archive.read(size)
                if len(chunk) != size:
                    raise ValueError(f"truncated evaluation journal archive: {path}")
                return chunk

            while tag := archive.read(1):
                if tag == b"L":
                    remaining = _LENGTH.unpack(read(_LENGTH.size))[0]
                    while remaining:
                        chunk = read(min(remaining, 65536))
                        emit(chunk)
                        remaining -= len(chunk)
                elif tag == b"R":
                    row, length, mode = _INDEX.unpack(read(_INDEX.size))
                    if row >= len(answers) or length > len(answers[row]):
                        raise ValueError(f"invalid evaluation journal reference: {path}")
                    emit(_literal(answers[row][:length], mode))
                elif tag == b"T" and inputs is not None:
                    row, mode = _INPUT_INDEX.unpack(read(_INPUT_INDEX.size))
                    if row >= len(targets):
                        raise ValueError(f"invalid validation input reference: {path}")
                    emit(_literal(targets[row], mode))
                else:
                    raise ValueError(f"invalid evaluation journal archive tag: {path}")
    if digest.digest() != expected:
        raise ValueError(f"reconstructed evaluation journal does not match its hash: {path}")
    return ArchiveDigests(digest.digest(), encoded.digest.digest(), result_hash, inputs)


def detach_validation_references(directory):
    """Keep archived journals readable when a new grade replaces their dictionary."""
    from .journal_backup import journal_lock
    from .json_io import stage_file

    for reference in directory.glob("*.jsonl.refs.gz"):
        journal = reference.with_name(reference.name.removesuffix(".refs.gz"))
        plain = journal.with_suffix(".jsonl.gz")
        with journal_lock(journal):
            if reference.is_symlink() or plain.is_symlink():
                raise ValueError(f"Unexpected validation journal link: {journal}")
            if plain.is_file():
                if verify_reference_archive(reference).journal != verify_gzip_archive(plain).journal:
                    raise ValueError(f"Conflicting validation journal archives: {journal}")
            else:
                with stage_file(plain) as staged:
                    with gzip.open(staged, "wb", compresslevel=6) as output:
                        expected = verify_reference_archive(reference, write=output.write).journal
                    if verify_gzip_archive(staged).journal != expected:
                        raise ValueError(f"Could not verify validation journal: {journal}")
            reference.unlink()


def reference_archive_sha256(path, *, results=None, write=None):
    return verify_reference_archive(path, results=results, write=write).journal


def decode_reference_archive(path, *, results=None):
    with BytesIO() as output:
        reference_archive_sha256(path, results=results, write=output.write)
        return output.getvalue()
