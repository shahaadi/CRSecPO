"""Lossless evaluation journal encoding using its readable results as a dictionary."""
from __future__ import annotations

import gzip
import hashlib
from io import BytesIO
import json
from pathlib import Path
import struct


_MAGIC = b"CRSECPO-EVAL-REFS-1\n"
_INDEX = struct.Struct(">IIB")
_LENGTH = struct.Struct(">I")


def _result_answers(path):
    result_hash = hashlib.sha256()
    answers = []
    with Path(path).open("rb") as source:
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


def _line_tokens(line, index):
    try:
        row = json.loads(line)
        response = row.get("response", {})
        selections = [(response.get("text"), 0), (response.get("answer_text"), 0)]
        request = row.get("request", {})
        if request.get("kind") == "evaluation_judge":
            answer = json.loads(request["messages"][-1]["content"]).get("anonymous_answer")
            selections.extend(((answer, 0), (answer, 1)))
    except (ValueError, TypeError, KeyError, IndexError, AttributeError):
        return [(b"L", line)]

    needles = {}
    for answer, mode in selections:
        if not isinstance(answer, str) or len(answer) < 64:
            continue
        for full, row_id in index.get(answer[:64], ()):
            if len(answer) <= len(full) <= len(answer) + 64 and full.startswith(answer):
                needles[_literal(answer, mode)] = (row_id, len(answer), mode)
                break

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
        tokens.append((b"R", _INDEX.pack(*ref)))
        cursor = end
    if cursor < len(line):
        tokens.append((b"L", line[cursor:]))
    return tokens


def write_reference_archive(source, destination, expected):
    """Write a compressed binary stream; return false when no references were useful."""
    result_hash, answers = _result_answers(source.parent / "results.jsonl")
    index = {}
    for row_id, answer in enumerate(answers):
        if len(answer) >= 64:
            index.setdefault(answer[:64], []).append((answer, row_id))
    used = False
    with source.open("rb") as incoming, gzip.open(destination, "wb", compresslevel=6) as archive:
        archive.write(_MAGIC + result_hash + expected)
        for line in incoming:
            for tag, payload in _line_tokens(line, index):
                archive.write(tag)
                if tag == b"L":
                    archive.write(_LENGTH.pack(len(payload)))
                else:
                    used = True
                archive.write(payload)
    return used


def reference_archive_sha256(path, *, results=None, write=None):
    """Verify the reconstructed bytes as they stream, optionally copying them to a sink."""
    path = Path(path)
    result_hash, answers = _result_answers(results or path.parent / "results.jsonl")
    with gzip.open(path, "rb") as archive:
        if archive.read(len(_MAGIC)) != _MAGIC or archive.read(32) != result_hash:
            raise ValueError(f"evaluation results do not match the journal archive: {path}")
        expected = archive.read(32)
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
            else:
                raise ValueError(f"invalid evaluation journal archive tag: {path}")
    if digest.digest() != expected:
        raise ValueError(f"reconstructed evaluation journal does not match its hash: {path}")
    return digest.digest()


def decode_reference_archive(path, *, results=None):
    with BytesIO() as output:
        reference_archive_sha256(path, results=results, write=output.write)
        return output.getvalue()
