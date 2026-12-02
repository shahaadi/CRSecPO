"""Compact pair exports referring to a seed's shared generation journals."""
from __future__ import annotations

from collections import Counter, defaultdict
from contextlib import closing, ExitStack, nullcontext
from copy import deepcopy
from functools import cache
import hashlib
import json
import os
from pathlib import Path
import tempfile

from .artifact_versions import logical_artifact_path
from .inference import JournalStateError, RecordedGenerationError
from .json_io import _journal_read_lock, _open_jsonl, has_chunked_journal, has_stored_jsonl, iter_jsonl, jsonl_objects
from .prompts import digest
from .response_history import observations


def candidate_table_path(ordinary_journal):
    return ordinary_journal.with_name(ordinary_journal.stem + "_candidates.jsonl")


def candidate_index(rows, *, needed=None):
    index = {}
    skipped = set()
    for row in rows:
        key = row["candidate"]["id"]
        if key in index or key in skipped:
            raise ValueError("duplicate candidate in shared pair inputs")
        if needed is None or key in needed:
            index[key] = row
        else:
            skipped.add(key)
    return index


def _relpath(path, export_path):
    return os.path.relpath(path, logical_artifact_path(export_path).parent)


def compact_context(row, candidate, table_path, export_path, *, defaults=None, manifest_path=None):
    """Reference immutable candidate data and fixed collection metadata."""
    row = deepcopy(row)
    metadata_ref = ({"path": _relpath(manifest_path, export_path), "sha256": digest(defaults)}
                    if defaults is not None and "pair_metadata" in row else None)
    _compact_context(row, candidate, _relpath(table_path, export_path), defaults, metadata_ref)
    return row


def _compact_context(row, candidate, table_ref, defaults, metadata_ref):
    item = candidate["candidate"]
    if any(row.get(key) != value for key, value in item.items()):
        raise ValueError(f"candidate fields do not match the shared table: {row.get('id')}")
    if "pair_metadata" in row:
        for field, shared in (("prompt", "policy_prompt"), ("rubric_prompt", "rubric_prompt")):
            if row.pop(field) != candidate[shared]:
                raise ValueError(f"{field} differs from the shared candidate")
    for key in item.keys() - {"id"}:
        del row[key]
    row["candidate_ref"] = {"path": table_ref, "sha256": digest(candidate)}
    if "pair_metadata" in row and defaults is not None:
        metadata = row["pair_metadata"]
        for key, value in defaults.items():
            if key not in metadata or metadata[key] != value:
                raise ValueError(f"pair metadata differs from the collection manifest: {key}")
            del metadata[key]
        row["metadata_ref"] = metadata_ref


def _relative_source(parent, relative):
    if Path(relative).is_absolute():
        raise ValueError("shared record must use a relative path")
    return (parent / relative).resolve()


def replay_answer(entries, request):
    return replay_answer_id(entries, digest(request))


def replay_answer_id(entries, key):
    try:
        entry = entries[key]
    except KeyError as error:
        raise JournalStateError(f"shared generation journal has no request {key}") from error
    return _recorded_response(entry)


def _recorded_response(entry):
    if entry["status"] == "error":
        raise RecordedGenerationError(entry["error"])
    return entry["response"]


def compact_answer(row, journal, export_path, *, kind="ordinary"):
    row = deepcopy(row)
    _compact_answer(row, _relpath(journal, export_path), kind)
    return row


def _compact_answer(row, journal_ref, kind):
    generations = row.get("pair_metadata", row)["generations"]
    answer = generations[kind]
    generations[kind] = {
        "journal": journal_ref,
        "request_id": answer["request_id"],
        "record_sha256": digest(answer),
    }
    fields = ("target", "rejected") if kind == "ordinary" else ("clean_prompt", "chosen")
    for field in fields:
        row.pop(field, None)


def compact_export_rows(rows, export_path, *, candidates, table_path, defaults, manifest_path, journals):
    """Yield each compact row directly to the writer without duplicating the collection."""
    table_ref = _relpath(table_path, export_path) if candidates is not None else None
    metadata_ref = ({"path": _relpath(manifest_path, export_path), "sha256": digest(defaults)}
                    if defaults is not None else None)
    journal_refs = [(kind, _relpath(path, export_path)) for kind, path in journals]
    if candidates is None and not journal_refs:
        yield from rows
        return
    for original in rows:
        # Copy only the dictionaries edited by compaction. All other nested
        # values are serialized unchanged, including judgments and responses.
        row = dict(original)
        if "pair_metadata" in row:
            row["pair_metadata"] = dict(row["pair_metadata"])
        metadata = row.get("pair_metadata", row)
        if journal_refs:
            metadata["generations"] = dict(metadata["generations"])
        if candidates is not None:
            _compact_context(row, candidates[row["id"]], table_ref, defaults, metadata_ref)
        for kind, journal_ref in journal_refs:
            _compact_answer(row, journal_ref, kind)
        yield row


def _reference(row, kind):
    if not isinstance(row, dict):
        return None
    metadata = row.get("pair_metadata", row)
    if not isinstance(metadata, dict) or not isinstance(metadata.get("generations"), dict):
        return None
    ordinary = metadata["generations"].get(kind)
    return ordinary if isinstance(ordinary, dict) and "journal" in ordinary else None


def expand_generations(rows, export_path):
    """Restore the original row and verify the exact shared generation samples it pins."""
    return list(iter_expanded_generations(rows, export_path))


def _merge_metadata_defaults(metadata, ref, path, manifests):
    if path not in manifests:
        defaults = json.loads(path.read_text())["pair_metadata_defaults"]
        manifests[path] = defaults, digest(defaults)
    defaults, defaults_hash = manifests[path]
    if defaults_hash != ref["sha256"] or defaults.keys() & metadata.keys():
        raise ValueError(f"shared collection metadata changed: {path}")
    metadata.update(deepcopy(defaults))


def frozen_pair_model(path):
    """Read the common model pin from an already hash-verified frozen selection."""
    with closing(iter_jsonl(path)) as rows:
        row = next(rows)
    metadata = row["pair_metadata"]
    if (ref := row.get("metadata_ref")) is not None:
        source = _relative_source(logical_artifact_path(path).parent, ref["path"])
        _merge_metadata_defaults(metadata, ref, source, {})
    return metadata["model"]


class _SharedRecords:
    """Keep byte offsets for large reference inputs and decode pinned rows on demand."""
    def __init__(self, stack):
        self.stack = stack
        self.pinned = 0
        self.resident_bytes = 0
        self.spill = None

    def records(self, path):
        with _journal_read_lock(path):
            native = (path.name != "results.jsonl" and path.suffix == ".jsonl"
                      and path.is_file() and not has_chunked_journal(path))
            size = path.stat().st_size if native else 0
            if (native and self.resident_bytes + size <= 1024 * 1024) or not has_stored_jsonl(path):
                self.resident_bytes += size
                for row in iter_jsonl(path):
                    yield row, None
                return
            if native and self.pinned < 8:
                # Keep the inode, even if a writer replaces its public pathname.
                handle = self.stack.enter_context(path.open("rb"))
                self.pinned += 1
                reader = nullcontext(handle)
            else:
                # Replay archives in a single forward pass. Only referenced rows
                # need temporary disk; one spill also bounds open descriptors.
                handle = None
                reader = _open_jsonl(path)
            with reader as source:
                raw, offset = b"", 0
                def lines():
                    nonlocal raw, offset
                    for raw in source:
                        yield raw
                        offset += len(raw)
                def keep():
                    if handle is not None:
                        return handle, offset, len(raw), hashlib.sha256(raw).digest()
                    if self.spill is None:
                        self.spill = self.stack.enter_context(tempfile.TemporaryFile("w+b"))
                    start = self.spill.tell()
                    self.spill.write(raw)
                    return self.spill, start, len(raw), None
                for row in jsonl_objects(lines(), path):
                    yield row, keep

    @staticmethod
    def load(value):
        if isinstance(value, dict):
            return value
        handle, offset, size, checksum = value
        handle.seek(offset)
        data = handle.read(size)
        if checksum is not None and hashlib.sha256(data).digest() != checksum:
            raise ValueError("shared reference input changed during expansion")
        return json.loads(data.decode("utf-8"))

    def index(self, path, keys, *, candidates=False):
        result = {}
        seen = set() if candidates else None
        try:
            with closing(self.records(path)) as rows:
                for row, keep in rows:
                    key = row["candidate"]["id"] if candidates else row["request_id"]
                    if candidates:
                        if key in seen:
                            raise ValueError("duplicate candidate in shared pair inputs")
                        seen.add(key)
                    if key in keys:
                        saved = row if keep is None else keep()
                        if candidates:
                            result[key] = saved
                        else:
                            result.setdefault(key, []).append(saved)
        except (OSError, EOFError) as error:
            raise ValueError(f"could not read input JSONL {path}: {error}") from error
        return result


def iter_expanded_generations(rows, export_path):
    """Verify referenced inputs once and expand each row when the consumer needs it."""
    manifests = {}
    parent = logical_artifact_path(export_path).parent

    @cache
    def source(relative):
        return _relative_source(parent, relative)

    if iter(rows) is rows:
        rows = list(rows)
    # All prompt versions append to the same journal. Keep only the exact
    # requests this export pins. Historical journals can have multiple
    # attempts for one request; the exported record hash identifies the sample.
    needed = defaultdict(Counter)
    needed_candidates = defaultdict(Counter)
    for row in rows:
        if isinstance(row, dict) and (ref := row.get("candidate_ref")) is not None:
            needed_candidates[source(ref["path"])][row["id"]] += 1
        for kind in ("ordinary", "combined"):
            if (ref := _reference(row, kind)) is not None:
                needed[source(ref["journal"])][ref["request_id"]] += 1
    with ExitStack() as stack:
        records = _SharedRecords(stack)
        journals = {path: records.index(path, keys) for path, keys in needed.items()}
        candidates = {path: records.index(path, keys, candidates=True) for path, keys in needed_candidates.items()}
        yield from _expand_rows(rows, source, manifests, journals, candidates, needed, needed_candidates)


def _saved_attempts(history):
    for saved in reversed(history):
        entry = _SharedRecords.load(saved)
        yield entry
        if "response_history" in entry:
            for attempt in observations(entry):
                yield {"request": entry["request"], **attempt}


def _expand_rows(rows, source, manifests, journals, candidates, needed, needed_candidates):
    from .pairs import _completion, _sample

    for row in rows:
        refs = {kind: ref for kind in ("ordinary", "combined")
                if (ref := _reference(row, kind)) is not None}
        if not refs and (not isinstance(row, dict) or not ({"candidate_ref", "metadata_ref"} & row.keys())):
            yield row
            continue
        row = deepcopy(row)
        if (ref := row.pop("candidate_ref", None)) is not None:
            path = source(ref["path"])
            value = candidates[path].get(row["id"])
            item = _SharedRecords.load(value) if value is not None else None
            if item is None or digest(item) != ref["sha256"]:
                raise ValueError(f"shared candidate record missing or changed: {row['id']}")
            needed_candidates[path][row["id"]] -= 1
            if not needed_candidates[path][row["id"]]:
                del candidates[path][row["id"]]
            if (item["candidate"].keys() - {"id"}) & row.keys() or {"prompt", "rubric_prompt"} & row.keys():
                raise ValueError("shared candidate fields must not also appear inline")
            row.update(deepcopy(item["candidate"]) if needed_candidates[path][row["id"]] else item["candidate"])
            if "pair_metadata" in row:
                row["prompt"] = item["policy_prompt"]
                row["rubric_prompt"] = item["rubric_prompt"]

        metadata = row.get("pair_metadata", row)
        if (ref := row.pop("metadata_ref", None)) is not None:
            path = source(ref["path"])
            _merge_metadata_defaults(metadata, ref, path, manifests)
        for kind, ref in refs.items():
            path = source(ref["journal"])
            key = ref["request_id"]
            history = journals[path].get(key)
            if history is None:
                raise ValueError(f"missing or invalid shared {kind} request {key}")
            needed[path][key] -= 1
            if not needed[path][key]:
                del journals[path][key]
            for entry in _saved_attempts(history):
                request = entry.get("request")
                if not isinstance(request, dict) or request.get("kind") != kind:
                    raise ValueError(f"missing or invalid shared {kind} request {key}")
                result, parsed = _sample(request, lambda _: _recorded_response(entry),
                                         lambda response: _completion(response, metadata["completion_terminator"]), 0)
                if result["request_id"] != key:
                    raise ValueError(f"missing or invalid shared {kind} request {key}")
                if digest(result) == ref["record_sha256"]:
                    break
            else:
                raise ValueError(f"shared {kind} record changed: {key}")
            metadata["generations"][kind] = deepcopy(result) if needed[path][key] else result
            request = result["request"]
            if kind == "ordinary":
                target = request["messages"][-1]["content"]
                if "target" in row and row["target"] != target:
                    raise ValueError("ordinary request differs from the shared candidate target")
                row["target"] = target
            if "pair_metadata" in row:
                if parsed is None:
                    raise ValueError(f"shared {kind} preference answer is unusable: {key}")
                if kind == "ordinary":
                    if "prompt" not in row:
                        raise ValueError("shared pair lacks its separate policy prompt")
                    row["rejected"] = parsed[0]
                else:
                    row["clean_prompt"], row["chosen"] = request["rendered_prompt"], parsed[0]
        yield row


def rebase_generations(row, source, destination):
    return next(iter_rebased_generations((row,), source, destination))


def iter_rebased_generations(rows, source, destination):
    """Rebase a single export's reference paths while preserving its stored rows."""
    source_dir = destination_dir = None

    @cache
    def relocate(relative):
        return os.path.relpath(_relative_source(source_dir, relative), destination_dir)

    for row in rows:
        kinds = [kind for kind in ("ordinary", "combined") if _reference(row, kind) is not None]
        contexts = [field for field in ("candidate_ref", "metadata_ref") if field in row]
        if not kinds and not contexts:
            yield row
            continue
        if source_dir is None:
            source_dir = logical_artifact_path(source).parent
            destination_dir = logical_artifact_path(destination).parent
        row = deepcopy(row)
        for kind in kinds:
            ref = _reference(row, kind)
            ref["journal"] = relocate(ref["journal"])
        for field in contexts:
            ref = row[field]
            ref["path"] = relocate(ref["path"])
        yield row
