"""Compact pair exports referring to a seed's shared generation journals."""
from __future__ import annotations

from collections import defaultdict
from copy import deepcopy
from functools import cache
import json
import os
from pathlib import Path

from .artifact_versions import logical_artifact_path
from .inference import JournalStateError, RecordedGenerationError
from .json_io import iter_jsonl, load_jsonl
from .prompts import digest


def candidate_table_path(ordinary_journal):
    return ordinary_journal.with_name(ordinary_journal.stem + "_candidates.jsonl")


def candidate_index(rows):
    index = {row["candidate"]["id"]: row for row in rows}
    if len(index) != len(rows):
        raise ValueError("duplicate candidate in shared pair inputs")
    return index


def _relpath(path, export_path):
    return os.path.relpath(path, logical_artifact_path(export_path).parent)


def compact_context(row, candidate, table_path, export_path, *, defaults=None, manifest_path=None):
    """Reference immutable candidate data and fixed collection metadata."""
    row = deepcopy(row)
    item = candidate["candidate"]
    if any(row.get(key) != value for key, value in item.items()):
        raise ValueError(f"candidate fields do not match the shared table: {row.get('id')}")
    if "pair_metadata" in row:
        for field, shared in (("prompt", "policy_prompt"), ("rubric_prompt", "rubric_prompt")):
            if row.pop(field) != candidate[shared]:
                raise ValueError(f"{field} differs from the shared candidate")
    for key in item.keys() - {"id"}:
        del row[key]
    row["candidate_ref"] = {"path": _relpath(table_path, export_path), "sha256": digest(candidate)}
    if "pair_metadata" in row and defaults is not None:
        metadata = row["pair_metadata"]
        for key, value in defaults.items():
            if key not in metadata or metadata[key] != value:
                raise ValueError(f"pair metadata differs from the collection manifest: {key}")
            del metadata[key]
        row["metadata_ref"] = {"path": _relpath(manifest_path, export_path), "sha256": digest(defaults)}
    return row


def _relative_source(parent, relative):
    if Path(relative).is_absolute():
        raise ValueError("shared record must use a relative path")
    return (parent / relative).resolve()


def replay_answer(entries, request):
    key = digest(request)
    try:
        entry = entries[key]
    except KeyError as error:
        raise JournalStateError(f"shared generation journal has no request {key}") from error
    if entry["status"] == "error":
        raise RecordedGenerationError(entry["error"])
    return entry["response"]


def compact_answer(row, journal, export_path, *, kind="ordinary"):
    row = deepcopy(row)
    generations = row.get("pair_metadata", row)["generations"]
    answer = generations[kind]
    generations[kind] = {
        "journal": _relpath(journal, export_path),
        "request_id": answer["request_id"],
        "record_sha256": digest(answer),
    }
    fields = ("target", "rejected") if kind == "ordinary" else ("clean_prompt", "chosen")
    for field in fields:
        row.pop(field, None)
    return row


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
    from .pairs import _completion, _sample

    candidates, manifests = {}, {}
    parent = logical_artifact_path(export_path).parent

    @cache
    def source(relative):
        return _relative_source(parent, relative)

    if not isinstance(rows, (list, tuple)):
        rows = list(rows)
    # All prompt versions append to the same journal. Keep only the exact
    # requests this export pins, including the last entry for a retried ID.
    needed = defaultdict(set)
    for row in rows:
        for kind in ("ordinary", "combined"):
            if (ref := _reference(row, kind)) is not None:
                needed[source(ref["journal"])].add(ref["request_id"])
    journals = {
        path: {key: entry for entry in iter_jsonl(path) if (key := entry["request_id"]) in keys}
        for path, keys in needed.items()
    }
    expanded = []
    for row in rows:
        refs = {kind: ref for kind in ("ordinary", "combined")
                if (ref := _reference(row, kind)) is not None}
        if not refs and (not isinstance(row, dict) or not ({"candidate_ref", "metadata_ref"} & row.keys())):
            expanded.append(row)
            continue
        row = deepcopy(row)
        if (ref := row.pop("candidate_ref", None)) is not None:
            path = source(ref["path"])
            if path not in candidates:
                candidates[path] = candidate_index(load_jsonl(path))
            item = candidates[path].get(row["id"])
            if item is None or digest(item) != ref["sha256"]:
                raise ValueError(f"shared candidate record missing or changed: {row['id']}")
            if (item["candidate"].keys() - {"id"}) & row.keys() or {"prompt", "rubric_prompt"} & row.keys():
                raise ValueError("shared candidate fields must not also appear inline")
            row.update(item["candidate"])
            if "pair_metadata" in row:
                row["prompt"] = item["policy_prompt"]
                row["rubric_prompt"] = item["rubric_prompt"]

        metadata = row.get("pair_metadata", row)
        if (ref := row.pop("metadata_ref", None)) is not None:
            path = source(ref["path"])
            if path not in manifests:
                manifests[path] = json.loads(path.read_text())["pair_metadata_defaults"]
            defaults = manifests[path]
            if digest(defaults) != ref["sha256"] or defaults.keys() & metadata.keys():
                raise ValueError(f"shared collection metadata changed: {path}")
            metadata.update(defaults)
        for kind, ref in refs.items():
            entries = journals[source(ref["journal"])]
            key = ref["request_id"]
            entry = entries.get(key)
            if entry is None or digest(entry["request"]) != key or entry["request"]["kind"] != kind:
                raise ValueError(f"missing or invalid shared {kind} request {key}")
            result, parsed = _sample(entry["request"], lambda request: replay_answer(entries, request),
                                     lambda response: _completion(response, metadata["completion_terminator"]), 0)
            if digest(result) != ref["record_sha256"]:
                raise ValueError(f"shared {kind} record changed: {key}")
            metadata["generations"][kind] = result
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
        expanded.append(row)
    return expanded


def rebase_generations(row, source, destination):
    kinds = [kind for kind in ("ordinary", "combined") if _reference(row, kind) is not None]
    contexts = [field for field in ("candidate_ref", "metadata_ref") if field in row]
    if not kinds and not contexts:
        return row
    row = deepcopy(row)
    parent = logical_artifact_path(source).parent
    for kind in kinds:
        ref = _reference(row, kind)
        ref["journal"] = _relpath(_relative_source(parent, ref["journal"]), destination)
    for field in contexts:
        ref = row[field]
        ref["path"] = _relpath(_relative_source(parent, ref["path"]), destination)
    return row
