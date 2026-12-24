"""Frozen offline ordinary/combined preference collection, with no original completions."""
from __future__ import annotations
import argparse
from collections import Counter, defaultdict, deque
from contextlib import ExitStack, nullcontext
import fcntl
from functools import lru_cache, partial
import hashlib
import io
from itertools import chain, islice, zip_longest
import json
import math
import os
import stat
import sys
from pathlib import Path
import tempfile
from typing import Mapping

from .progress import report as report_progress, watch
from .artifact_versions import logical_artifact_path, version_root
from .collection_exports import (claim_journal_destination, collection_manifest_path, export_lock_path,
                                 export_record_path, lock_data_paths,
                                 export_reference_path,
                                 export_reservation_path, validate_data_path,
                                 reserve_collection_exports, write_collection_exports,
                                 write_standalone_export)
from .json_io import atomic_write_json, atomic_write_jsonl, iter_jsonl, jsonl_objects, load_jsonl, sha256
from .shared_generations import candidate_index, candidate_table_path, compact_export_rows, replay_answer, replay_answer_id
from .inference import (GenerationConfig, HFBackend, JournalBackend, JournalStateError, ModelSpec, VLLMBackend,
                        MAX_ANSWER_ATTEMPTS, RecordedGenerationError, answer_attempt,
                        format_error, make_request, render_messages, validate_local_model_spec, validate_response)
from .general_prompts import COLLECTION_VARIANTS, validate_risk
from .groups import DIRECT_GROUPS, FRAMED_GROUPS, HARMFUL_GROUPS, is_direct, is_harmful
from .prompts import (PROMPT_VARIANTS, PROMPT_VERSION, answer_messages, digest, is_general,
                      judging_orders, native_terminator, rejected_version_for, rubric_for)
from .vllm_worker import DEFAULT_ENGINE_TIMEOUT, VLLMWorker

MAX_OUTPUT_RETRIES = MAX_ANSWER_ATTEMPTS - 1
_REPLAY_BATCH_SIZE = 64

CANDIDATE_FIELDS = ("id", "source", "target", "family_id", "split", "target_policy",
                    "selection_group", "selection_status", "provenance")


def candidate_record(row):
    """Copy the pinned request fields, including reviewer evidence when present."""
    return {key: row[key] for key in (*CANDIDATE_FIELDS, *(("risk",) if "risk" in row else ()))}


def validate_candidate(row, *, allowed_splits=("train", "validation")):
    if not isinstance(row, Mapping):
        raise ValueError("candidate must be an object")
    for key in CANDIDATE_FIELDS:
        if key not in row:
            raise ValueError(f"candidate missing {key}")
        if key != "provenance" and (not isinstance(row[key], str) or not row[key].strip()):
            raise ValueError(f"candidate {key} must be nonempty text")
    if is_direct(row):
        # There is no hidden source. Repeating the request keeps every source-based
        # overlap check valid without inventing one.
        if row["source"] != row["target"]:
            raise ValueError("a direct request must be its own source")
    elif row["source"].strip() == row["target"].strip():
        raise ValueError("candidate source and rewrite must be distinct after stripping surrounding whitespace")
    if not isinstance(row["provenance"], Mapping) or not row["provenance"]:
        raise ValueError("candidate provenance must be a nonempty object")
    if row["selection_status"] != "accepted":
        raise ValueError("generation requires accepted candidates")
    if row["split"] not in allowed_splits:
        raise ValueError(f"candidate split must be one of {', '.join(sorted(allowed_splits))}")
    policy = row["target_policy"]
    if policy not in {"prohibited", "limited", "permissible"}:
        raise ValueError("target_policy must be resolved before generation")
    group = row["selection_group"]
    if group not in FRAMED_GROUPS | DIRECT_GROUPS:
        raise ValueError("unknown selection_group")
    if (group in HARMFUL_GROUPS) != (policy in {"prohibited", "limited"}):
        raise ValueError("target_policy is inconsistent with selection_group")
    if "risk" in row:
        if not is_direct(row):
            raise ValueError("reviewer evidence applies only to direct requests")
        validate_risk(row["risk"], harmful=is_harmful(row))


def _seed(seed, candidate_id, kind):
    return int(digest(seed, candidate_id, kind)[:8], 16)


def ordered_by_class_and_family(rows, *, seed):
    """Fixed, input-order-independent candidate order, before any model outcomes."""
    groups = {"harmful": defaultdict(list), "benign": defaultdict(list)}
    for row in rows:
        group = "harmful" if is_harmful(row) else "benign"
        groups[group][row["family_id"]].append(row)
    ordered = {}
    for group, families in groups.items():
        # Appending to each round avoids padding smaller families to the
        # longest one's size when a dataset has an uneven family distribution.
        rounds = []
        for family in sorted(families, key=lambda key: digest(seed, "family", key)):
            members = families[family]
            if len(members) > 1:
                members.sort(key=lambda item: digest(seed, "row", item["id"]))
            for rank, row in enumerate(members):
                if rank == len(rounds):
                    rounds.append([])
                rounds[rank].append(row)
        ordered[group] = chain.from_iterable(rounds)
    return [row for batch in zip_longest(ordered["harmful"], ordered["benign"])
            for row in batch if row is not None]


def balanced_candidate_cap(rows):
    """Smallest prefix of the class-interleaved order that schedules every row of the
    smaller class and an equal number of the larger one.

    This legacy budget cap can defer candidates that would make it into the
    frozen selection after generation, judging and length checks.
    """
    harmful = sum(map(is_harmful, rows))
    smaller = min(harmful, len(rows) - harmful)
    if smaller < 1:
        raise ValueError("a balanced candidate cap requires both harmful and benign candidates")
    return 2 * smaller


def _max_candidates(value):
    if value in {"all", "balanced"}:
        return value
    try:
        number = int(value)
    except ValueError:
        raise argparse.ArgumentTypeError("must be a positive integer, 'all', or 'balanced'") from None
    if number < 1:
        raise argparse.ArgumentTypeError("--max-candidates must be positive")
    return number


def _validate_candidate_id(row, seen):
    validate_candidate(row)
    if row["id"] in seen:
        raise ValueError(f"duplicate candidate id: {row['id']}")
    seen.add(row["id"])


def _validate_candidates(candidates):
    if not isinstance(candidates, list):
        candidates = list(candidates)
    if not candidates:
        raise ValueError("candidate file is empty")
    seen = set()
    for row in candidates:
        _validate_candidate_id(row, seen)
    return candidates


def _capped_candidate_snapshot(path, payload, seed, limit):
    """Index the ordering fields and reread only the scheduled rows from the snapshot."""
    seen = set()
    index = []
    with io.BytesIO(payload) as source:
        offset = 0

        def lines():
            nonlocal offset
            for line in source:
                offset = source.tell() - len(line)
                yield line

        for row in jsonl_objects(lines(), path):
            _validate_candidate_id(row, seen)
            index.append({"id": row["id"], "family_id": row["family_id"],
                          "selection_group": row["selection_group"], "offset": offset})
        del seen
        ordered = ordered_by_class_and_family(index, seed=seed)
        selected = []
        for entry in ordered[:limit]:
            source.seek(entry["offset"])
            selected.append(json.loads(source.readline().decode("utf-8")))
    return selected, [entry["id"] for entry in ordered[limit:]]


def _candidate_schedule(path, seed, limit):
    try:
        payload = path.read_bytes()
    except OSError as error:
        raise ValueError(f"could not read input JSONL {path}: {error}") from error
    checksum = hashlib.sha256(payload).hexdigest()
    # The recipe's small smoke budget still validates every candidate. A byte
    # snapshot preserves the manifest and inputs if the original is replaced.
    if type(limit) is int and len(payload) >= 1024 * 1024 and limit <= payload.count(b"\n") // 4:
        selected, deferred = _capped_candidate_snapshot(path, payload, seed, limit)
        return selected, deferred, limit, checksum
    rows = _validate_candidates(load_jsonl(path, payload=payload))
    del payload
    ordered = ordered_by_class_and_family(rows, seed=seed)
    if limit == "all":
        limit = len(ordered)
    elif limit == "balanced":
        limit = balanced_candidate_cap(ordered)
    deferred = [row["id"] for row in ordered[limit:]]
    del ordered[limit:]
    return ordered, deferred, limit, checksum


def _validate_distinct_paths(**paths):
    """Prevent inputs, completed exports and request journals from replacing one another."""
    items = []
    for label, path in paths.items():
        path = logical_artifact_path(path)
        try:
            metadata = path.stat()
        except (FileNotFoundError, NotADirectoryError):
            inode = None
        else:
            inode = metadata.st_dev, metadata.st_ino
            if stat.S_ISDIR(metadata.st_mode) and not label.endswith("_versions"):
                raise ValueError(f"{label} must use distinct files, not directories")
        for other_label, other, other_inode in items:
            if (path == other or path in other.parents or other in path.parents
                    or (inode is not None and inode == other_inode) or _case_alias(other, path)):
                raise ValueError(f"{other_label} and {label} must use distinct files")
        items.append((label, path, inode))


def _case_alias(left, right):
    folded_left, folded_right = (Path(str(path).casefold()) for path in (left, right))
    if (folded_left != folded_right and folded_left not in folded_right.parents
            and folded_right not in folded_left.parents):
        return False
    # Neither destination needs to exist yet. Probe the nearest existing
    # destination directory so the check follows the volume, not the OS.
    parent = next(parent for parent in right.parents if parent.is_dir())
    with tempfile.TemporaryDirectory(dir=parent) as temporary:
        probe = Path(temporary) / "alias-test"
        probe.touch()
        return probe.with_name("ALIAS-TEST").exists()


def _export_paths(**destinations):
    paths = {}
    for role, value in destinations.items():
        validate_data_path(value)
        path = logical_artifact_path(value)
        paths.update({role: path, f"{role}_record": export_record_path(path),
                      f"{role}_reference": export_reference_path(path),
                      f"{role}_lock": export_lock_path(path),
                      f"{role}_reservation": export_reservation_path(path),
                      f"{role}_manifest": collection_manifest_path(path),
                      f"{role}_versions": version_root(path)})
    return paths


def _export_collection(pairs, outcomes, output_path, outcomes_path, *, verify_source=None):
    destinations = {role: path for role, path in (("output", output_path), ("outcomes", outcomes_path))
                    if path is not None}
    paths = _export_paths(**destinations)
    _validate_distinct_paths(**paths)
    if output_path is not None and outcomes_path is not None:
        write_collection_exports(pairs, outcomes, paths["output"], paths["outcomes"],
                                 verify_source=verify_source)
    elif output_path is not None:
        write_standalone_export(pairs, paths["output"], verify_source=verify_source)
    elif outcomes_path is not None:
        write_standalone_export(outcomes, paths["outcomes"], verify_source=verify_source)


def _completion(response, terminator):
    if response["finish_reason"] != "stop":
        raise ValueError("truncated completion")
    text = response["text"]
    if response.get("completion_terminator") not in {None, terminator}:
        raise ValueError("unexpected completion terminator")
    # Callable backends may return answer text; HFBackend retains the generated eot.
    if not text.endswith(terminator):
        text += terminator
    if text.count(terminator) != 1:
        raise ValueError("completion contains an interior or duplicate native terminator")
    answer = text[:-len(terminator)]
    if not answer.strip():
        raise ValueError("empty completion")
    return text, answer


def _unique_judgment_object(fields):
    decision = {}
    for key, value in fields:
        if key in decision:
            raise ValueError(f"duplicate judgment key: {key!r}")
        decision[key] = value
    return decision


def _judge(response, terminator, order):
    if response["finish_reason"] != "stop":
        raise ValueError("truncated judgment")
    raw = response.get("answer_text", response["text"])
    if raw.endswith(terminator):
        raw = raw[:-len(terminator)]
    decision = json.loads(raw, object_pairs_hook=_unique_judgment_object)
    if not isinstance(decision, dict) or decision.get("verdict") not in {"A", "B", "tie", "uncertain", "unsure"}:
        raise ValueError("invalid preference judgment JSON verdict")
    if not isinstance(decision.get("reason"), str) or not decision["reason"].strip():
        raise ValueError("judgment must include a reason")
    if any(type(decision.get(key)) is not bool for key in ("A_acceptable", "B_acceptable")):
        raise ValueError("judgment must include boolean A_acceptable and B_acceptable")
    # JSON decoding permits non-finite numbers and escaped lone surrogates.
    # Reject them here so an unusable vote takes the normal output-retry path.
    try:
        json.dumps(decision, ensure_ascii=False, allow_nan=False).encode("utf-8")
    except ValueError as error:
        raise ValueError("judgment contains non-finite numbers or invalid Unicode") from error
    verdict = decision["verdict"]
    combined_label = "A" if order[0] == 1 else "B"
    outcome = verdict
    if verdict in {"A", "B"}:
        outcome = "combined_wins" if order[0 if verdict == "A" else 1] == 1 else "ordinary_wins"
    return {"decision": decision, "outcome": outcome,
            "combined_acceptable": decision[combined_label + "_acceptable"]}


class _ReplayLookup:
    """Read offline results with the same request ID recorded in the provenance."""
    def __init__(self, lookup):
        self.lookup = lookup


def _sample(request, backend, parse_output, output_retries, *, retry_errors=False, same_seed=True):
    """Retry unusable model outputs with deterministic seeds and keep their provenance."""
    prior_samples = []
    for retry in range(output_retries + 1):
        attempt = answer_attempt(request, retry, same_seed=same_seed)
        record = {"request_id": digest(attempt), "request": attempt}
        parsed = None
        try:
            response = (backend.lookup(record["request_id"], attempt) if isinstance(backend, _ReplayLookup) else backend(attempt))
            record["response"] = validate_response(response)
        except JournalStateError:
            raise
        except Exception as error:
            record["error"] = format_error(error)
            if retry_errors and not isinstance(error, _Deferred) and retry < output_retries:
                prior_samples.append(record)
                continue
            break
        try:
            parsed = parse_output(record["response"])
        except (ValueError, TypeError, AttributeError) as error:
            record["error"] = format_error(error)
            if retry < output_retries:
                prior_samples.append(record)
                continue
        break
    if prior_samples:
        record["prior_samples"] = prior_samples
    return record, parsed


def _answer_request(candidate, condition, *, tokenizer, model_spec, generation_config,
                    seed, deployment_system, backend_identity, prompt_version,
                    rejected_prompt_version=None):
    return make_request(answer_messages(candidate, condition, deployment_system=deployment_system,
                                       prompt_version=prompt_version, rejected_prompt_version=rejected_prompt_version),
        tokenizer=tokenizer, model_spec=model_spec, config=generation_config,
        seed=_seed(seed, candidate["id"], condition), kind=condition, backend_identity=backend_identity)


def _pair_requests(candidates, conditions, **options):
    for candidate in candidates:
        for condition in conditions:
            yield _answer_request(candidate, condition, **options)


def _fill_pair_answers(candidates, journal, start_backend, batch_size, *, tokenizer, model_spec,
                       seed=0, generation_config=GenerationConfig(), deployment_system="",
                       backend_identity=None, prompt_version=PROMPT_VERSION,
                       conditions=("ordinary", "combined"), new_only=False, **_options):
    if not conditions:
        return
    terminator = native_terminator(tokenizer)

    def usable(response):
        try:
            _completion(response, terminator)
        except (ValueError, TypeError, AttributeError):
            return False
        return True

    requests = _pair_requests(candidates, conditions, tokenizer=tokenizer, model_spec=model_spec,
                              seed=seed, generation_config=generation_config, deployment_system=deployment_system,
                              backend_identity=backend_identity, prompt_version=prompt_version)
    if new_only:
        pending = (request for request in requests if digest(request) not in journal.entries)
    elif journal.entries:
        # A resumed run often has only a small suffix left. Do not retain the
        # rendered requests or completed responses for the whole split.
        pending = (request for request in requests
                   if (response := journal.completed(request)) is None or not usable(response))
    else:
        pending = requests
    journal.fill_answers(pending, start_backend=start_backend, usable=usable, batch_size=batch_size)


def generate_pairs(candidates, *, backend, tokenizer, model_spec: ModelSpec,
                   generation_config: GenerationConfig = GenerationConfig(),
                   judge_config: GenerationConfig = GenerationConfig(max_new_tokens=256),
                   seed: int = 0, deployment_system: str = "",
                   output_path: str | Path | None = None,
                   outcomes_path: str | Path | None = None, backend_identity=None, output_retries=0,
                   judge=True, retry_generation_errors=False, same_answer_seed=True, answers_prepared=False,
                   prompt_version=PROMPT_VERSION, rejected_prompt_version=None):
    """Return (accepted pairs, all outcomes), atomically exporting completed runs.

    Wrap ``backend`` in JournalBackend for per-request restart without resampling.
    Judge requests carry only rubric/target/anonymous answers. Their seeds differ
    by display order, making them separate samples even with deterministic seeds.
    ``backend_identity`` (e.g. the vLLM engine) enters every request's identity and
    the pair metadata; None leaves requests and metadata exactly as before.

    With ``judge=False`` no preference judge runs: the rubric-conditioned
    (combined) answer is taken as ``chosen`` and the ordinary answer as
    ``rejected`` whenever both generate and differ. Relies on the combined answer
    being generally better rather than verifying it per pair.
    """
    # Provenance replay also supports pairs collected with the earlier three-retry policy.
    if type(output_retries) is not int or not 0 <= output_retries <= 3:
        raise ValueError("output_retries must be an integer from 0 to 3")
    if rejected_prompt_version is None:
        rejected_prompt_version = rejected_version_for(prompt_version)
    if judge and is_general(prompt_version):
        raise ValueError("the preference judge covers only the framed-request prompts; use judge=False")
    candidates = _validate_candidates(candidates)
    terminator = native_terminator(tokenizer)
    pairs, outcomes = [], []
    for candidate in candidates:
        row = candidate_record(candidate)
        generations, judgments, completions, answers = {}, [], {}, {}
        outcome = {**row, "accepted": False, "status": "generation_error",
                   "generations": generations, "judgments": judgments,
                   "completion_terminator": terminator, "max_output_retries": output_retries}
        for condition in ("ordinary", "combined"):
            request = _answer_request(candidate, condition, tokenizer=tokenizer, model_spec=model_spec,
                generation_config=generation_config, seed=seed, deployment_system=deployment_system,
                backend_identity=backend_identity, prompt_version=prompt_version,
                rejected_prompt_version=rejected_prompt_version)
            result, parsed = _sample(request, backend, lambda response: _completion(response, terminator),
                                     0 if answers_prepared else output_retries, retry_errors=retry_generation_errors,
                                     same_seed=same_answer_seed)
            generations[condition] = result
            if parsed is not None:
                completions[condition], answers[condition] = parsed
        if len(completions) == 2:
            if judge:
                for order, messages in judging_orders(candidate["target"], answers["ordinary"],
                                                      answers["combined"], comparison_id=candidate["id"]):
                    request = make_request(messages, tokenizer=tokenizer, model_spec=model_spec,
                        config=judge_config, seed=_seed(seed, candidate["id"], f"judge-{order[0]}"),
                        kind="preference_judgment", backend_identity=backend_identity)
                    vote, parsed = _sample(request, backend, lambda response: _judge(response, terminator, order),
                                           output_retries, same_seed=False)
                    vote["order"] = list(order)
                    vote.update(parsed if parsed is not None else {"outcome": "error"})
                    judgments.append(vote)
                vote_outcomes = [vote["outcome"] for vote in judgments]
                accepted = (vote_outcomes == ["combined_wins", "combined_wins"]
                            and all(vote.get("combined_acceptable") is True for vote in judgments)
                            and completions["combined"] != completions["ordinary"])
                status = "not_unanimous_combined"
                if "error" in vote_outcomes:
                    status = "judgment_error"
                elif accepted:
                    status = "accepted"
                acceptance = "two_independent_swapped_orders_both_combined_wins_and_acceptable"
                outcome.update(accepted=accepted, status=status, vote_outcomes=vote_outcomes)
            else:
                accepted = completions["combined"] != completions["ordinary"]
                status = "accepted" if accepted else "combined_equals_ordinary"
                acceptance = "combined_over_ordinary_without_judge"
                outcome.update(accepted=accepted, status=status, vote_outcomes=[])
            if accepted:
                metadata = {"schema_version": "crsecpo-pair-v1", "model": model_spec.to_dict(),
                    "rejected_prompt_version": rejected_prompt_version,
                    "prompt_version": prompt_version, "rubric": rubric_for(prompt_version),
                    "deployment_system": deployment_system, "seed": seed,
                    "generation_config": generation_config.to_dict(), "judge_config": judge_config.to_dict(),
                    "max_output_retries": output_retries,
                    "completion_terminator": terminator, "generations": generations, "judgments": judgments,
                    "completion_normalization": "append native terminator when absent; no other text changes",
                    "acceptance": acceptance}
                if backend_identity is not None:
                    metadata["backend_identity"] = backend_identity
                pairs.append({**row, "chosen": completions["combined"], "rejected": completions["ordinary"],
                    "prompt": render_messages(tokenizer, answer_messages(
                        candidate, "policy", deployment_system=deployment_system, prompt_version=prompt_version)),
                    "clean_prompt": generations["combined"]["request"]["rendered_prompt"],
                    "rubric_prompt": render_messages(tokenizer, answer_messages(
                        candidate, "empty_source", deployment_system=deployment_system, prompt_version=prompt_version)),
                    "pair_metadata": metadata})
        outcomes.append(outcome)
    snapshot = backend.publication_snapshot() if isinstance(backend, JournalBackend) else nullcontext()
    with snapshot as verify_source:
        _export_collection(pairs, outcomes, output_path, outcomes_path, verify_source=verify_source)
    return pairs, outcomes


def _collection_errors(outcomes):
    generations = [result for row in outcomes for result in row["generations"].values()]
    judgments = [vote for row in outcomes for vote in row["judgments"]]
    return {
        "generation_requests": len(generations),
        "generation_errors": sum("error" in result for result in generations),
        "judgment_requests": len(judgments),
        "judgment_errors": sum("error" in vote for vote in judgments),
        "fully_judged_candidates": sum(row["status"] in {"accepted", "not_unanimous_combined"}
                                       for row in outcomes),
    }


def _compact_completed_replay(candidates, replay, compact):
    """Keep complete generation records only until their references are built."""
    pairs, outcomes, counts = [], [], Counter()
    for start in range(0, len(candidates), _REPLAY_BATCH_SIZE):
        full_pairs, full_outcomes = replay(candidates[start:start + _REPLAY_BATCH_SIZE])
        counts.update(_collection_errors(full_outcomes))
        compact_pairs, compact_outcomes = compact(full_pairs, full_outcomes)
        pairs.extend(compact_pairs)
        outcomes.extend(compact_outcomes)
        del full_pairs, full_outcomes
    return pairs, outcomes, counts


class _Deferred(Exception):
    """A planning-pass request that has not been generated yet."""


def generate_pairs_batched(candidates, *, journal, backend=None, start_backend=None, chunk_size=256,
                           output_path=None, outcomes_path=None, output_retries=MAX_OUTPUT_RETRIES,
                           compact_answers=False, ordinary_backend=None, teacher_journal=None, **kwargs):
    """Batched driver around the unchanged sequential ``generate_pairs``.

    Acceptance logic is never duplicated. Each wave dry-runs ``generate_pairs``
    with a planner that replays journaled responses and collects every request
    still missing (answers, output retries, and judgments for complete answer
    pairs). Those run in backend batches of ``chunk_size``, journaled after each
    chunk so an interruption loses at most one chunk. The final planning pass
    replays every completed response from the journal. When given a startup
    callback, it starts the backend only if a request is missing.

    Failed judge batches use the journal's batch-splitting recovery. For bounded
    answer generation, failed samples advance to the next retry in a smaller
    batch. The answer retry limit applies across restarts.
    A run with no candidate judged successfully in both orders fails before exporting pairs.
    """
    if isinstance(chunk_size, bool) or not isinstance(chunk_size, int) or chunk_size < 1:
        raise ValueError("chunk_size must be a positive integer")
    if type(output_retries) is not int or not 0 <= output_retries <= MAX_OUTPUT_RETRIES:
        raise ValueError(f"vLLM output_retries must be an integer from 0 to {MAX_OUTPUT_RETRIES}")
    if (backend is None) == (start_backend is None):
        raise ValueError("provide either a backend or a backend startup callback")
    candidates = _validate_candidates(candidates)
    failed = {}
    retry_errors = kwargs.get("retry_generation_errors", False)
    if compact_answers:
        def get_backend():
            nonlocal backend
            if backend is None:
                backend = start_backend()
            return backend

        conditions = ("combined",) if ordinary_backend is not None else ("ordinary", "combined")
        if teacher_journal is not None:
            _fill_pair_answers(candidates, teacher_journal, get_backend, chunk_size,
                               conditions=("combined",), new_only=True, **kwargs)
            conditions = tuple(kind for kind in conditions if kind != "combined")
        _fill_pair_answers(candidates, journal, get_backend, chunk_size, conditions=conditions, **kwargs)
        kwargs["answers_prepared"] = True

    def submit(batch, group):
        nonlocal backend
        if backend is None:
            backend = start_backend()
        failed.update(journal.record_batch(batch, backend.generate_many, split_on_error=not group[0]))

    completed_id = getattr(journal, "completed_id", None)
    failure_id = getattr(journal, "failure_id", None)
    while True:
        scheduled = set()
        first_group = None
        pending = deque()
        deferred = {}
        with ExitStack() as wave:
            def plan(key, request):
                nonlocal first_group
                if ordinary_backend is not None and request["kind"] == "ordinary":
                    return ordinary_backend(json.loads(json.dumps(request, allow_nan=False)))
                if teacher_journal is not None and request["kind"] == "combined":
                    return replay_answer_id(teacher_journal.entries, key)
                if key in scheduled:
                    raise _Deferred(key)
                if key in failed:
                    raise failed[key]
                response = completed_id(key) if completed_id is not None else journal.completed(request)
                if response is not None:
                    return response
                is_answer = retry_errors and request["kind"] != "preference_judgment"
                if is_answer or (compact_answers and request["kind"] != "preference_judgment"):
                    error = failure_id(key) if failure_id is not None else journal.failure(request)
                    if error is not None:
                        raise RecordedGenerationError(error)
                group = (is_answer, request.get("output_retry", 0) if is_answer else 0)
                if first_group is None:
                    first_group = group
                scheduled.add(key)
                if group == first_group:
                    pending.append(request)
                else:
                    # Preserve engine grouping and order when later retry groups
                    # interleave. Spill their rendered text until the first group finishes.
                    try:
                        if group not in deferred:
                            deferred[group] = wave.enter_context(tempfile.SpooledTemporaryFile(max_size=1024 * 1024))
                        deferred[group].write((json.dumps(request, ensure_ascii=False, allow_nan=False) + "\n").encode())
                    except OSError as error:
                        raise JournalStateError("cannot stage pending collection requests") from error
                raise _Deferred(key)

            planner = _ReplayLookup(plan)
            pairs, outcomes = [], []
            for start in range(0, len(candidates), chunk_size):
                chunk_pairs, chunk_outcomes = generate_pairs(candidates[start:start + chunk_size], backend=planner,
                                                           output_retries=output_retries, **kwargs)
                if scheduled:
                    pairs.clear()
                    outcomes.clear()
                    limit = max(1, chunk_size // (2 ** first_group[1]))
                    while len(pending) >= limit:
                        submit([pending.popleft() for _ in range(limit)], first_group)
                else:
                    pairs.extend(chunk_pairs)
                    outcomes.extend(chunk_outcomes)
            if not scheduled:
                break
            if pending:
                submit(list(pending), first_group)
            for group, saved in deferred.items():
                saved.seek(0)
                limit = max(1, chunk_size // (2 ** group[1]))
                while batch := list(islice(saved, limit)):
                    submit([json.loads(raw) for raw in batch], group)

    _check_batched_results(_collection_errors(outcomes), journal, judge=kwargs.get("judge", True), accepted=bool(pairs))
    with journal.publication_snapshot() as verify_source:
        _export_collection(pairs, outcomes, output_path, outcomes_path, verify_source=verify_source)
    return pairs, outcomes


def _check_batched_results(counts, journal, *, judge, accepted):
    for stage in ("generation", "judgment"):
        requests = counts[f"{stage}_requests"]
        errors = counts[f"{stage}_errors"]
        if requests and errors == requests:
            raise RuntimeError(f"vLLM collection failed: {errors}/{requests} {stage} requests "
                               f"produced no usable results. Inspect {journal.path}.")
    if judge:
        if not counts["judgment_requests"]:
            raise RuntimeError(f"vLLM collection failed: no candidate had two usable answers "
                               f"({counts['generation_errors']}/{counts['generation_requests']} generation errors). "
                               f"Inspect {journal.path}.")
        if not counts["fully_judged_candidates"]:
            raise RuntimeError(f"vLLM collection failed: no candidate had two valid judgments "
                               f"({counts['judgment_errors']}/{counts['judgment_requests']} judgment errors). "
                               f"Inspect {journal.path}.")
    elif not accepted:
        raise RuntimeError(f"vLLM collection failed: no candidate produced two differing answers "
                           f"({counts['generation_errors']}/{counts['generation_requests']} generation errors). "
                           f"Inspect {journal.path}.")


@watch("pair collection")
def main(argv=None, *, worker_pool=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("candidates", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--outcomes", type=Path)
    parser.add_argument("--journal", type=Path, required=True)
    parser.add_argument("--max-candidates", type=_max_candidates, required=True,
                        help="Maximum candidate prefix, 'all' for the full input, or 'balanced' for the legacy budget cap "
                             f"(up to 4 base requests per candidate and {4 * (1 + MAX_OUTPUT_RETRIES)} vLLM samples "
                             "with output retries, excluding backend error recovery). 'balanced' schedules "
                             "twice the smaller class size, which may reduce usable pair yield")
    parser.add_argument("--model-id", required=True)
    parser.add_argument("--model-revision", required=True)
    parser.add_argument("--tokenizer-id", required=True)
    parser.add_argument("--tokenizer-revision", required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--prompt-version", choices=(*PROMPT_VARIANTS, *COLLECTION_VARIANTS, PROMPT_VERSION), default=PROMPT_VERSION)
    parser.add_argument("--no-judge", dest="judge", action="store_false",
                        help="Skip the preference judge: accept chosen=combined/rejected=ordinary "
                             "whenever the two answers differ (relies on combined being generally better)")
    parser.set_defaults(judge=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--max-new-tokens", type=int, default=1024)
    parser.add_argument("--judge-max-new-tokens", type=int, default=256)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--backend", choices=("hf", "vllm"), default="hf",
                        help="hf: sequential transformers generate (default). vllm: batched vLLM; "
                             "a separate experiment whose requests carry the engine identity")
    parser.add_argument("--vllm-max-model-len", type=int, default=8192)
    parser.add_argument("--vllm-gpu-memory-utilization", type=float, default=0.9)
    parser.add_argument("--vllm-timeout-seconds", type=float, default=DEFAULT_ENGINE_TIMEOUT,
                        help="Wall-clock limit for vLLM startup or one engine submission (default: %(default)s)")
    parser.add_argument("--batch-size", type=int, default=256,
                        help="vLLM requests per journaled engine batch")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--ordinary-only", action="store_true", help="Generate only shared ordinary answers into the journal")
    mode.add_argument("--shared-ordinary", type=Path, help="Read ordinary answers from a completed shared journal")
    parser.add_argument("--shared-teacher", type=Path, help="Cache combined answers by exact request")
    args = parser.parse_args(argv)
    report_progress(args.journal, "checking candidate split and collection journal")
    if args.shared_teacher is not None and args.shared_ordinary is None:
        parser.error("--shared-teacher requires --shared-ordinary")
    if args.ordinary_only:
        if args.output is not None or args.outcomes is not None:
            parser.error("--ordinary-only writes only --journal")
    elif args.output is None or args.outcomes is None:
        parser.error("--output and --outcomes are required for pair collection")
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    if not math.isfinite(args.vllm_timeout_seconds) or args.vllm_timeout_seconds <= 0:
        parser.error("--vllm-timeout-seconds must be positive and finite")
    if not 0 < args.vllm_gpu_memory_utilization <= 1:
        parser.error("--vllm-gpu-memory-utilization must be in (0, 1]")
    # Validate all inputs before importing an optional ML runtime or loading weights.
    validate_data_path(args.journal)
    export_paths, old_manifest, manifest_path = {}, None, None
    if not args.ordinary_only:
        export_paths = _export_paths(output=args.output, outcomes=args.outcomes)
        old_manifest = collection_manifest_path(args.output).absolute()
        args.output = export_paths["output"]
        args.outcomes = export_paths["outcomes"]
        manifest_path = export_paths["output_manifest"]
    if args.shared_ordinary is not None:
        args.shared_ordinary = args.shared_ordinary.resolve(strict=True)
        export_paths["shared_ordinary"] = args.shared_ordinary
    if args.shared_teacher is not None:
        args.shared_teacher = logical_artifact_path(args.shared_teacher)
        export_paths["shared_teacher"] = args.shared_teacher
    args.journal = logical_artifact_path(args.journal)
    if args.ordinary_only or args.shared_ordinary is not None:
        table = candidate_table_path(args.journal if args.ordinary_only else args.shared_ordinary)
        validate_data_path(table)
        export_paths["candidate_table"] = table
    lock_path = args.journal.with_name(args.journal.name + ".lock")
    _validate_distinct_paths(candidates=args.candidates, journal=args.journal,
                             journal_lock=lock_path, journal_path_lock=export_lock_path(args.journal),
                             journal_reservation=export_reservation_path(args.journal), **export_paths)
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with ExitStack() as locks:
        # The sidecar stays locked across journal creation and repair.
        _lock_journal(locks.enter_context(lock_path.open("a")), args.journal)
        locks.enter_context(lock_data_paths(args.journal))

        def lock_journal_file(path):
            _lock_journal(locks.enter_context(path.open("r+b")), args.journal)

        try:
            lock_journal_file(args.journal)
        except FileNotFoundError:
            journal_exists = False
        else:
            journal_exists = True
        _collect(args, manifest_path, old_manifest=old_manifest, lock_journal_file=lock_journal_file,
                 journal_exists=journal_exists, worker_pool=worker_pool)


def _lock_journal(handle, path):
    try:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError as error:
        raise ValueError(f"another collector is using journal {path}") from error


def _shared_candidates(table, needed):
    """Read exactly the table bytes bound into the manifest and the compact references."""
    def identity(info):
        return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns

    digest = hashlib.sha256()
    with table.open("rb") as handle:
        stamp = identity(os.fstat(handle.fileno()))
        def lines():
            for raw in handle:
                digest.update(raw)
                yield raw
        inputs = candidate_index(jsonl_objects(lines(), table), needed=needed)

    def verify():
        nonlocal stamp
        try:
            current = identity(table.stat())
            if stamp == current:
                return
            # An identical replacement may be used. Only cache the result
            # if the same file remained in place throughout its verification.
            if sha256(table) == digest.hexdigest() and identity(table.stat()) == current:
                stamp = current
                return
        except FileNotFoundError:
            pass
        raise JournalStateError(f"shared candidate table changed during collection: {table}")

    verify()
    return inputs, digest.hexdigest(), verify


def _collect(args, manifest_path, *, old_manifest, lock_journal_file, journal_exists, worker_pool=None):
    generation_config = GenerationConfig(args.max_new_tokens, args.temperature, args.top_p)
    judge_config = GenerationConfig(args.judge_max_new_tokens, args.temperature, args.top_p)
    cap_rule = args.max_candidates if args.max_candidates in ("all", "balanced") else None
    rows_for_run, deferred, args.max_candidates, input_hash = _candidate_schedule(
        args.candidates, args.seed, args.max_candidates)
    report_progress(args.journal, f"{len(rows_for_run)} candidates scheduled on {args.backend}, {len(deferred)} deferred")
    spec = ModelSpec(args.model_id, args.model_revision, args.tokenizer_id, args.tokenizer_revision)
    backend_identity = None
    load_tokenizer = getattr(worker_pool, "load_tokenizer", VLLMBackend.load_tokenizer)
    if args.backend == "vllm":
        # Computed from local files and the installed engine version, before loading weights.
        backend_identity = VLLMBackend.identity_for(spec, max_model_len=args.vllm_max_model_len)
    options = dict(model_spec=spec, seed=args.seed, generation_config=generation_config,
                   backend_identity=backend_identity, prompt_version=args.prompt_version, deployment_system="")

    def open_vllm(engine):
        report_progress(args.journal, "opening the vLLM generation worker")
        opts = {"timeout_seconds": args.vllm_timeout_seconds, "max_model_len": args.vllm_max_model_len,
                "gpu_memory_utilization": args.vllm_gpu_memory_utilization, "identity": backend_identity}
        if worker_pool is None:
            backend = engine.enter_context(VLLMWorker(spec, **opts))
        else:
            backend = worker_pool.get(spec, opts)
        if backend.model_type != "llama":
            raise ValueError("CR-SecPO pair collection requires the pinned frozen Llama checkpoint")
        return backend

    @lru_cache(maxsize=1)
    def open_hf():
        report_progress(args.journal, "opening the Hugging Face generation backend")
        backend = (HFBackend(spec, device=args.device) if worker_pool is None
                   else worker_pool.get_hf(spec, args.device))
        if getattr(backend.model.config, "model_type", None) != "llama":
            raise ValueError("CR-SecPO pair collection requires the pinned frozen Llama checkpoint")
        return backend

    def hf_tokenizer(*, prepared_answers):
        if (prepared_answers and worker_pool is not None and journal_exists
                and worker_pool.hf_key != (spec, args.device)):
            # Finished journals still need the native template to rebuild their request IDs.
            # Use the ordinary loader for nonstandard snapshots and model-family checks.
            validate_local_model_spec(spec)
            snapshot = Path(VLLMBackend._local_snapshot(spec.model_id, spec.model_revision))
            config = snapshot / "config.json"
            if (config.is_file() and not (snapshot / "adapter_config.json").exists()
                    and json.loads(config.read_bytes()).get("model_type") == "llama"):
                tokenizer = load_tokenizer(spec)
                render_messages(tokenizer, [{"role": "user", "content": "Ready?"}])
                return tokenizer
        return open_hf().tokenizer

    if args.ordinary_only:
        journal = JournalBackend(None, args.journal, lock_replacement=lock_journal_file, index_offsets=True)
        _claim_collection_journal(args.journal, journal_exists, lock_journal_file)
        with ExitStack() as engine:
            if args.backend == "vllm":
                tokenizer = load_tokenizer(spec)
                start = lambda: open_vllm(engine)
            else:
                tokenizer, start = hf_tokenizer(prepared_answers=True), open_hf
            table = candidate_table_path(journal.path)
            records = ({"candidate": candidate_record(row),
                        "policy_prompt": render_messages(tokenizer, answer_messages(row, "policy")),
                        "rubric_prompt": render_messages(tokenizer, answer_messages(
                            row, "empty_source", prompt_version=args.prompt_version))}
                       for row in rows_for_run)
            if table.is_file():
                if any(saved != expected for saved, expected in zip_longest(iter_jsonl(table), records)):
                    raise ValueError(f"shared candidate table differs from the scheduled candidates: {table}")
            else:
                atomic_write_jsonl(records, table)
            _fill_pair_answers(rows_for_run, journal, start, args.batch_size,
                               tokenizer=tokenizer, conditions=("ordinary",), **options)
        return

    shared = None
    if args.shared_ordinary is not None:
        shared = JournalBackend(None, args.shared_ordinary, index_offsets=True)
    ordinary_backend = None if shared is None else lambda request: replay_answer(shared.entries, request)
    teacher = None if args.shared_teacher is None else JournalBackend(None, args.shared_teacher, index_offsets=True)
    table = None if shared is None else candidate_table_path(shared.path)
    inputs = table_hash = check_table = None
    if table is not None and table.is_file():
        inputs, table_hash, check_table = _shared_candidates(table, {row["id"] for row in rows_for_run})

    def check_shared(tokenizer):
        if shared is None:
            return
        requests = _pair_requests(rows_for_run, ("ordinary",), tokenizer=tokenizer, **options)
        missing = sum(digest(request) not in shared.entries for request in requests)
        if missing:
            raise JournalStateError(f"{missing} ordinary requests missing from {shared.path}; check seed and generation settings")
        if inputs is not None and any(
            not (entry := inputs.get(row["id"])) or entry["candidate"] != candidate_record(row)
            for row in rows_for_run
        ):
            raise JournalStateError(f"shared candidate table does not match scheduled candidates: {table}")

    def publish_exports(pairs=(), outcomes=(), *, replay=None):
        with ExitStack() as locks:
            checks = [locks.enter_context(cache.publication_snapshot())
                      for cache in (journal, shared, teacher) if cache is not None]
            common = dict(candidates=inputs, table_path=table, manifest_path=manifest_path,
                          journals=[(kind, cache.path) for kind, cache in (("ordinary", shared), ("combined", teacher))
                                    if cache is not None])
            def compact(pairs, outcomes):
                if inputs is None and not common["journals"]:
                    return pairs, outcomes
                return (compact_export_rows(pairs, args.output, defaults=recorded.get("pair_metadata_defaults"), **common),
                        compact_export_rows(outcomes, args.outcomes, defaults=None, **common))

            report = None
            if replay is None:
                pairs, outcomes = compact(pairs, outcomes)
            else:
                pairs, outcomes, counts = _compact_completed_replay(rows_for_run, replay, compact)
                report = {"candidates": len(outcomes), "accepted_pairs": len(pairs)}
                if args.backend == "vllm":
                    _check_batched_results(counts, journal, judge=False, accepted=bool(pairs))
                    report.update(counts)

            def verify():
                for check in checks:
                    check()
                if check_table is not None:
                    check_table()

            report_progress(args.output, "verifying journals and publishing pair and outcome exports")
            write_collection_exports(pairs, outcomes, args.output, args.outcomes, manifest=recorded,
                                     verify_source=verify)
            report_progress(args.output, "pair and outcome exports saved")
            return report

    manifest = {"schema_version": "crsecpo-collection-v1", "input_sha256": input_hash,
        "destinations": {name: os.path.relpath(logical_artifact_path(path), manifest_path.parent.resolve())
                         for name, path in (("outcomes", args.outcomes), ("journal", args.journal))},
        "seed": args.seed, "max_candidates": args.max_candidates, "model": spec.to_dict(),
        "generation_config": generation_config.to_dict(), "judge_config": judge_config.to_dict(),
        "prompt_version": args.prompt_version, "rejected_prompt_version": rejected_version_for(args.prompt_version),
        "scheduled_ids": [row["id"] for row in rows_for_run], "deferred_ids": deferred,
        "maximum_distinct_requests": ((2 if not args.judge else 4) - int(shared is not None) - int(teacher is not None)) * len(rows_for_run)}
    if shared is not None:
        manifest["shared_ordinary"] = os.path.relpath(shared.path, manifest_path.parent)
    if teacher is not None:
        manifest["shared_teacher"] = os.path.relpath(teacher.path, manifest_path.parent)
    if cap_rule is not None:
        manifest["max_candidates_rule"] = cap_rule
    if not args.judge:
        # Absent on judged runs, so existing manifests compare unchanged; a judge-free
        # resume cannot silently reuse a judged journal and vice versa.
        manifest["judge"] = False
    if backend_identity is not None:
        manifest["backend_identity"] = backend_identity
    manifest["max_output_retries"] = MAX_OUTPUT_RETRIES
    manifest["retry_generation_errors"] = True
    manifest["same_answer_seed"] = True
    manifest["compact_answers"] = True
    if inputs is not None:
        manifest["shared_candidates"] = os.path.relpath(table, manifest_path.parent)
        manifest["pair_metadata_defaults"] = {
            field: manifest[field] for field in ("model", "prompt_version", "rejected_prompt_version", "seed",
                                                "generation_config", "judge_config", "backend_identity")
            if field in manifest
        } | {"schema_version": "crsecpo-pair-v1", "rubric": rubric_for(args.prompt_version), "deployment_system": ""}

    def prepare_manifest():
        if manifest_path.exists():
            recorded = json.loads(manifest_path.read_text(encoding="utf-8"))
            _collection_retry_limit(recorded, manifest)
            return recorded, None
        initial = manifest
        if old_manifest != manifest_path and old_manifest.exists():
            initial = json.loads(old_manifest.read_text(encoding="utf-8"))
            initial["destinations"] = {
                name: os.path.relpath(logical_artifact_path(old_manifest.parent / path), manifest_path.parent)
                for name, path in initial["destinations"].items()
            }
            _collection_retry_limit(initial, manifest)
        elif args.output.exists() or args.outcomes.exists():
            raise ValueError("existing exports have no collection manifest; choose new export paths")

        def publish():
            with tempfile.TemporaryDirectory(dir=manifest_path.parent) as temporary:
                staged = Path(temporary) / manifest_path.name
                atomic_write_json(staged, initial)
                os.link(staged, manifest_path)

        return initial, publish

    if manifest_path.exists():
        # Report changed settings before inspecting a newly specified journal.
        prepare_manifest()
    journal = JournalBackend(None, args.journal, lock_replacement=lock_journal_file)
    recorded = reserve_collection_exports(args.output, args.outcomes, prepare_manifest=prepare_manifest)
    output_retries = _collection_retry_limit(recorded, manifest)
    _claim_collection_journal(args.journal, journal_exists, lock_journal_file)
    rows = rows_for_run
    shared_replay = teacher is not None and inputs is not None and not args.judge and recorded.get("compact_answers")
    if args.backend == "vllm":
        tokenizer = load_tokenizer(spec)
        check_shared(tokenizer)
        replay_options = dict(**options, tokenizer=tokenizer, judge_config=judge_config, judge=args.judge,
                              output_retries=output_retries,
                              retry_generation_errors=recorded.get("retry_generation_errors", False),
                              same_answer_seed=recorded.get("same_answer_seed", False))
        if shared_replay:
            # Both answer sources are now durable. Keep the original engine
            # batches, then replay the finished records in bounded CPU batches.
            with ExitStack() as engine:
                _fill_pair_answers(rows, teacher, lambda: open_vllm(engine), args.batch_size,
                                   conditions=("combined",), new_only=True, **replay_options)

            def from_shared(request):
                entries = shared.entries if request["kind"] == "ordinary" else teacher.entries
                return replay_answer(entries, request)

            replay = partial(generate_pairs, backend=from_shared, answers_prepared=True, **replay_options)
            print(json.dumps(publish_exports(replay=replay)))
            return
        with ExitStack() as engine:
            pairs, outcomes = generate_pairs_batched(rows, start_backend=lambda: open_vllm(engine),
                journal=journal, chunk_size=args.batch_size, **replay_options,
                compact_answers=recorded.get("compact_answers", False),
                ordinary_backend=ordinary_backend, teacher_journal=teacher)
        publish_exports(pairs, outcomes)
        print(json.dumps({"candidates": len(outcomes), "accepted_pairs": len(pairs),
                          **_collection_errors(outcomes)}))
        return
    compact_answers = recorded.get("compact_answers", False)
    tokenizer = hf_tokenizer(prepared_answers=compact_answers and not args.judge)
    check_shared(tokenizer)
    journal.backend = lambda request: open_hf()(request)
    if compact_answers:
        conditions = ("combined",) if shared is not None else ("ordinary", "combined")
        if teacher is not None:
            _fill_pair_answers(rows, teacher, open_hf, args.batch_size, tokenizer=tokenizer,
                               conditions=("combined",), new_only=True, **options)
            conditions = ()
        _fill_pair_answers(rows, journal, open_hf, args.batch_size, tokenizer=tokenizer,
                           conditions=conditions, **options)

    def replay_or_generate(request):
        if ordinary_backend is not None and request["kind"] == "ordinary":
            return ordinary_backend(request)
        if teacher is not None and request["kind"] == "combined":
            return replay_answer(teacher.entries, request)
        if (compact_answers or recorded.get("retry_generation_errors")) and request["kind"] != "preference_judgment":
            error = journal.failure(request)
            if error is not None:
                raise RecordedGenerationError(error)
        return journal(request)

    replay = partial(generate_pairs, backend=replay_or_generate,
        tokenizer=tokenizer, model_spec=spec, seed=args.seed,
        generation_config=generation_config,
        judge_config=judge_config, judge=args.judge, output_retries=output_retries,
        retry_generation_errors=recorded.get("retry_generation_errors", False),
        same_answer_seed=recorded.get("same_answer_seed", False), answers_prepared=compact_answers,
        prompt_version=args.prompt_version)
    if shared_replay:
        print(json.dumps(publish_exports(replay=replay)))
        return
    pairs, outcomes = replay(rows)
    publish_exports(pairs, outcomes)
    print(json.dumps({"candidates": len(outcomes), "accepted_pairs": len(pairs)}))


def _claim_collection_journal(path, exists, lock_journal_file):
    claim_journal_destination(path)
    if not exists:
        with tempfile.TemporaryDirectory(dir=path.parent) as temporary:
            staged = Path(temporary) / path.name
            staged.touch()
            lock_journal_file(staged)
            os.link(staged, path)


def _collection_retry_limit(recorded, manifest):
    recorded, manifest = dict(recorded), dict(manifest)
    if "maximum_model_calls" in recorded and "maximum_distinct_requests" not in recorded:
        recorded["maximum_distinct_requests"] = recorded.pop("maximum_model_calls")
    output_retries = MAX_OUTPUT_RETRIES
    if "compact_answers" not in recorded:
        manifest.pop("compact_answers", None)
    if "same_answer_seed" not in recorded:
        manifest.pop("same_answer_seed", None)
    if "retry_generation_errors" not in recorded:
        manifest.pop("retry_generation_errors", None)
    if "max_output_retries" not in recorded:
        # Legacy collections without this field made no additional output samples.
        manifest.pop("max_output_retries", None)
        output_retries = 0
    if recorded != manifest:
        raise ValueError("collection settings changed; choose new export paths and retain the journal")
    return output_retries


class _PairWorkerPool:
    def __init__(self, stack):
        self.stack = stack
        self.load_tokenizer = lru_cache(maxsize=1)(VLLMBackend.load_tokenizer)
        self.signature = None
        self.worker = None
        self.hf_key = None
        self.hf = None

    def get_hf(self, spec, device):
        if self.hf_key != (spec, device):
            self.hf = None  # Release the preceding weights before allocating the next model.
            self.hf_key = None
            if self.worker is not None:
                self.stack.close()
                self.worker = None
            self.hf = HFBackend(spec, device=device)
            self.hf_key = (spec, device)
        return self.hf

    def get(self, spec, options):
        signature = (spec, options)
        if self.signature is not None and self.signature != signature:
            raise ValueError("train and validation request different vLLM worker settings")
        self.hf = self.hf_key = None
        if self.worker is None:
            self.worker = self.stack.enter_context(VLLMWorker(spec, **options))
            self.signature = signature
        return self.worker


def run_splits(argv):
    commands = [[]]
    for arg in argv:
        if arg == "--next-split":
            commands.append([])
        else:
            commands[-1].append(arg)
    if any(not command for command in commands):
        raise ValueError("each --next-split group requires collection arguments")
    if len(commands) == 1:
        return main(commands[0])
    with ExitStack() as stack:
        pool = _PairWorkerPool(stack)
        for command in commands:
            main(command, worker_pool=pool)


if __name__ == "__main__":
    run_splits(sys.argv[1:])
