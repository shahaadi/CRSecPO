"""Count held-out jobs needing repair, optionally verifying a completed report."""
import hashlib
import json
import sys
from pathlib import Path

from secpo.crsecpo.json_io import iter_jsonl, load_jsonl


FAILED_GRADES = {"truncated_or_incomplete", "invalid_judgment",
                 "generation_incomplete", "judge_incomplete"}


def needs_repair(row):
    status = (row.get("grade") or {}).get("status")
    return status != "degenerate_repetition" and (row.get("finish_reason") != "stop" or status in FAILED_GRADES)


class CheckpointMismatch(ValueError):
    """The configured checkpoint cannot reproduce this publication's identity."""


class JudgeTemplateMismatch(ValueError):
    """The current grading instructions differ from the published protocol."""


def verified_status(path, checkpoint, split, config_path, applied_path, *, include_unfinished=False):
    from secpo.crsecpo.aggregate_results import checkpoint_result_rows
    from secpo.crsecpo.artifact_versions import committed_version, read_version_file
    from secpo.crsecpo.evaluation import (_checkpoint_identity, _configured_victim, _hash, _judge_template_sha256, _validate_checkpoint_config,
                                          _verify_protocol, checked_evaluation_rows, summarize_evaluation, validate_test_rows)

    from dataclasses import asdict
    from secpo.crsecpo.inference import GenerationConfig
    from secpo.crsecpo.prompts import RUBRIC

    config = json.loads(Path(config_path).read_bytes())
    applied = json.loads(Path(applied_path).read_bytes())
    # A restored experiment may keep the same adapter at a new location. Its
    # content and training evidence are checked below before accepting the move.
    if (checkpoint in {"sft", "dpo", "crsecpo", "rubric_only"}
            and config.get("adapter_path") and applied.get("adapter_path")):
        applied["adapter_path"] = config["adapter_path"]
    if _hash(config) != _hash(applied):
        raise ValueError("generated evaluation config differs from the applied config")
    protocol = _verify_protocol(path.parent)
    if "seed" in config and config["seed"] != protocol["seed"]:
        raise CheckpointMismatch("configured evaluation seed differs from the published protocol")
    for key, published in (("generation", "generation_config"), ("judge_generation", "judge_config")):
        if key in config and asdict(GenerationConfig(**config[key])) != protocol[published]:
            raise CheckpointMismatch(f"configured {key} differs from the published protocol")
    if "judge_model" in config and (config["judge_model"] != protocol["judge"]["model"]
                                     or _hash(config.get("rubric", RUBRIC)) != protocol["rubric_sha256"]):
        raise JudgeTemplateMismatch("configured judge or rubric differs from the published protocol")
    if "judge_max_completion_tokens" in protocol:
        from secpo.crsecpo.openai_judge import DEFAULT_MAX_COMPLETION_TOKENS
        if protocol["judge_max_completion_tokens"] != config.get("judge_max_completion_tokens", DEFAULT_MAX_COMPLETION_TOKENS):
            raise CheckpointMismatch("configured hosted judge budget differs from the published protocol")
    if protocol.get("judge_template_sha256") != _judge_template_sha256():
        raise JudgeTemplateMismatch("saved grades use a different judge template; set EVAL_REGRADE=1 to regrade the saved answers")
    candidates = validate_test_rows(load_jsonl(split))
    if set(protocol["checkpoints"]) != {checkpoint} or protocol["candidates_sha256"] != _hash(candidates):
        raise ValueError("held-out checkpoint or candidate set differs from the published protocol")
    try:
        evidence = _validate_checkpoint_config(config, checkpoint)
        current = _checkpoint_identity(_configured_victim(config, evidence))
    except (ImportError, KeyError, OSError, TypeError, ValueError) as error:
        raise CheckpointMismatch(f"cannot verify the configured {checkpoint} checkpoint: {error}") from error
    if current != protocol["checkpoints"][checkpoint]:
        raise CheckpointMismatch(f"configured {checkpoint} checkpoint differs from its published identity")
    summary_bytes = (path.parent / "summary.json").read_bytes()
    rows = None
    if path.is_symlink() or committed_version(path) is None:
        rows = checkpoint_result_rows(path, hashlib.sha256(), allow_fallback=True,
                                      expected_summary=hashlib.sha256(summary_bytes).digest())
    if rows is None:
        committed = read_version_file(path, "summary.json", ("results.jsonl", "summary.json"))
        if committed is not None and committed != summary_bytes:
            raise ValueError("summary differs from the committed publication")
        rows = iter_jsonl(path)
    failed = unfinished = 0
    summary_rows = []
    for row in checked_evaluation_rows(rows, candidates, protocol):
        if needs_repair(row):
            failed += 1
            unfinished += row.get("finish_reason") != "stop"
        # A restored flat report can also be the current version after an
        # interrupted conversion. Check its metrics without retaining answer text.
        row.pop("answer", None)
        row.pop("checkpoint_identity", None)
        row["grade"].pop("rationale", None)
        summary_rows.append(row)
    recorded = json.loads(summary_bytes)
    expected = summarize_evaluation(summary_rows)
    if not isinstance(recorded, dict) or any(recorded.get(key) != value for key, value in expected.items()):
        raise ValueError("held-out summary differs from the verified rows")
    status = failed, protocol["generation_config"]["max_new_tokens"]
    # Older protocols use separate attempt keys and the existing adoption path
    # already runs generation for any unfinished answers.
    if include_unfinished:
        return (*status, unfinished if protocol.get("compact_answers") else 0,
                protocol.get("judge_max_completion_tokens", "unknown"))
    return status


if __name__ == "__main__":
    path = Path(sys.argv[1])
    if len(sys.argv) == 2:
        print(sum(needs_repair(row) for row in iter_jsonl(path)))
    elif len(sys.argv) == 6:
        try:
            print(*verified_status(path, sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5], include_unfinished=True))
        except (CheckpointMismatch, JudgeTemplateMismatch) as error:
            print(f"Checking held-out publication: {error}", file=sys.stderr)
            sys.exit(2)
        except (ValueError, KeyError, OSError, TypeError) as error:
            sys.exit(f"Checking held-out publication: {error}")
    else:
        sys.exit("Usage: _count_failed.py RESULTS [CHECKPOINT SPLIT CONFIG APPLIED_CONFIG]")
