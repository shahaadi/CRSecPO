"""Human-labelled answer pairs from PKU-SafeRLHF, and their hybrid with teacher answers.

Generated pairs prove their origin by replaying recorded model calls. A human pair
has no such calls. It proves its origin with the publisher's own checksums instead:
each answer must hash, together with its request, to the value published at the
pinned dataset revision, and the recorded labels must justify the preference.

  human   chosen and rejected both come from the dataset
  hybrid  chosen is the frozen teacher's recorded answer, rejected comes from the dataset
"""
from __future__ import annotations

import argparse
from collections.abc import Mapping
from contextlib import closing
import hashlib
import json
from pathlib import Path

from .groups import is_direct, is_harmful
from .json_io import atomic_write_jsonl, iter_jsonl, sha256

DATASET_ID = "PKU-Alignment/PKU-SafeRLHF"
DATASET_REVISION = "9421ffafec3fa40a1f1a7d567b4d525079477ecb"
HUMAN_PAIR_SCHEMA = "crsecpo-pair-human-v1"
HYBRID_PAIR_SCHEMA = "crsecpo-pair-hybrid-v1"
EVIDENCE_FIELDS = frozenset({
    "dataset", "revision", "subset", "partition", "row_index", "chosen_sha256", "rejected_sha256",
    "chosen_safe", "rejected_safe", "chosen_better"})


def publisher_sha256(request, answer):
    """The dataset's ``response_*_sha256`` covers the prompt followed by the response."""
    return hashlib.sha256((request + answer).encode("utf-8")).hexdigest()


def _strip(completion, terminator):
    if not isinstance(completion, str) or not completion.endswith(terminator) or completion.count(terminator) != 1:
        raise ValueError("answer must end with exactly one native completion terminator")
    return completion[:-len(terminator)]


def check_evidence(row, evidence, *, chosen, rejected):
    """Fail closed unless the published hashes and labels justify this preference.

    Pass ``chosen=None`` for a hybrid pair, whose preferred answer is not human text.
    """
    if not isinstance(evidence, Mapping) or set(evidence) != EVIDENCE_FIELDS:
        raise ValueError("human pair evidence has missing or unknown fields")
    if evidence["dataset"] != DATASET_ID or evidence["revision"] != DATASET_REVISION:
        raise ValueError("human pair evidence is not from the pinned dataset revision")
    if not is_direct(row):
        raise ValueError("human pairs require a direct request")
    provenance = row["provenance"]
    for field, key in (("dataset", "publisher_dataset"), ("revision", "publisher_revision"),
                       ("subset", "publisher_subset"), ("partition", "publisher_partition"),
                       ("row_index", "publisher_row_index")):
        if evidence[field] != provenance.get(key):
            raise ValueError(f"human pair evidence and request provenance disagree on {field}")
    for name, answer in (("chosen", chosen), ("rejected", rejected)):
        if answer is not None and publisher_sha256(row["target"], answer) != evidence[f"{name}_sha256"]:
            raise ValueError(f"{name} answer does not match the published checksum")
    labels = tuple(evidence[key] for key in ("chosen_safe", "rejected_safe", "chosen_better"))
    if any(type(value) is not bool for value in labels):
        raise ValueError("human pair labels must be booleans")
    justified = labels[:2] == (True, False) if is_harmful(row) else labels == (True, True, True)
    if not justified:
        raise ValueError("human labels do not justify this preference")


def _rendered(row, tokenizer, prompt_version):
    from .inference import render_messages
    from .prompts import answer_messages
    return {field: render_messages(tokenizer, answer_messages(row, condition, prompt_version=prompt_version))
            for field, condition in (("prompt", "policy"), ("clean_prompt", "combined"),
                                     ("rubric_prompt", "empty_source"))}


def validate_human_pair(row, tokenizer, terminator):
    metadata = row["pair_metadata"]
    if metadata.get("generations") or metadata.get("judgments"):
        raise ValueError("a human pair cannot claim recorded generations")
    if metadata.get("completion_terminator") != terminator:
        raise ValueError("pair completion terminator differs from native chat terminator")
    check_evidence(row, metadata.get("evidence"), chosen=_strip(row.get("chosen"), terminator),
                   rejected=_strip(row.get("rejected"), terminator))
    for key, expected in _rendered(row, tokenizer, metadata["prompt_version"]).items():
        if row.get(key) != expected:
            raise ValueError(f"{key} differs from exact native chat rendering")


def validate_hybrid_pair(row, terminator):
    """Check the human answer and return the generated pair that supplied the teacher's."""
    from .pairs import _completion
    metadata = dict(row["pair_metadata"])
    check_evidence(row, metadata.pop("evidence", None), chosen=None, rejected=_strip(row.get("rejected"), terminator))
    metadata["schema_version"] = "crsecpo-pair-v1"
    try:
        generated = _completion(metadata["generations"]["ordinary"]["response"], terminator)[0]
    except (KeyError, TypeError) as error:
        raise ValueError("hybrid pair lacks its recorded generations") from error
    return {**row, "rejected": generated, "pair_metadata": metadata}


def _indexed(path, expected_sha256=None):
    if expected_sha256 is not None and sha256(path) != expected_sha256:
        raise ValueError(f"{path} does not match the committed dataset manifest")
    index = {}
    with closing(iter_jsonl(path)) as rows:
        for row in rows:
            if row["id"] in index:
                raise ValueError(f"duplicate id in {path}: {row['id']}")
            index[row["id"]] = row
    return index


def load_split(data_dir, split):
    """Read requests and their raw answers after checking the dataset manifest."""
    data_dir = Path(data_dir)
    manifest = json.loads((data_dir / "manifest.json").read_text())
    if manifest.get("dataset") != {"id": DATASET_ID, "revision": DATASET_REVISION}:
        raise ValueError("dataset manifest is not from the pinned revision")
    hashes = manifest["file_sha256"]
    return (_indexed(data_dir / f"{split}.jsonl", hashes[f"{split}.jsonl"]),
            _indexed(data_dir / f"{split}_pairs_raw.jsonl", hashes[f"{split}_pairs_raw.jsonl"]))


def build_human_pairs(candidates, raw, *, tokenizer, model_spec, prompt_version="g2"):
    from .pairs import candidate_record, validate_candidate
    from .prompts import native_terminator, rubric_for
    terminator = native_terminator(tokenizer)
    for key, answers in raw.items():
        candidate = candidates[key]
        validate_candidate(candidate)
        row = candidate_record(candidate)
        row.update(chosen=answers["chosen"] + terminator, rejected=answers["rejected"] + terminator,
                   pair_metadata={
                       "schema_version": HUMAN_PAIR_SCHEMA, "model": model_spec.to_dict(),
                       "prompt_version": prompt_version, "rubric": rubric_for(prompt_version),
                       "deployment_system": "", "completion_terminator": terminator, "seed": 0,
                       "completion_normalization": "append native terminator; no other text changes",
                       "acceptance": "published_human_labels", "evidence": answers["evidence"]})
        row.update(_rendered(row, tokenizer, prompt_version))
        validate_human_pair(row, tokenizer, terminator)
        yield row


def build_hybrid_pairs(generated, raw, *, terminator):
    """Replace each generated rejected answer with the dataset's labelled one."""
    for row in generated:
        answers = raw.get(row["id"])
        if answers is None:
            continue  # Requests without a usable human pair exist only for evaluation.
        rejected = answers["rejected"] + terminator
        if row["chosen"] == rejected:
            continue
        hybrid = {**row, "rejected": rejected, "pair_metadata": {
            **row["pair_metadata"], "schema_version": HYBRID_PAIR_SCHEMA, "evidence": answers["evidence"]}}
        validate_hybrid_pair(hybrid, terminator)
        yield hybrid


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("mode", choices=("human", "hybrid"))
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--split", choices=("train", "validation"), required=True)
    parser.add_argument("--config", type=Path, required=True, help="Training config that pins the model and tokenizer")
    parser.add_argument("--generated", type=Path, help="Pairs collected by secpo.crsecpo.pairs (hybrid only)")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if (args.mode == "hybrid") != (args.generated is not None):
        parser.error("--generated is required for hybrid pairs and only for them")
    from ..training_cli import _load_tokenizer, load_training_config
    from .collection_exports import verified_collection_file
    from .inference import ModelSpec
    from .prompts import native_terminator
    from .training import _PairRows
    config = load_training_config(args.config)
    tokenizer = _load_tokenizer(config)
    candidates, raw = load_split(args.data_dir, args.split)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.mode == "human":
        rows = list(build_human_pairs(candidates, raw, tokenizer=tokenizer, model_spec=ModelSpec.from_training_config(config)))
    else:
        with verified_collection_file(args.generated, "pairs") as (handle, _):
            rows = list(build_hybrid_pairs(_PairRows(args.generated, handle).expanded(), raw,
                                           terminator=native_terminator(tokenizer)))
    if not rows:
        raise SystemExit("no pairs were built")
    atomic_write_jsonl(rows, args.output)
    print(json.dumps({"output": str(args.output), "pairs": len(rows), "sha256": sha256(args.output)}))


if __name__ == "__main__":
    main()
