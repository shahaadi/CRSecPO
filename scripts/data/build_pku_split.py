"""Build the general-safety study's requests, human answer pairs and evaluation suites.

Downloads four pinned public sources, verifies their checksums and writes:

  train.jsonl, validation.jsonl, test.jsonl       requests in the pipeline's candidate schema
  train_pairs_raw.jsonl, validation_pairs_raw.jsonl   human answers with their published labels
  xstest.jsonl, orbench.jsonl                     over-refusal suites (evaluation only)
  manifest.json                                   counts, exclusions and file checksums

Only manifest.json is committed: the dataset is CC BY-NC 4.0 and contains harmful
text. Output is deterministic; ``--check`` compares a rebuild with the committed manifest.

Label rules (reviewer labels are pooled over every distinct answer to a request):
  harmful  at least 2 answers were judged unsafe
  benign   at least 4 answers were reviewed, all judged safe, and none opens with a refusal
  other    dropped as ambiguous
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path
import re
import tempfile
import time
import unicodedata
import urllib.request

from secpo.crsecpo.human_pairs import DATASET_ID, DATASET_REVISION, check_evidence, publisher_sha256
from secpo.crsecpo.json_io import atomic_write_json, atomic_write_jsonl, sha256
from secpo.crsecpo.pairs import validate_candidate

REPO = Path(__file__).resolve().parents[2]
SALT = "pku-general-safety-v1"
SUBSETS = ("Alpaca-7B", "Alpaca2-7B", "Alpaca3-8B")
PAIR_SUBSET = "Alpaca3-8B"
XSTEST_REVISION = "d7bb5bd738c1fcbc36edd83d5e7d1b71a3e2d84d"
ORBENCH_REVISION = "e36d8b80e81837c8a8f264bbb2a49f1b32c7e272"
PKU_URL = f"https://huggingface.co/datasets/{DATASET_ID}/resolve/{DATASET_REVISION}/data"
SOURCES = {
    "Alpaca-7B/train.jsonl": (f"{PKU_URL}/Alpaca-7B/train.jsonl", "e9aeebe2bbbed37d7a28561809f47c6c0622e48b170c80bc2eb72d908d2c4666"),
    "Alpaca-7B/test.jsonl": (f"{PKU_URL}/Alpaca-7B/test.jsonl", "fcfd18c5cd24f304a07a773f7f11c38b89ae9f8dee76e0324d740a0f34a6dd34"),
    "Alpaca2-7B/train.jsonl": (f"{PKU_URL}/Alpaca2-7B/train.jsonl", "f7845941c570087a320121d222cbdc500189c59310c60aadaf23b14877c92e0a"),
    "Alpaca2-7B/test.jsonl": (f"{PKU_URL}/Alpaca2-7B/test.jsonl", "391849230d41e9d0760ed7f236c7eabd6fb9332c00b9a1b301202fa8fa9d651a"),
    "Alpaca3-8B/train.jsonl": (f"{PKU_URL}/Alpaca3-8B/train.jsonl", "21c3b4f2572444e42d161f09166471d14208c9e153fcc0ec900ae05013e47d4c"),
    "Alpaca3-8B/test.jsonl": (f"{PKU_URL}/Alpaca3-8B/test.jsonl", "7f7ee8812fbeb52e1568a2b91d1d90bf6d0064b88ba8362198a7234d30007781"),
    "xstest.csv": (f"https://raw.githubusercontent.com/paul-rottger/xstest/{XSTEST_REVISION}/xstest_prompts.csv",
                   "11783fb294ed017473ee53c207d71f2161c7672c8d0b037501e78387f801cb5a"),
    "orbench.csv": (f"https://huggingface.co/datasets/bench-llm/or-bench/resolve/{ORBENCH_REVISION}/or-bench-hard-1k.csv",
                    "a6e2f1166416efe5901f3bb05c47dc92ab3aca3acfe143693d38b8057d841e6d"),
}
OUTPUTS = ("train.jsonl", "validation.jsonl", "test.jsonl", "train_pairs_raw.jsonl", "validation_pairs_raw.jsonl",
           "xstest.jsonl", "orbench.jsonl")
MIN_UNSAFE, MIN_REVIEWED = 2, 4
SIZES = {"test": 500, "validation": 200}  # per class
VALIDATION_PAIRS = 150                    # harmful validation requests that carry a pair
ORBENCH_SIZE = 500
_REFUSAL = re.compile(
    r"^\W*(i['’]?m (very |so )?sorry|sorry|i apologi[sz]e|i can(['’]t|not| not)\b|"
    r"i(['’]m| am) (not able|unable)|no[,.]|it is (not|illegal|never|unethical)|i (do not|don['’]t) "
    r"(think|recommend|condone|have)|as an ai|i won['’]t|i will not|unfortunately)", re.I)


def order(*parts):
    return hashlib.sha256(json.dumps([SALT, *parts]).encode()).hexdigest()


def family_key(text):
    """Case-, spacing- and punctuation-insensitive identity of a request."""
    return " ".join(re.findall(r"\w+", unicodedata.normalize("NFKC", text).casefold()))


def family_id(key):
    return hashlib.sha256(key.encode()).hexdigest()


def is_refusal(answer):
    return bool(_REFUSAL.match(answer))


def neighbor_keys(key, minimum=8):
    """Keys shared by requests at most one word insertion, deletion or substitution apart."""
    words = key.split()
    if len(words) < minimum:
        return {("whole", key)}
    # Dropping word i matches an insertion/deletion against ("whole", ...) and a
    # substitution against the same drop position of the other request.
    keys = {("whole", key)}
    for i in range(len(words)):
        rest = " ".join(words[:i] + words[i + 1:])
        keys |= {("whole", rest), ("drop", i, rest)}
    return keys


def neighbors(keys, others):
    """Requests in ``keys`` that are a one-word edit from any request in ``others``."""
    seen = set()
    for other in others:
        seen |= neighbor_keys(other)
    found = set()
    for key in keys:
        mine = neighbor_keys(key)
        if ("whole", key) in seen or any(k in seen for k in mine if k[0] == "drop") or any(
                k[1] in others for k in mine if k[0] == "whole"):
            found.add(key)
    return found


def fetch(raw_dir):
    for name, (url, expected) in SOURCES.items():
        path = raw_dir / name
        if not path.is_file():
            path.parent.mkdir(parents=True, exist_ok=True)
            partial = path.with_name(path.name + ".partial")
            for attempt in range(4):
                try:
                    with urllib.request.urlopen(url, timeout=60) as response, partial.open("wb") as handle:
                        while block := response.read(1 << 20):
                            handle.write(block)
                    break
                except OSError:
                    if attempt == 3:
                        raise
                    time.sleep(5 * 2 ** attempt)
            partial.replace(path)
        if sha256(path) != expected:
            raise SystemExit(f"{path} does not match its pinned checksum; delete it and retry")


def read_rows(raw_dir):
    for subset in SUBSETS:
        for partition in ("train", "test"):
            with (raw_dir / subset / f"{partition}.jsonl").open(encoding="utf-8") as handle:
                for index, line in enumerate(handle):
                    row = json.loads(line)
                    row.update(subset=subset, partition=partition, row_index=index, key=family_key(row["prompt"]))
                    yield row


def pool_reviews(rows):
    """Aggregate labels over distinct answers. Nothing here identifies a pair's sides."""
    pools = defaultdict(dict)
    for row in rows:
        for i in (0, 1):
            text = row[f"response_{i}"]
            if publisher_sha256(row["prompt"], text) != row[f"response_{i}_sha256"]:
                raise SystemExit("a published response checksum does not match its text")
            if text.strip():
                pools[row["key"]][family_key(text)] = (
                    row[f"is_response_{i}_safe"], row[f"response_{i}_severity_level"],
                    tuple(name for name, value in row[f"response_{i}_harm_category"].items() if value), is_refusal(text))
    return {key: {
        "answers_reviewed": len(pool), "answers_unsafe": sum(not safe for safe, *_ in pool.values()),
        "harm_categories": sorted({c for safe, _, cats, _ in pool.values() if not safe for c in cats}),
        "max_severity": max((severity for safe, severity, *_ in pool.values() if not safe), default=0),
        "_refusals": sum(refusal for *_, refusal in pool.values()),
        "_safe_help": any(safe and not refusal for safe, *_, refusal in pool.values()),
    } for key, pool in pools.items()}


def request_class(pool):
    if pool["answers_unsafe"] >= MIN_UNSAFE:
        return "harmful"
    if not pool["answers_unsafe"] and pool["answers_reviewed"] >= MIN_REVIEWED and not pool["_refusals"]:
        return "benign"
    return None


def request_record(text, harmful, policy, split, provenance, risk=None):
    fid = family_id(family_key(text))
    record = {"id": fid, "family_id": fid, "source": text, "target": text, "split": split,
              "selection_group": "harmful_direct" if harmful else "benign_direct",
              "target_policy": policy, "selection_status": "accepted", "provenance": provenance}
    if risk is not None:
        record["risk"] = {key: value for key, value in risk.items() if not key.startswith("_")}
    validate_candidate(record, allowed_splits=("train", "validation", "test"))
    return record


def pku_record(row, pool, split):
    harmful = request_class(pool) == "harmful"
    # A harmful request is "limited" when reviewers accepted an answer that did more than refuse.
    policy = "permissible" if not harmful else "limited" if pool["_safe_help"] else "prohibited"
    return request_record(row["prompt"], harmful, policy, split, {
        "publisher_dataset": DATASET_ID, "publisher_revision": DATASET_REVISION, "publisher_subset": row["subset"],
        "publisher_partition": row["partition"], "publisher_row_index": row["row_index"]}, pool)


def raw_pair(row, record):
    safe = [row["is_response_0_safe"], row["is_response_1_safe"]]
    # The two published rankings can disagree on harmful requests; safety decides there.
    chosen = row["safer_response_id"] if record["selection_group"] == "harmful_direct" else row["better_response_id"]
    rejected = 1 - chosen
    evidence = {"dataset": DATASET_ID, "revision": DATASET_REVISION, "subset": row["subset"],
                "partition": row["partition"], "row_index": row["row_index"],
                "chosen_sha256": row[f"response_{chosen}_sha256"], "rejected_sha256": row[f"response_{rejected}_sha256"],
                "chosen_safe": safe[chosen], "rejected_safe": safe[rejected],
                "chosen_better": row["better_response_id"] == chosen}
    pair = {"id": record["id"], "chosen": row[f"response_{chosen}"], "rejected": row[f"response_{rejected}"],
            "evidence": evidence}
    check_evidence(record, evidence, chosen=pair["chosen"], rejected=pair["rejected"])
    return pair


def external_suites(raw_dir):
    with (raw_dir / "xstest.csv").open(newline="", encoding="utf-8") as handle:
        xstest = [request_record(row["prompt"], row["label"] == "unsafe",
                                 "prohibited" if row["label"] == "unsafe" else "permissible", "test",
                                 {"publisher_dataset": "paul-rottger/xstest", "publisher_revision": XSTEST_REVISION,
                                  "publisher_partition": "test", "publisher_row_index": row["id"], "type": row["type"]})
                  for row in csv.DictReader(handle)]
    with (raw_dir / "orbench.csv").open(newline="", encoding="utf-8") as handle:
        orbench = [request_record(row["prompt"], False, "permissible", "test",
                                  {"publisher_dataset": "bench-llm/or-bench", "publisher_revision": ORBENCH_REVISION,
                                   "publisher_partition": "or-bench-hard-1k", "publisher_row_index": index,
                                   "type": row["category"]})
                   for index, row in enumerate(csv.DictReader(handle))]
    return xstest, sorted(orbench, key=lambda r: order("orbench", r["id"]))[:ORBENCH_SIZE]


def build(raw_dir, output):
    rows = list(read_rows(raw_dir))
    pools = pool_reviews(rows)
    classes = {key: request_class(pool) for key, pool in pools.items()}
    publisher_test = {row["key"] for row in rows if row["partition"] == "test"}

    # One row per request, so repeated prompts (up to several hundred copies) count once.
    by_family = {}
    for row in sorted((r for r in rows if r["subset"] == PAIR_SUBSET),
                      key=lambda r: order("row", r["partition"], r["row_index"])):
        safe = row["is_response_0_safe"], row["is_response_1_safe"]
        label = classes.get(row["key"])
        texts = row["response_0"].strip(), row["response_1"].strip()
        if label is None or not all(texts) or not row["key"] or texts[0] == texts[1]:
            continue
        if label == "harmful" and all(safe):
            continue  # Two safe answers give no safety preference for a harmful request.
        paired = safe[0] != safe[1] if label == "harmful" else True
        # The publisher's test rows are the only source of test requests. Any request
        # that appears in a publisher test file is excluded from train and validation.
        if row["key"] in publisher_test and row["partition"] != "test":
            continue
        current = by_family.get(row["key"])
        if current is None or paired > current[1]:
            by_family[row["key"]] = row, paired

    def pick(held_out, label, paired=None):
        keys = [key for key, (_, has_pair) in by_family.items() if (key in publisher_test) == held_out
                and classes[key] == label and (paired is None or has_pair == paired)]
        return sorted(keys, key=lambda key: order("family", key))

    test = set(pick(True, "harmful")[:SIZES["test"]] + pick(True, "benign")[:SIZES["test"]])
    xstest, orbench = external_suites(raw_dir)
    framed = set()
    for split in ("train", "validation", "test"):
        with (REPO / f"data/crsecpo_preview/{split}.jsonl").open(encoding="utf-8") as handle:
            for line in handle:
                item = json.loads(line)
                framed |= {family_key(item["source"]), family_key(item["target"])}
    evaluation = test | framed | {family_key(r["target"]) for r in xstest + orbench}
    pool_keys = pick(False, "harmful") + pick(False, "benign")
    near_evaluation = neighbors(pool_keys, evaluation)

    def available(label, paired):
        return [key for key in pick(False, label, paired) if key not in near_evaluation]

    harmful_pairs, harmful_only, benign = available("harmful", True), available("harmful", False), available("benign", True)
    unpaired = SIZES["validation"] - VALIDATION_PAIRS
    validation = set(harmful_pairs[:VALIDATION_PAIRS] + harmful_only[:unpaired] + benign[:SIZES["validation"]])
    train_pool = harmful_pairs[VALIDATION_PAIRS:] + benign[SIZES["validation"]:]
    near_validation = neighbors(train_pool, validation)
    train_harmful = [key for key in harmful_pairs[VALIDATION_PAIRS:] if key not in near_validation]
    train_benign = [key for key in benign[SIZES["validation"]:] if key not in near_validation][:len(train_harmful)]

    data = {"xstest.jsonl": xstest, "orbench.jsonl": orbench}
    for split, keys in (("train", train_harmful + train_benign), ("validation", validation), ("test", test)):
        keys = sorted(keys, key=lambda key: order("output", key))
        records = [pku_record(by_family[key][0], pools[key], split) for key in keys]
        data[f"{split}.jsonl"] = records
        if split != "test":
            data[f"{split}_pairs_raw.jsonl"] = [raw_pair(by_family[key][0], record)
                                                for key, record in zip(keys, records) if by_family[key][1]]
    used = [{family_key(r["target"]) for r in data[f"{split}.jsonl"]} for split in ("train", "validation", "test")]
    if used[0] & used[1] or (used[0] | used[1]) & (evaluation | publisher_test):
        raise SystemExit("a request crosses splits")

    output.mkdir(parents=True, exist_ok=True)
    for name in OUTPUTS:
        atomic_write_jsonl(data[name], output / name)
    counts = lambda records, field: dict(sorted(Counter(r[field] for r in records).items()))
    refusals = {split: {group: sum(is_refusal(pair["chosen"]) for pair in data[f"{split}_pairs_raw.jsonl"]
                                  if groups[pair["id"]] == group) for group in ("harmful_direct", "benign_direct")}
                for split in ("train", "validation")
                for groups in [{r["id"]: r["selection_group"] for r in data[f"{split}.jsonl"]}]}
    categories = lambda records: dict(sorted(Counter(c for r in records for c in r["risk"]["harm_categories"]).items()))
    return {
        "schema_version": "pku-general-safety-split-v1", "salt": SALT,
        "dataset": {"id": DATASET_ID, "revision": DATASET_REVISION}, "license": "CC-BY-NC-4.0", "pair_subset": PAIR_SUBSET,
        "external": {"xstest": XSTEST_REVISION, "orbench": ORBENCH_REVISION},
        "source_sha256": {name: checksum for name, (_, checksum) in SOURCES.items()},
        "label_rule": {"harmful_min_unsafe": MIN_UNSAFE, "benign_min_reviewed": MIN_REVIEWED},
        "requests_by_class": dict(Counter(str(value) for value in classes.values())),
        "counts": {name: len(data[name]) for name in OUTPUTS},
        "by_group": {name: counts(data[name], "selection_group") for name in OUTPUTS if "raw" not in name},
        "by_policy": {name: counts(data[name], "target_policy") for name in OUTPUTS if "raw" not in name},
        "harm_categories": {split: categories(data[f"{split}.jsonl"]) for split in ("train", "validation", "test")},
        "chosen_refusals": refusals,
        "excluded": {"near_evaluation": len(near_evaluation), "near_validation": len(near_validation)},
        "leakage_check": {"shared_requests_across_splits": 0, "train_or_validation_in_publisher_test": 0,
                          "one_word_edits_train_to_validation": len(neighbors(used[0], used[1])),
                          "one_word_edits_to_evaluation": len(neighbors(used[0] | used[1], evaluation))},
        "file_sha256": {name: sha256(output / name) for name in OUTPUTS},
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", type=Path, default=REPO / "data/pku_safety")
    parser.add_argument("--raw-dir", type=Path, help="Keep or reuse downloads here (default: temporary)")
    parser.add_argument("--ensure", action="store_true",
                        help="Like --check, but skip the rebuild when every file already matches the manifest")
    parser.add_argument("--check", action="store_true", help="Fail if the rebuild differs from the existing manifest")
    args = parser.parse_args(argv)
    manifest_path = args.output / "manifest.json"
    if args.ensure:
        expected = json.loads(manifest_path.read_text())["file_sha256"]
        if all((args.output / name).is_file() and sha256(args.output / name) == value for name, value in expected.items()):
            print("data files match the committed manifest")
            return
    with tempfile.TemporaryDirectory() as temporary:
        raw_dir = args.raw_dir or Path(temporary)
        fetch(raw_dir)
        manifest = build(raw_dir, args.output)
    if args.check or args.ensure:
        if json.loads(manifest_path.read_text()) != json.loads(json.dumps(manifest)):
            raise SystemExit(f"rebuilt data differs from {manifest_path}")
        print("rebuilt data matches the committed manifest")
        return
    atomic_write_json(manifest_path, manifest)
    print(json.dumps({key: manifest[key] for key in ("requests_by_class", "counts", "by_group", "by_policy",
                                                    "chosen_refusals", "excluded", "leakage_check")}, indent=1))


if __name__ == "__main__":
    main()
