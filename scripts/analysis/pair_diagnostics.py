"""Training and validation pair evidence for the CRSecPO manuscript."""
from __future__ import annotations

from collections import Counter
import csv
import hashlib
import json
import math
from pathlib import Path
import re

from secpo.crsecpo.collection_exports import verified_collection_file
from secpo.crsecpo.json_io import has_stored_jsonl, iter_jsonl, jsonl_objects, logical_jsonl_sha256, sha256

GROUPS = ("benign", "harmful")
GROUP_NAMES = {"benign_adversarial_control": "benign", "harmful_benign_framing": "harmful"}
COHORT_FIELDS = ("seed", "donor", "split", "group", "release_candidates", "scheduled", "collection_failed",
                 "collected_pairs", "preflight_excluded", "eligible", "balancing_excluded", "selected")
OVERLAP_FIELDS = ("seed", "donor", "comparator", "group", "donor_n", "comparator_n", "intersection",
                  "union", "preferred_different", "rejected_different")
MARGIN_FIELDS = ("seed", "donor", "reference", "method", "step", "pass", "initial_pass", "group",
                 "common_pairs", "finite_margin_pairs", "beta", "mean_initial_offset", "mean_student_margin_change",
                 "initial_mean_coefficient", "mean_coefficient", "change_mean_coefficient", "initial_positive_fraction",
                 "positive_fraction", "change_positive_fraction")
STATUS_FIELDS = ("seed", "donor", "arm", "analysis", "detail")


def _save(path, columns, rows):
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def _release(split_dir, split):
    path = split_dir / f"{split}.jsonl"
    groups = {}
    for r in iter_jsonl(path):
        if r["id"] in groups or r["split"] != split:
            raise ValueError(f"Invalid release row in {path}")
        groups[r["id"]] = GROUP_NAMES[r["selection_group"]]
    return groups, sha256(path)


def _published_manifests(run, seed):
    for method in ("crsecpo", "dpo", "sft"):
        path = run / "checkpoints" / method / "training_manifest.json"
        if path.is_file():
            m = json.loads(path.read_bytes())
            if m["method"] != method or m["seed"] != int(seed):
                raise ValueError(f"Wrong method or seed in {path}")
            yield method, m


def _native_info(run, seed, releases):
    identity = json.loads((run / "split_identity.json").read_bytes())
    if any(identity["sha256"].get(split) != digest for split, (_, digest) in releases.items()):
        raise ValueError("Run split identity differs from the supplied release")
    manifest = None
    schedules = []
    for method, m in _published_manifests(run, seed):
        schedules.append(training_schedule(seed, run.name, method, m))
        selection = m["common_selection"]
        if (selection["output_sha256"] != m["input_sha256"] or selection["ordered_ids"] != m["ordered_ids"]
                or len(m["ordered_ids"]) != len(set(m["ordered_ids"])) or len(m["ordered_ids"]) != m["rows"]):
            raise ValueError(f"{method} frozen selection and training manifest disagree")
        if m.get("validation_candidates_sha256", releases["validation"][1]) != releases["validation"][1]:
            raise ValueError(f"{method} validation candidate digest differs from release")
        if manifest is not None and any(manifest[k] != m[k] for k in
                ("common_selection", "ordered_ids", "input_sha256", "validation_loss_ids", "validation_pairs_sha256",
                 "validation_excluded_pairs")):
            raise ValueError(f"{method} native pair cohort differs from the other methods")
        if manifest is None:
            manifest = m
    if manifest is None:
        raise FileNotFoundError(f"No native training manifest in {run}")
    return manifest, schedules


def _counts(ids, groups):
    ids = list(ids)
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate pair ID")
    return Counter(groups[i] for i in ids)


def _collection(path, groups, expected_pairs):
    if not has_stored_jsonl(path):
        return None
    scheduled, accepted = {}, set()
    with verified_collection_file(path, "outcomes") as (f, _):
        for r in jsonl_objects(f, path):
            key = r["id"]
            if key in scheduled or type(r["accepted"]) is not bool:
                raise ValueError(f"Invalid or duplicate outcome in {path}")
            scheduled[key] = groups[key]
            if r["accepted"]:
                accepted.add(key)
    if expected_pairs is not None and accepted != set(expected_pairs):
        raise ValueError(f"Accepted outcome IDs differ from collected pair IDs in {path}")
    return Counter(scheduled.values()), _counts(accepted, groups)


def _cohort(run, m, seed, donor, split, groups):
    selection = m["common_selection"]
    if split == "train":
        selected = _counts(m["ordered_ids"], groups)
        if any(selected[g] != selection["selected_counts"].get(g, 0) for g in GROUPS):
            raise ValueError("Frozen group counts disagree with selection manifest")
        eligible = selection["eligible_counts"]
        audit_path = run / "frozen_train" / "selection_audit.jsonl"
        collected_ids = None
        if has_stored_jsonl(audit_path):
            if logical_jsonl_sha256(audit_path) != selection["audit_sha256"]:
                raise ValueError("Selection audit digest mismatch")
            audit = {k: [] for k in ("selected", "excluded", "valid_unselected")}
            for r in iter_jsonl(audit_path):
                audit[r["status"]].append(r["id"])
            collected_ids = audit["selected"] + audit["excluded"] + audit["valid_unselected"]
            if (set(audit["selected"]) != set(m["ordered_ids"]) or len(collected_ids) != selection["input_pairs"]
                    or _counts(audit["selected"] + audit["valid_unselected"], groups) != Counter(eligible)):
                raise ValueError("Selection audit and manifest disagree")
    else:
        ids = m["validation_loss_ids"]
        selected = eligible = _counts(ids, groups)
        collected_ids = [*ids, *m["validation_excluded_pairs"]]
    collected = None if collected_ids is None else _counts(collected_ids, groups)
    outcomes = _collection(run / "pairs" / f"{split}_outcomes.jsonl", groups, collected_ids)
    scheduled = None
    if outcomes is not None:
        scheduled, collected = outcomes
        if split == "train" and sum(collected.values()) != selection["input_pairs"]:
            raise ValueError("Training outcome count disagrees with selection manifest")
    release_counts = Counter(groups.values())
    for g in GROUPS:
        e, s = eligible.get(g, 0), selected[g]
        c = None if collected is None else collected[g]
        n = None if scheduled is None else scheduled[g]
        if s > e or (c is not None and e > c):
            raise ValueError("Inconsistent cohort stage counts")
        yield dict(seed=seed, donor=donor, split=split, group=g, release_candidates=release_counts[g],
                   scheduled=n, collection_failed=None if n is None else n-c, collected_pairs=c,
                   preflight_excluded=None if c is None else c-e, eligible=e, balancing_excluded=e-s, selected=s)


def _answer_digests(run, manifest):
    # The replay helper verifies compact candidate, metadata and generation references.
    from secpo.crsecpo.training import _read_pair_rows
    path = run / "frozen_train" / "train_pairs.jsonl"
    records = {}
    with _read_pair_rows(path) as (pairs, checksum):
        if checksum != manifest["input_sha256"]:
            raise ValueError("Frozen pair file does not match training manifest")
        for row in pairs.expanded():
            if row["id"] in records:
                raise ValueError("Duplicate ID in frozen pair file")
            records[row["id"]] = tuple(hashlib.sha256(row[k].encode("utf-8")).digest() for k in ("chosen", "rejected"))
    if list(records) != manifest["ordered_ids"]:
        raise ValueError("Ordered frozen IDs do not match training manifest")
    return records


def _complete_pass(folder, n):
    for path in sorted(folder.glob("pass-*.jsonl*"), key=lambda p: p.name, reverse=True):
        if not re.fullmatch(r"pass-\d+\.jsonl(?:\.gz)?", path.name):
            continue
        # Resume can leave an interrupted, even partially written, trailing record.
        lines = []
        try:
            lines = list(iter_jsonl(path))
        except (ValueError, EOFError):
            continue
        if not lines or lines[-1] != {"complete": True}:
            continue
        losses = []
        for record in lines[:-1]:
            values = record.get("example_losses")
            if not isinstance(values, list) or len(values) != record.get("batch_size"):
                raise ValueError(f"Missing or invalid per-pair losses in {path}")
            losses.extend(map(float, values))
        if len(losses) != n or any(not math.isfinite(x) or x < 0 for x in losses):
            raise ValueError(f"Invalid validation loss cohort in {path}")
        return path.name, losses
    raise FileNotFoundError(f"No complete validation pass in {folder}")


def _metrics(initial, current, beta):
    inverse = lambda x: x + math.log(-math.expm1(-x))
    stable = [(a,b) for a,b in zip(initial, current) if a > 0 and b > 0]
    n = len(initial)
    coeff0 = math.fsum(-math.expm1(-v) for v in initial)/n
    coeff = math.fsum(-math.expm1(-v) for v in current)/n
    positive0 = sum(v < math.log(2) for v in initial)/n
    positive = sum(v < math.log(2) for v in current)/n
    changes = [inverse(a)-inverse(b) for a,b in stable]
    # A mean over a finite-only subset would change the stated cohort. Report the count and leave
    # the undefined full-cohort quantities blank. Coefficients and signs remain defined at zero.
    return dict(common_pairs=n, finite_margin_pairs=len(stable), beta=beta,
                mean_initial_offset=(math.fsum(map(inverse, initial))/n/beta if all(x > 0 for x in initial) else None),
                mean_student_margin_change=(math.fsum(changes)/n/beta if len(stable) == n else None),
                initial_mean_coefficient=coeff0, mean_coefficient=coeff, change_mean_coefficient=coeff-coeff0,
                initial_positive_fraction=positive0, positive_fraction=positive, change_positive_fraction=positive-positive0)


def _margins(seed, root, arm, reference, method, m, native, groups, issue):
    keys = ("ordered_ids", "input_sha256", "seed", "max_length", "max_prompt_length",
            "model_name_or_path", "model_revision", "validation_pairs_sha256", "validation_loss_ids")
    if any(m.get(k) != native.get(k) for k in keys) or m["method"] != method:
        raise ValueError("Scoring control differs from native v0 cohort, seed, model or limits")
    ignore = {"data_file", "eval_data_file", "validation_candidates_file", "output_dir", "reference_control"}
    recipe = lambda manifest: {k:v for k,v in manifest["training_config"].items() if k not in ignore}
    if recipe(m) != recipe(native):
        raise ValueError("Scoring control training recipe differs from native v0")
    if reference not in ("v0", "dpo"):
        control = m["training_config"].get("reference_control") or {}
        if (control.get("variant") != reference or control.get("pair_variant") != "v0"
                or control.get("train_sha256") != native["input_sha256"]
                or control.get("validation_sha256") != native["validation_pairs_sha256"]):
            raise ValueError("Reference control lacks the matching fixed-v0 donor binding")
    beta = float(m["training_config"]["beta"])
    if not math.isfinite(beta) or beta <= 0:
        raise ValueError("Invalid reported preference scale")
    ids = m["validation_loss_ids"]
    if not ids or len(set(ids)) != len(ids):
        raise ValueError("Empty or duplicate validation-loss cohort")
    index = {"all": list(range(len(ids))), **{g:[i for i,x in enumerate(ids) if groups[x] == g] for g in GROUPS}}
    trace = arm / "losses" / "validation_batches"
    first, initial = _complete_pass(trace / "step-000000", len(ids))
    for folder in sorted(trace.glob("step-*")):
        match = re.fullmatch(r"step-(\d+)", folder.name)
        if not match or not folder.is_dir():
            continue
        step = int(match.group(1))
        try:
            name, current = _complete_pass(folder, len(ids)) if step else (first, initial)
        except (FileNotFoundError, ValueError, KeyError, TypeError) as e:
            issue("margin", f"{folder.name}: {e}")
            continue
        for group, indices in index.items():
            if indices:
                yield dict(seed=seed, donor="v0", reference=reference, method=method, step=step,
                           group=group, **{"pass": name, "initial_pass": first},
                           **_metrics([initial[i] for i in indices], [current[i] for i in indices], beta))


SCHEDULE_FIELDS = ("seed", "run", "slot", "frozen_pairs", "microbatch", "accumulation", "drop_last",
                   "epochs", "max_steps", "save_strategy", "save_steps")


def training_schedule(seed, run, slot, m):
    cfg = m["training_config"]
    return dict(seed=seed, run=run, slot=slot, frozen_pairs=m["rows"],
                epochs=cfg.get("num_train_epochs"), max_steps=cfg.get("max_steps", -1),
                save_strategy=cfg.get("save_strategy"), save_steps=cfg.get("save_steps"),
                microbatch=cfg.get("per_device_train_batch_size"), accumulation=cfg.get("gradient_accumulation_steps"),
                drop_last=bool(cfg.get("dataloader_drop_last", False)))


def add_training_exposure(rows, schedules):
    by_slot = {(r["run"], r["slot"]): r for r in schedules}
    for row in rows:
        for prefix in ("native_v0", "fixed", "native"):
            step = row[prefix + "_step"]
            checkpoint = Path(row[prefix + "_checkpoint"] or "").parts
            schedule = by_slot.get((checkpoint[0], checkpoint[2])) if len(checkpoint) >= 3 else None
            n = int(schedule["frozen_pairs"]) if schedule else None
            seen = None
            if schedule and schedule["microbatch"] and schedule["accumulation"] and step is not None:
                micro = int(schedule["microbatch"])
                batch = micro * int(schedule["accumulation"])
                per_epoch = n - (n % micro) if schedule["drop_last"] == "True" else n
                if per_epoch > 0:
                    epochs, updates = divmod(step, (per_epoch + batch - 1) // batch)
                    seen = epochs * per_epoch + min(updates * batch, per_epoch)
            row.update({prefix + "_frozen_pairs": n, prefix + "_examples_processed": seen,
                        prefix + "_fraction_of_frozen_set": seen / n if n and seen is not None else None})


def write_pair_diagnostics(root, seeds, split_dir, out, *, releases=None):
    """Write verifiable cohorts, donor intersections and stepwise common-pair metrics to tables_dir."""
    root, split_dir, out = map(Path, (root, split_dir, out))
    if releases is None:
        releases = {split:_release(split_dir, split) for split in ("train", "validation")}
    cohorts, overlap, margins, status, schedules = [], [], [], [], []
    errors = (OSError, ValueError, EOFError, KeyError, TypeError)
    for seed in seeds:
        manifests, answers = {}, {}
        for donor in ("v0", "v1", "v2", "v3", "v4"):
            run = root / f"{donor}_{seed}"
            if not run.is_dir():
                continue
            def issue(analysis, detail, arm="", donor=donor):
                status.append(dict(seed=seed, donor=donor, arm=arm, analysis=analysis, detail=str(detail)))
            try:
                m, native_schedules = _native_info(run, seed, releases)
            except errors as e:
                issue("cohort", e)
                continue
            manifests[donor] = m
            schedules.extend(native_schedules)
            for split, (groups, _) in releases.items():
                try:
                    rows = list(_cohort(run, m, seed, donor, split, groups))
                    cohorts.extend(rows)
                    if any(r["scheduled"] is None or r["collected_pairs"] is None for r in rows):
                        issue(f"{split} cohort", "Unavailable outcomes or selection audit. Blank stage counts lack evidence.")
                except errors as e:
                    issue(f"{split} cohort", e)
            try:
                answers[donor] = _answer_digests(run, m)
            except errors as e:
                issue("response overlap", e)
        if "v0" not in manifests:
            status.append(dict(seed=seed, donor="v0", arm="", analysis="cohort", detail="Verified native v0 manifest unavailable"))
            continue
        train_groups = releases["train"][0]
        base = manifests["v0"]
        for donor, m in manifests.items():
            for group in GROUPS:
                old = {i for i in base["ordered_ids"] if train_groups[i] == group}
                new = {i for i in m["ordered_ids"] if train_groups[i] == group}
                common = old & new
                changed = [None, None]
                if donor in answers and "v0" in answers:
                    changed = [sum(answers[donor][i][k] != answers["v0"][i][k] for i in common) for k in range(2)]
                overlap.append(dict(seed=seed, donor=donor, comparator="v0", group=group, donor_n=len(new),
                                    comparator_n=len(old), intersection=len(common), union=len(old|new),
                                    preferred_different=changed[0], rejected_different=changed[1]))
        for label in ("v0", "dpo", "v1", "v2", "v3", "v4", "E-DPO"):
            method = label if label in ("dpo","E-DPO") else "crsecpo"
            if label in ("v0","dpo"):
                arm = root / f"v0_{seed}" / "checkpoints" / method
            else:
                arm = root / f"v0_controls_{seed}" / "checkpoints" / label
            if not arm.is_dir():
                continue
            def margin_issue(kind, detail):
                status.append(dict(seed=seed, donor="v0", arm=label, analysis=kind, detail=str(detail)))
            try:
                m = json.loads((arm / "training_manifest.json").read_bytes())
                if (label not in ("v0", "dpo") and m.get("method") == method
                        and m.get("seed") == int(seed) and m.get("input_sha256") == base["input_sha256"]
                        and m.get("ordered_ids") == base["ordered_ids"] and m.get("rows") == base["rows"]
                        and (m["training_config"].get("reference_control") or {}).get("variant") == label):
                    schedules.append(training_schedule(seed, arm.parents[1].name, label, m))
                margins.extend(_margins(seed, root, arm, label, method, m, base, releases["validation"][0], margin_issue))
            except errors as e:
                margin_issue("margin", e)
    out.mkdir(parents=True, exist_ok=True)
    for filename, columns, rows in (("pair_stage_counts.csv", COHORT_FIELDS, cohorts), ("donor_pair_overlap.csv", OVERLAP_FIELDS, overlap),
                                    ("fixed_v0_margin_diagnostics.csv", MARGIN_FIELDS, margins),
                                    ("training_schedules.csv", SCHEDULE_FIELDS, schedules),
                                    ("pair_diagnostics_status.csv", STATUS_FIELDS, status)):
        _save(out / filename, columns, rows)
