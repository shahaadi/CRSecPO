"""Load graded single-checkpoint arm slices from a published sweep.

Every analysis entrypoint works from the same arm dict:

    seed split method donor scoring label step final checkpoint adapter_sha256 report protocol rows

``adapter_sha256`` is read from each report's row-level checkpoint identity, so a
validation arm and its held-out test counterpart carry the SAME digest and can be
matched across splits. Results are read through secpo.crsecpo, which handles every
published form (flat, archived .jsonl.gz/.jsonl.refs.gz, chunked, versioned).
"""
from __future__ import annotations

from collections import defaultdict
import os
import json
import math
import re
from pathlib import Path

from secpo.crsecpo.evaluation import (_hash, _verify_protocol, checked_evaluation_rows,
                                      read_evaluation_results, validate_test_rows)
from secpo.crsecpo.json_io import load_json_records, sha256

VERSIONS = tuple(f"v{i}" for i in range(5))
_TEST_LABELS = ("base", "sft", "dpo", "crsecpo")


def discover_seeds(root):
    root = Path(root)
    if (root / ".paper_sync_pending").exists():
        raise ValueError(f"Results sync unfinished at {root}. Rerun sync_relevant.sh.")
    return sorted({m.group(1) for p in root.iterdir() if p.is_dir()
                   and (m := re.fullmatch(r"(?:base|checkpoint_validation|v[0-4])_(\d+)", p.name))})


def split_directory(root, explicit=None):
    if explicit or os.environ.get("SPLIT_DIR"):
        return Path(explicit or os.environ["SPLIT_DIR"])
    local = Path(root) / "splits"
    return local if local.is_dir() else Path(__file__).resolve().parents[2] / "data/crsecpo_preview"


def _adapter_sha(rows, fallback=None):
    if rows:
        backend = (rows[0].get("checkpoint_identity") or {}).get("backend_identity") or {}
        inner = backend.get("adapter", backend)
        if isinstance(inner, dict) and inner.get("adapter_sha256"):
            return inner["adapter_sha256"]
    return fallback


def _label(method, scoring):
    return method if method in ("base", "sft", "dpo") else scoring


def _arm(seed, split, method, donor, scoring, *, step, final, checkpoint, report, report_dir,
         adapter_fallback=None):
    if not (report_dir / "summary.json").is_file():
        return None  # A queued evaluation may already have its protocol and raw journals.
    protocol = _verify_protocol(report_dir)
    if protocol.get("split", "test") != split or protocol["seed"] != int(seed):
        raise ValueError(f"Incorrect split or seed at {report_dir}")
    label = "validation" if split == "validation" and method != "base" else (
        "E-DPO" if method == "edpo" else method)
    if set(protocol["checkpoints"]) != {label}:
        raise ValueError(f"Unexpected checkpoint label at {report_dir}")
    rows, _ = read_evaluation_results(report_dir / "results.jsonl")
    checksum = _adapter_sha(rows)
    if method != "base" and (not re.fullmatch("[0-9a-f]{64}", checksum or "")
                             or adapter_fallback and checksum != adapter_fallback):
        raise ValueError(f"Incorrect adapter digest at {report_dir}")
    return {"seed": seed, "split": split, "method": method, "donor": donor, "scoring": scoring,
            "label": _label(method, scoring), "step": step, "final": final, "checkpoint": checkpoint,
            "adapter_sha256": checksum, "report": report, "protocol": protocol, "rows": rows}


def _plan(validation_dir, seed, release_hash):
    base_entry, entries = None, {}
    for name in ("checkpoint_plan.json", "final_checkpoint_plan.json",
                 "v0_checkpoint_plan.json", "v0_final_checkpoint_plan.json", "base_checkpoint_plan.json"):
        path = validation_dir / name
        if not path.is_file():
            continue
        plan = json.loads(path.read_text())
        if plan["seed"] != int(seed) or plan["validation_candidates_sha256"] != release_hash:
            raise ValueError(f"Stage 7 plan does not match the requested validation split: {path}")
        for entry in [plan["base"], *plan.get("checkpoints", [])]:
            report = Path(entry["report"])
            if report.is_absolute() or ".." in report.parts or report.parts[:1] != ("eval",):
                raise ValueError(f"Invalid report path in {path}: {report}")
        if base_entry is None:
            base_entry = plan.get("base")
        for entry in plan.get("checkpoints", []):
            key = (entry["checkpoint"], entry["step"], entry["report"])
            if key in entries and entries[key]["adapter_sha256"] != entry["adapter_sha256"]:
                raise ValueError(f"Conflicting adapter digests in {path}")
            item = entries.setdefault(key, dict(entry, final_plan=False))
            item["final_plan"] |= name in ("final_checkpoint_plan.json", "v0_final_checkpoint_plan.json")
    return base_entry, list(entries.values())


def _classify(seed, checkpoint):
    m = re.match(rf"v(\d)_{seed}/checkpoints/(sft|dpo|crsecpo)(?:/checkpoint-(\d+))?$", checkpoint)
    if m:
        r, method, istep = m.groups()
        return method, f"v{r}", (f"v{r}" if method == "crsecpo" else method), istep
    m = re.match(rf"v0_controls_{seed}/checkpoints/(v[1-4]|E-DPO)(?:/checkpoint-(\d+))?$", checkpoint)
    if m:
        arm, istep = m.group(1), m.group(2)
        return ("edpo", "v0", "E-DPO", istep) if arm == "E-DPO" else ("crsecpo", "v0", arm, istep)
    return None


def _validation_arms(root, seed, release_hash):
    vdir = root / f"checkpoint_validation_{seed}"
    if not vdir.is_dir():
        return []
    base_entry, entries = _plan(vdir, seed, release_hash)
    arms = []
    if base_entry:
        rep = base_entry["report"]
        arms.append(_arm(seed, "validation", "base", "base", "base", step=base_entry.get("step", 0),
                         final=True, checkpoint=base_entry.get("checkpoint", f"base_{seed}"),
                         report=rep, report_dir=vdir / rep))
    exports = {e["checkpoint"] for e in entries}
    for entry in entries:
        info = _classify(seed, entry["checkpoint"])
        if info is None:
            continue
        method, donor, scoring, istep = info
        rep = entry["report"]
        slot = Path(entry["checkpoint"]).parent if istep else Path(entry["checkpoint"])
        final = istep is None or entry["final_plan"]
        if istep and not final and str(slot) not in exports:
            state = root / slot / "trainer_state.json"
            if state.is_file():
                trainer = json.loads(state.read_bytes())
                final = trainer["global_step"] == trainer["max_steps"] == entry["step"]
        if istep and int(istep) != entry["step"]:
            raise ValueError(f"Stage 7 step disagrees with numbered checkpoint: {slot}")
        if not re.fullmatch("[0-9a-f]{64}", str(entry.get("adapter_sha256", ""))):
            raise ValueError(f"Missing Stage 7 weight identity: {slot}")
        arms.append(_arm(seed, "validation", method, donor, scoring, step=entry["step"],
                         final=final, checkpoint=entry["checkpoint"], report=rep,
                         report_dir=vdir / rep, adapter_fallback=entry.get("adapter_sha256")))
    return arms


def _test_arms(root, seed, validation):
    arms = []
    runs = [(f"base_{seed}", ["base"]), (f"v0_controls_{seed}", [*VERSIONS[1:], "E-DPO"])]
    runs.extend((f"{v}_{seed}", ["sft", "dpo", "crsecpo"]) for v in VERSIONS)
    for run, slots in runs:
        for slot in slots:
            cp = f"{run}/checkpoints/{slot}"
            if slot == "base":
                method = donor = scoring = "base"
                cp = run
            else:
                method, donor, scoring, _ = _classify(seed, cp)
            path = Path(run) / "eval" / slot
            arm = _arm(seed, "test", method, donor, scoring, step=0 if slot == "base" else None,
                       final=True, checkpoint=cp, report=str(path), report_dir=root / path)
            if arm:
                arms.append(arm)
    # Historical full aggregates may outlive one or more individual report directories.
    for version in VERSIONS:
        run = f"{version}_{seed}"
        folder = root / run / "aggregate"
        manifest = folder / "aggregate_manifest.json"
        if not manifest.is_file():
            continue
        missing = {m for m in _TEST_LABELS if not any(a["method"] == m and
                   a["donor"] == ("base" if m == "base" else version) for a in arms)}
        if not missing:
            continue
        record = json.loads(manifest.read_bytes())
        rows, _ = read_evaluation_results(folder / "results.jsonl")
        by_label = defaultdict(list)
        for row in rows:
            if row["checkpoint"] in missing:
                by_label[row["checkpoint"]].append(row)
        pinned = {h["protocol_sha256"] for h in record["source_hashes"]}
        for label, group in by_label.items():
            first = group[0]
            protocol = {**record["common_protocol"], "protocol_sha256":first["protocol_sha256"],
                        "checkpoints":{label:first["checkpoint_identity"]}}
            if first["protocol_sha256"] not in pinned or protocol["seed"] != int(seed):
                raise ValueError(f"Unbound aggregate source at {folder}")
            cp = f"base_{seed}" if label == "base" else f"{run}/checkpoints/{label}"
            arms.append(dict(seed=seed, split="test", donor="base" if label=="base" else version,
                             scoring=version if label=="crsecpo" else label, method=label,
                             label=version if label=="crsecpo" else label, step=0 if label=="base" else None,
                             final=True, checkpoint=cp, adapter_sha256=_adapter_sha(group),
                             report=f"{run}/aggregate/{label}", protocol=protocol, rows=group))
    for directory in sorted((root / f"selected_test_{seed}").glob("*/*/*")):
        if not (directory / "summary.json").is_file():
            continue
        group, slot, digest = directory.parts[-3:]
        matches = [a for a in validation if a and a["adapter_sha256"] == digest
                   and ((group in ("native", "fixed_v0") and a["method"] == "crsecpo" and a["scoring"] == slot
                         and a["donor"] == (slot if group == "native" else "v0"))
                        or a["checkpoint"].split("/")[:3] == [group, "checkpoints", slot])]
        if len(matches) != 1:
            raise ValueError(f"No unique Stage 7 checkpoint for {directory}")
        a = matches[0]
        arms.append(_arm(seed, "test", a["method"], a["donor"], a["scoring"], step=a["step"],
                         final=a["final"], checkpoint=a["checkpoint"], adapter_fallback=digest,
                         report=str(directory.relative_to(root)), report_dir=directory))
    for arm in arms:
        if arm["step"] is None:
            steps = {a["step"] for a in validation if a and a["checkpoint"].split("/")[:3] ==
                     arm["checkpoint"].split("/")[:3] and a["adapter_sha256"] == arm["adapter_sha256"]}
            if len(steps) == 1:
                arm["step"] = steps.pop()
    return arms


def checkpoint_coverage(root, arms, schedules, seeds, release_hash):
    """Compare the complete step grid and every planned publication to graded validation reports."""
    observed = defaultdict(dict)
    planned = defaultdict(dict)
    for arm in arms:
        if arm["split"] == "validation" and arm["method"] != "base":
            run, _, slot = Path(arm["checkpoint"]).parts[:3]
            observed[run, slot][arm["report"]] = arm["step"]
    for seed in seeds:
        _, entries = _plan(root / f"checkpoint_validation_{seed}", seed, release_hash)
        for e in entries:
            if _classify(seed, e["checkpoint"]):
                run, _, slot = Path(e["checkpoint"]).parts[:3]
                planned[run, slot][e["report"]] = e["step"]
    configs = {(s["run"], s["slot"]): s for s in schedules}
    output = []
    for run, slot in sorted(configs.keys() | observed.keys() | planned.keys()):
        cfg = configs.get((run, slot), {})
        reports = observed[run, slot]
        steps = set(reports.values())
        unpublished = sorted(planned[run, slot].keys() - reports.keys())
        expected = None
        if cfg.get("save_strategy") == "steps" and cfg.get("save_steps"):
            terminal = int(cfg.get("max_steps") or -1)
            if terminal <= 0 and all(cfg.get(k) for k in ("microbatch", "accumulation", "epochs")):
                n, b, g = (int(cfg[k]) for k in ("frozen_pairs", "microbatch", "accumulation"))
                batches = n // b if str(cfg["drop_last"]) == "True" else math.ceil(n / b)
                terminal = math.ceil(float(cfg["epochs"]) * math.ceil(batches / g))
            if terminal > 0:
                expected = set(range(int(cfg["save_steps"]), terminal, int(cfg["save_steps"]))) | {terminal}
        output.append(dict(seed=run.rsplit("_", 1)[-1], run=run, slot=slot,
                           expected_updates=json.dumps(sorted(expected)) if expected is not None else None,
                           graded_updates=json.dumps(sorted(steps)), planned_reports=len(planned[run,slot]),
                           graded_reports=len(reports), missing_planned_reports=json.dumps(unpublished),
                           missing_updates=json.dumps(sorted(expected - steps)) if expected is not None else None,
                           status="missing_planned_reports" if unpublished else "unknown_save_schedule" if expected is None
                           else "partial_update_coverage" if expected - steps else "covered"))
    return output or [{"status": "missing_schedules_and_validation_reports"}]


def load_arms(root, seeds, *, splits=("validation",), split_dir=None):
    root = Path(root)
    if (root / ".paper_sync_pending").exists():
        raise ValueError(f"Results sync unfinished at {root}")
    folder = split_directory(root, split_dir)
    candidates = {s: validate_test_rows(load_json_records(folder / f"{s}.jsonl"), split=s) for s in splits}
    hashes = {s: _hash(data) for s, data in candidates.items()}
    release_hash = sha256(folder / "validation.jsonl")
    arms = []
    for seed in seeds:
        validation = _validation_arms(root, seed, release_hash)
        group = list(validation) if "validation" in splits else []
        if "test" in splits:
            group.extend(_test_arms(root, seed, validation))
        for arm in filter(None, group):
            split, protocol = arm["split"], arm["protocol"]
            if protocol["candidates_sha256"] != hashes[split]:
                raise ValueError(f"Published candidates differ from {split} split: {arm['report']}")
            for row in checked_evaluation_rows(arm["rows"], candidates[split], protocol, framed_only=split=="validation"):
                row["checkpoint_identity"] = protocol["checkpoints"][row["checkpoint"]]
                row["has_answer"] = bool(row.pop("answer", "").strip())
                row["grade"].pop("rationale", None)
            arms.append(arm)
    return arms
