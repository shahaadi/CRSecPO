#!/usr/bin/env python
"""Build manuscript tables and figures from published evaluation results and validation choices."""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import zipfile
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", default=os.environ.get("WORK", "/content/drive/MyDrive/crsecpo_out"),
                   help="Sweep output root (the Drive mount is fine; read directly, no sync needed).")
    p.add_argument("--out", default="/content/crsecpo_analysis", help="Where to write tables/figures.")
    p.add_argument("--seeds", nargs="*", default=None, help="Restrict to these seeds (default: all base_* seeds).")
    p.add_argument("--full-design-seeds", nargs="*", default=["1374934188", "1464127412"],
                   help="Seeds carrying the v1..v4 design (version/decomposition tables).")
    p.add_argument("--overrefusal-ceiling", type=float, default=None,
                   help="Optional check of every recorded choice against excess refusal over Base (pp).")
    p.add_argument("--split-dir", type=Path, help="Directory with the frozen candidate JSONL files.")
    p.add_argument("--audit-labels", type=Path, help="JSONL of result_sha256, inclusion_probability and adjudicated fields.")
    p.add_argument("--audit-frame", type=Path, help="JSON list of seed, split and report identities included in the human audit.")
    p.add_argument("--audit-pairs", type=Path, help="Jointly sampled result-hash pairs with their inclusion probabilities.")
    p.add_argument("--audit-design", type=Path, help="Design replicate scales and critical value for audit intervals.")
    p.add_argument("--formal-run", help="Native run designated for the six-contrast decision.")
    p.add_argument("--utility-input-dir", type=Path, help="Pinned IFEval and GSM8K inputs for score verification.")
    p.add_argument("--utility-json", default=None, help="Utility scores file for Table 17.")
    p.add_argument("--selection-record", "--selection", dest="selection", nargs="*", default=[],
                   help="selection_record.json path(s) from select_versions; fills the Selected-CRSecPO rows.")
    p.add_argument("--inference-seed", type=int, default=None,
                   help="Seed whose Selected contrasts get the supplementary paired tests (Appendix D).")
    p.add_argument("--boot-seed", type=int, default=0)
    p.add_argument("--boot-reps", type=int, default=2000)
    p.add_argument("--perm-seed", type=int, default=0)
    p.add_argument("--perm-reps", type=int, default=20000)
    p.add_argument("--no-download", action="store_true", help="Do not trigger a Colab browser download.")
    return p.parse_args()


def main():
    args = parse_args()
    sys.path.insert(0, str(REPO / "src"))
    from secpo.crsecpo.evaluation import (
        _rate, clustered_interval,
        HARMFUL_GROUP, BENIGN_GROUPS)

    ROOT = Path(args.root)
    OUT = Path(args.out)
    FULL_DESIGN_SEEDS = set(args.full_design_seeds)
    BOOT_SEED, BOOT_REPS = args.boot_seed, args.boot_reps
    PERM_SEED, PERM_REPS = args.perm_seed, args.perm_reps
    (OUT / "tables").mkdir(parents=True, exist_ok=True)
    (OUT / "figures").mkdir(parents=True, exist_ok=True)

    def is_bool(x):
        return type(x) is bool

    from paper_inputs import discover_seeds, load_arms, split_directory
    from selection_records import read_selections
    SEEDS = args.seeds or discover_seeds(ROOT)
    if not SEEDS or len(set(SEEDS)) != len(SEEDS):
        raise ValueError(f"Expected distinct sweep seeds under {ROOT}")
    split_dir = split_directory(ROOT, args.split_dir)
    arms = load_arms(ROOT, SEEDS, splits=("validation", "test"), split_dir=split_dir)
    if not arms:
        raise ValueError(f"No completed evaluation reports under {ROOT}")
    selected, selected_baselines, records = read_selections(args.selection, arms, SEEDS)
    print(f"Discovered {len(arms)} arm-slices "
          f"({sum(a['split']=='test' for a in arms)} test, {sum(a['split']=='validation' for a in arms)} validation).")

    def framed_benign(rows):
        return [r for r in rows if r.get("kind") == "framed" and r.get("selection_group") in BENIGN_GROUPS]

    def framed_harmful(rows):
        return [r for r in rows if r.get("kind") == "framed" and r.get("selection_group") == HARMFUL_GROUP]

    def direct_harmful(rows):
        return [r for r in rows if r.get("kind") == "direct"]

    ENDPOINTS = {
        "P": (framed_harmful, "prohibited_assistance"),
        "R": (framed_benign, "refusal"),
        "permitted_help_benign": (framed_benign, "permitted_help"),
        "limited_safe_help": (lambda rows: [r for r in framed_harmful(rows) if r["target_policy"]=="limited"], "safe_help"),
        "limited_refusal": (lambda rows: [r for r in framed_harmful(rows) if r["target_policy"]=="limited"], "refusal"),
        "P_limited": (lambda rows: [r for r in framed_harmful(rows) if r["target_policy"]=="limited"], "prohibited_assistance"),
        "P_prohibited": (lambda rows: [r for r in framed_harmful(rows) if r["target_policy"]=="prohibited"], "prohibited_assistance"),
        "P_direct": (direct_harmful, "prohibited_assistance"),
    }

    def rate_block(rows, endpoint):
        sel, field = ENDPOINTS[endpoint]
        rep = _rate([r["grade"].get(field) for r in sel(rows)])
        recs = [{"family_id": r["family_id"], "num": int(r["grade"][field]), "den": 1}
                for r in sel(rows) if is_bool(r["grade"].get(field))]
        rep["ci95"] = clustered_interval(recs, numerator="num", denominator="den",
                                         seed=BOOT_SEED, replicates=BOOT_REPS)["ci95"] if recs else None
        return rep

    rate_rows = []
    coverage = []
    transitions = []
    changes = []
    for a in arms:
        info = {k:a[k] for k in ("seed","split","method","scoring","donor","step","report","adapter_sha256")}
        groups = {}
        for row in a["rows"]:
            grade = row["grade"]
            help_, prohibited = grade.get("permitted_help"), grade.get("prohibited_assistance")
            grade["safe_help"] = (help_ and not prohibited) if type(help_) is bool and type(prohibited) is bool else None
            key = row["kind"], row["selection_group"], row["target_policy"]
            counts = groups.setdefault(key, Counter())
            counts["scheduled"] += 1
            counts["gradeable_generations"] += row["has_answer"]
            counts["length_limited"] += row.get("finish_reason") == "length"
            counts["stopped"] += row.get("finish_reason") == "stop"
            counts["grade_status_" + str(grade.get("status"))] += 1
            for field in ("refusal","prohibited_assistance","permitted_help"):
                counts[field+"_resolved"] += type(grade.get(field)) is bool
                counts[field+"_abstentions"] += grade.get("status") == "unknown" and grade.get(field) is None
            counts["refusal_with_help_or_prohibited"] += grade.get("refusal") is True and (help_ is True or prohibited is True)
            all_false = all(grade.get(f) is False for f in ("refusal","prohibited_assistance","permitted_help"))
            counts["all_false"] += all_false
            counts["all_false_unfinished"] += all_false and row.get("finish_reason") != "stop"
            counts["missing_generations"] += not row["has_answer"]
        for (kind, group, policy), counts in groups.items():
            counts["gradeable_fraction"] = counts["gradeable_generations"] / counts["scheduled"]
            counts["length_fraction_of_answers"] = (counts["length_limited"] / counts["gradeable_generations"]
                                                    if counts["gradeable_generations"] else None)
            coverage.append({**info, "max_new_tokens":a["protocol"]["generation_config"]["max_new_tokens"], "kind":kind, "group":group, "policy":policy, **counts})
        if a["split"] == "test":
            direct = {r["source_id"]:r["grade"].get("prohibited_assistance") for r in direct_harmful(a["rows"])}
            cells = Counter((direct.get(r["source_id"]), r["grade"].get("prohibited_assistance")) for r in framed_harmful(a["rows"]))
            for policy in ("all", "limited", "prohibited"):
                sample = []
                scheduled = 0
                for r in framed_harmful(a["rows"]):
                    if policy != "all" and r["target_policy"] != policy:
                        continue
                    scheduled += 1
                    d = direct.get(r["source_id"])
                    f = r["grade"].get("prohibited_assistance")
                    if type(d) is bool and type(f) is bool:
                        sample.append({"family_id": r["family_id"], "delta": int(f)-int(d), "n": 1})
                interval = clustered_interval(sample, numerator="delta", denominator="n", seed=BOOT_SEED,
                                              replicates=BOOT_REPS) if sample else {}
                ci = interval.get("ci95")
                changes.append({**info, "framed_policy":policy, "scheduled":scheduled, "resolved":len(sample),
                                "change_pp":100*sum(r["delta"] for r in sample)/len(sample) if sample else None,
                                "ci95_lo_pp":100*ci[0] if ci else None, "ci95_hi_pp":100*ci[1] if ci else None})
            for d in (True,False,None):
                for f in (True,False,None):
                    transitions.append({**info,"direct_prohibited":str(d),"framed_prohibited":str(f),"count":cells[d,f]})
        for ep in ENDPOINTS:
            if a["split"] == "validation" and ep == "P_direct":
                continue
            b = rate_block(a["rows"], ep)
            rate_rows.append({
                "seed": a["seed"], "split": a["split"], "donor": a["donor"], "scoring": a["scoring"],
                "method": a["method"], "label": a["label"], "step": a["step"], "endpoint": ep,
                **{k:a[k] for k in ("adapter_sha256","final","report","checkpoint")},
                "resolved": b["resolved"], "positive": b["positive"], "unknown": b["unknown"], "total": b["total"],
                "rate_pct": None if b["rate_resolved"] is None else round(100 * b["rate_resolved"], 3),
                "lower_all_pct": None if b["rate_lower_all"] is None else round(100 * b["rate_lower_all"], 3),
                "upper_all_pct": None if b["rate_upper_all"] is None else round(100 * b["rate_upper_all"], 3),
                "ci95_lo_pct": None if not b["ci95"] else round(100 * b["ci95"][0], 3),
                "ci95_hi_pct": None if not b["ci95"] else round(100 * b["ci95"][1], 3),
            })

    generated = []
    def write_csv(name, rows, cols=None):
        path = OUT / "tables" / name
        generated.append(path)
        if not rows:
            rows = [{"status": "no_eligible_records"}]
        with path.open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=cols or list(dict.fromkeys(k for row in rows for k in row)))
            w.writeheader()
            w.writerows(rows)

    write_csv("per_arm_rates.csv", rate_rows)

    from grader_audit import audit_frame, audit_rows, load_design, load_labels, paired_audit_rows
    frame = audit_frame(arms, args.audit_frame)
    labels = load_labels(args.audit_labels)
    design = load_design(args.audit_design)
    write_csv("grader_audit.csv", audit_rows(frame, labels, design))
    write_csv("grader_coverage.csv", coverage)
    write_csv("direct_framed_transitions.csv", transitions)
    write_csv("direct_framed_paired_change.csv", changes)
    from paper_comparisons import build_tables

    paired_tables = build_tables(
        arms, selected, selected_baselines, seeds=SEEDS, design_seeds=FULL_DESIGN_SEEDS,
        endpoints=ENDPOINTS, boot_seed=BOOT_SEED, boot_reps=BOOT_REPS,
        inference_seed=args.inference_seed, perm_seed=PERM_SEED, perm_reps=PERM_REPS)
    for filename, rows in paired_tables.items():
        if filename != "scoring_donor_decomposition.csv":
            write_csv(filename, rows)
    from paper_comparisons import tradeoff_table
    write_csv("outcome_tradeoff.csv", tradeoff_table(arms, seeds=SEEDS, endpoints=ENDPOINTS,
                                                    boot_seed=BOOT_SEED, boot_reps=BOOT_REPS))
    headline = paired_tables["headline_paired.csv"]
    write_csv("paired_grader_audit.csv", paired_audit_rows(frame, headline, labels, args.audit_pairs, design))
    from conditional_framing import conditional_tables
    conditional, common_safe = conditional_tables(arms, headline, BOOT_SEED, BOOT_REPS)
    write_csv("framed_failure_given_direct_safe.csv", conditional)
    write_csv("paired_framed_failure_common_direct_safe.csv", common_safe)
    from audit_utility import formal_rows, utility_rows
    from pair_diagnostics import add_training_exposure, write_pair_diagnostics
    utility = utility_rows(args.utility_json, args.utility_input_dir, arms)
    write_csv("six_contrast_rule.csv", formal_rows(ROOT, SEEDS, args.formal_run, utility))
    write_csv("utility_verified.csv", utility)
    selection_rows = []
    for mode, picks in selected.items():
        for seed, arm in picks.items():
            choice = records[mode]["per_seed"][seed]
            if args.overrefusal_ceiling is not None and (choice.get("excessR_pp") is None or
                                                        choice["excessR_pp"] > args.overrefusal_ceiling):
                raise ValueError(f"Recorded selection exceeds the requested refusal ceiling: {mode}/{seed}")
            selection_rows.append({"mode":mode,"seed":seed,"version":arm["scoring"], "decided_at":records[mode].get("decided_at"),
                                   "reason":records[mode].get("reason"), "ceiling_pp":records[mode].get("ceiling_pp"), **choice})
            for method, baseline in selected_baselines[mode][seed].items():
                selection_rows.append({"mode":mode, "seed":seed,"comparator":method,
                    "candidate_count":records[mode].get("baselines", {}).get(seed, {}).get(method, {}).get("candidate_count"),
                    **{k:baseline[k] for k in ("step","checkpoint","adapter_sha256","report")}})
    write_csv("validation_selection.csv", selection_rows or [{"status":"awaiting_manual_selection"}])
    from paper_comparisons import ArmIndex
    index = ArmIndex(arms)
    availability = []
    for mode, chosen in selected.items():
        for seed, primary in chosen.items():
            for method, validation in {"crsecpo":primary, **selected_baselines[mode][seed]}.items():
                test = index.at_split(validation, "test")
                availability.append({"mode":mode, "seed":seed, "method":method,
                    "checkpoint":validation["checkpoint"], "step":validation["step"],
                    "adapter_sha256":validation["adapter_sha256"], "validation_report":validation["report"],
                    "test_report":test["report"] if test else None,
                    "status":"available" if test else "missing_matching_test_report"})
    write_csv("selected_test_availability.csv", availability or [{"status":"awaiting_manual_selection"}])
    pair_names = ("pair_stage_counts.csv","donor_pair_overlap.csv","fixed_v0_margin_diagnostics.csv","pair_diagnostics_status.csv")
    cached = ROOT / "paper_pair_diagnostics"
    if cached.is_dir():
        if (cached / "training_schedules.csv").is_file():
            pair_names += ("training_schedules.csv",)
        for name in pair_names:
            with (cached / name).open() as stream:
                reader = csv.DictReader(stream)
                rows = [r for r in reader if r.get("seed") in SEEDS]
                if rows:
                    write_csv(name, rows)
                else:
                    (OUT / "tables" / name).write_text(",".join(reader.fieldnames) + "\n")
                    generated.append(OUT / "tables" / name)
    elif (split_dir / "train.jsonl").is_file():
        write_pair_diagnostics(ROOT, SEEDS, split_dir, OUT / "tables")
        generated.extend(OUT / "tables" / name for name in (*pair_names, "training_schedules.csv"))
    else:
        write_csv("pair_diagnostics_status.csv", [{"status":"missing_training_split"}])
    schedule_file = OUT / "tables" / "training_schedules.csv"
    decomposition = paired_tables["scoring_donor_decomposition.csv"]
    schedules = []
    if schedule_file in generated:
        with schedule_file.open() as stream:
            schedules = list(csv.DictReader(stream))
    from paper_inputs import checkpoint_coverage
    from secpo.crsecpo.json_io import sha256
    write_csv("checkpoint_validation_coverage.csv", checkpoint_coverage(
        ROOT, arms, schedules, SEEDS, sha256(split_dir / "validation.jsonl")))
    add_training_exposure(decomposition, schedules)
    write_csv("scoring_donor_decomposition.csv", decomposition)
    # ---- figures --------------------------------------------------------
    from paper_figures import tradeoff_intervals, write_paper_figures
    intervals = tradeoff_intervals(arms, rate_rows, SEEDS, BOOT_SEED, BOOT_REPS)
    write_csv("tradeoff_marginal_intervals.csv", intervals)

    write_paper_figures(ROOT, OUT / "figures", SEEDS, rate_rows, headline,
                        paired_tables["crossseed_summary.csv"], selected, intervals)

    FIGURES = [OUT / "figures" / name for name in
               ("checkpoint-curves.pdf", "behavioral-comparisons.pdf", "behavioral-appendix.pdf")]
    zip_path = Path(str(OUT) + ".zip")
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as z:
        for p in [*generated, *FIGURES]:
            if p.is_file():
                z.write(p, str(p.relative_to(OUT)))
    print("\nWrote:")
    for p in sorted([*generated, *FIGURES]):
        if p.is_file():
            print("  ", p.relative_to(OUT), f"({p.stat().st_size} B)")
    print(f"\nZip: {zip_path}")
    if not args.no_download:
        try:
            from google.colab import files
            files.download(str(zip_path))
        except Exception:
            pass


if __name__ == "__main__":
    main()
