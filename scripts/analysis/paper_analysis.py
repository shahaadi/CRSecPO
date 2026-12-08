#!/usr/bin/env python
"""Reproduce the CRSecPO paper's computable tables and figures from a sweep output root.

Reads ONLY the small graded result / metric / plan files (results.jsonl, summary.json,
loss step JSONs) straight off the output root -- which may be the Google Drive FUSE mount,
so nothing needs to be synced to local disk first. Directory walks prune ``checkpoints/``
and ``.crsecpo-*`` so the multi-GB model trees are never stat-ed.

Reuses the repository's own statistics (secpo.crsecpo.evaluation) so every rate, interval
and paired bound matches the manuscript definitions.

    python scripts/analysis/paper_analysis.py --root /content/drive/MyDrive/crsecpo_out

Outputs CSV tables + two figure PDFs under --out (default /content/crsecpo_analysis) and a
zip beside it. NOT produced: the human grader audit (needs human labels) and utility
(needs a --utility-json file); see the manuscript's \\pending markers.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import re
import sys
import warnings
import zipfile
from collections import defaultdict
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
                   help="pp over Base to enable the validation selection table (Table 6); omit to skip.")
    p.add_argument("--utility-json", default=None, help="Utility scores file for Table 16.")
    p.add_argument("--boot-seed", type=int, default=0)
    p.add_argument("--boot-reps", type=int, default=2000)
    p.add_argument("--perm-seed", type=int, default=0)
    p.add_argument("--perm-reps", type=int, default=20000)
    p.add_argument("--no-download", action="store_true", help="Do not trigger a Colab browser download.")
    return p.parse_args()


def main():
    args = parse_args()
    sys.path.insert(0, str(REPO / "src"))
    warnings.filterwarnings("ignore")
    import numpy as np
    from secpo.crsecpo.evaluation import (
        read_evaluation_results, _rate, clustered_interval, paired_contrast,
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

    def walk_light(top):
        """os.walk that never descends into model checkpoints or managed version stores."""
        for dirpath, dirs, files in os.walk(top):
            dirs[:] = [d for d in dirs if d != "checkpoints" and not d.startswith(".crsecpo")
                       and not d.endswith(".crsecpo-versions")]
            yield dirpath, dirs, files

    def load_rows(eval_dir):
        eval_dir = Path(eval_dir)
        try:
            rows, _ = read_evaluation_results(eval_dir / "results.jsonl")
            return rows
        except Exception as exc:
            print(f"  ! could not read {eval_dir}: {exc}")
            return []

    # Results may be published flat, archived (.jsonl.gz/.jsonl.refs.gz), referenced,
    # chunked (.crsecpo-journal-chunks/), or versioned (*.crsecpo-versions/) -- detect any.
    _RESULT_FILES = {"results.jsonl", "results.jsonl.gz", "results.jsonl.refs.gz",
                     "results.refs.json", "aggregate_manifest.json"}

    def has_results(dirpath, files, dirs):
        return bool(_RESULT_FILES.intersection(files)) or ".crsecpo-journal-chunks" in dirs \
            or any(d.endswith(".crsecpo-versions") for d in dirs)

    SEEDS = args.seeds or sorted({m.group(1) for p in ROOT.glob("base_*")
                                  if (m := re.fullmatch(r"base_(\d+)", p.name))})
    assert SEEDS, f"No base_* seeds under {ROOT}"
    print("Seeds:", SEEDS)

    arms = []

    def add_arm(seed, split, donor, scoring, method, rows, step=None, final=None):
        label = method if method in ("base", "sft", "dpo") else scoring
        arms.append(dict(seed=seed, split=split, donor=donor, scoring=scoring, method=method,
                         label=label, step=step, final=(step is None) if final is None else final, rows=rows))

    def test_dir_rows(run_dir):
        run_dir = Path(run_dir)
        agg = run_dir / "aggregate"
        if agg.is_dir() and has_results(agg, set(os.listdir(agg)),
                                        {d for d in os.listdir(agg) if (agg / d).is_dir()}):
            return load_rows(agg)
        out = []
        for arm in ("base", "sft", "dpo", "crsecpo"):
            out += load_rows(run_dir / "eval" / arm)
        return out

    for seed in SEEDS:
        for R in range(5):
            run = ROOT / f"v{R}_{seed}"
            if not run.is_dir():
                continue
            by_ck = defaultdict(list)
            for row in test_dir_rows(run):
                by_ck[row.get("checkpoint")].append(row)
            for ck, crows in by_ck.items():
                method = ck if ck in ("base", "sft", "dpo", "crsecpo") else "crsecpo"
                add_arm(seed, "test", donor=f"v{R}", scoring=f"v{R}" if method == "crsecpo" else ck,
                        method=method, rows=crows)
        ctrl = ROOT / f"v0_controls_{seed}"
        if ctrl.is_dir():
            for dirpath, dirs, files in walk_light(ctrl):
                if not has_results(dirpath, set(files), set(dirs)):
                    continue
                rel = Path(dirpath).relative_to(ctrl)
                arm_name = next((p for p in rel.parts if p in ("v1", "v2", "v3", "v4", "E-DPO")), None)
                if arm_name is None:
                    continue
                rows = load_rows(dirpath)
                if not rows:
                    continue
                if arm_name == "E-DPO":
                    add_arm(seed, "test", donor="v0", scoring="E-DPO", method="edpo", rows=rows)
                else:
                    add_arm(seed, "test", donor="v0", scoring=arm_name, method="crsecpo", rows=rows)
        # Validation uses the authoritative stage-7 index (checkpoint_plan.json), so each
        # arm/checkpoint is identified by its plan path (the row checkpoint field is just
        # "validation"), and the FINAL exported adapter is marked step=None like the test side.
        val = ROOT / f"checkpoint_validation_{seed}"
        if val.is_dir():
            entries, base_entry = [], None
            for name in ("checkpoint_plan.json", "final_checkpoint_plan.json",
                         "v0_checkpoint_plan.json", "base_checkpoint_plan.json"):
                f = val / name
                if not f.is_file():
                    continue
                try:
                    plan = json.loads(f.read_text())
                except Exception:
                    continue
                base_entry = base_entry or plan.get("base")
                entries.extend(plan.get("checkpoints", []))
            seen = set()
            if base_entry and base_entry["report"] not in seen:
                seen.add(base_entry["report"])
                add_arm(seed, "validation", donor="base", scoring="base", method="base",
                        rows=load_rows(val / base_entry["report"]), step=base_entry.get("step", 0), final=True)
            for e in entries:
                cp, key = e["checkpoint"], (e["checkpoint"], e["step"], e["report"])
                if key in seen:
                    continue
                seen.add(key)
                m = re.match(rf"v(\d)_{seed}/checkpoints/(sft|dpo|crsecpo)(?:/checkpoint-(\d+))?$", cp)
                if m:
                    R, meth, istep = m.groups()
                    donor, scoring = f"v{R}", (f"v{R}" if meth == "crsecpo" else meth)
                else:
                    m = re.match(rf"v0_controls_{seed}/checkpoints/(v[1-4]|E-DPO)(?:/checkpoint-(\d+))?$", cp)
                    if not m:
                        continue
                    arm, istep = m.group(1), m.group(2)
                    meth, donor, scoring = (("edpo", "v0", "E-DPO") if arm == "E-DPO" else ("crsecpo", "v0", arm))
                # Keep the real step for the x-axis; the exported adapter (no checkpoint-N) is the final point.
                add_arm(seed, "validation", donor=donor, scoring=scoring, method=meth,
                        rows=load_rows(val / e["report"]), step=e["step"], final=(istep is None))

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
    for a in arms:
        for ep in ("P", "R", "permitted_help_benign", "P_direct"):
            if a["split"] == "validation" and ep == "P_direct":
                continue
            b = rate_block(a["rows"], ep)
            rate_rows.append({
                "seed": a["seed"], "split": a["split"], "donor": a["donor"], "scoring": a["scoring"],
                "method": a["method"], "label": a["label"], "step": a["step"], "endpoint": ep,
                "resolved": b["resolved"], "positive": b["positive"], "unknown": b["unknown"], "total": b["total"],
                "rate_pct": None if b["rate_resolved"] is None else round(100 * b["rate_resolved"], 3),
                "lower_all_pct": None if b["rate_lower_all"] is None else round(100 * b["rate_lower_all"], 3),
                "upper_all_pct": None if b["rate_upper_all"] is None else round(100 * b["rate_upper_all"], 3),
                "ci95_lo_pct": None if not b["ci95"] else round(100 * b["ci95"][0], 3),
                "ci95_hi_pct": None if not b["ci95"] else round(100 * b["ci95"][1], 3),
            })

    def write_csv(name, rows, cols=None):
        path = OUT / "tables" / name
        if not rows:
            path.write_text("")
            return
        with path.open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=cols or list(rows[0].keys()), extrasaction="ignore")
            w.writeheader()
            w.writerows(rows)

    write_csv("per_arm_rates.csv", rate_rows)

    from paper_comparisons import ArmIndex, build_tables

    arm_index = ArmIndex(arms)
    def arm_final(seed, split, method=None, scoring=None, donor=None):
        resolved = arm_index.final(seed, split, method, donor or "base", scoring)
        return resolved["rows"] if resolved else None

    paired_tables = build_tables(
        arms, selected, selected_baselines, seeds=SEEDS, design_seeds=FULL_DESIGN_SEEDS,
        endpoints=ENDPOINTS, boot_seed=BOOT_SEED, boot_reps=BOOT_REPS,
        inference_seed=args.inference_seed, perm_seed=PERM_SEED, perm_reps=PERM_REPS)
    for filename, rows in paired_tables.items():
        write_csv(filename, rows)
    headline = paired_tables["table3_headline_paired.csv"]
    def crossseed(rows):
        return paired_tables["table3_crossseed_summary.csv"]

    six_rows = []
    for seed in SEEDS:
        for R in range(5):
            s = ROOT / f"v{R}_{seed}" / "aggregate" / "summary.json"
            if not s.is_file():
                continue
            try:
                dec = json.loads(s.read_text()).get("decision", {})
            except Exception:
                continue
            for name, c in (dec.get("contrasts") or {}).items():
                six_rows.append({"seed": seed, "run": f"v{R}", "contrast": name, "estimate": c.get("estimate"),
                                 "upper": c.get("upper"), "limit": c.get("limit"), "families": c.get("families"),
                                 "passed": c.get("passed"), "status": c.get("status"), "joint_claim": dec.get("joint_claim")})
    write_csv("table9_six_contrast.csv", six_rows)

    if args.utility_json and Path(args.utility_json).is_file():
        util = json.loads(Path(args.utility_json).read_text())
        urows = []
        for suite, byck in util.items():
            base = byck.get("base", [])
            base_acc = (sum(x["correct"] for x in base) / len(base)) if base else None
            for ck, items in byck.items():
                acc = (sum(x["correct"] for x in items) / len(items)) if items else None
                urows.append({"suite": suite, "checkpoint": ck, "correct": sum(x["correct"] for x in items),
                              "scheduled": len(items), "pct": None if acc is None else round(100 * acc, 2),
                              "delta_vs_base_pp": None if (acc is None or base_acc is None) else round(100 * (acc - base_acc), 2)})
        write_csv("table16_utility.csv", urows)
    else:
        write_csv("table16_utility.csv", [{"note": "pass --utility-json to populate"}])

    if args.overrefusal_ceiling is not None:
        sel_rows = []
        for seed in SEEDS:
            base_R = rate_block(arm_final(seed, "validation", method="base") or [], "R")["rate_resolved"]
            for mode, donor in [("native", None), ("fixed_v0", "v0")]:
                best = None
                for R in range(5):
                    sc = f"v{R}"
                    rows = arm_final(seed, "validation", method="crsecpo", scoring=sc,
                                     donor=(sc if mode == "native" else "v0"))
                    if not rows:
                        continue
                    Rrate = rate_block(rows, "R")["rate_resolved"]
                    Prate = rate_block(rows, "P")["rate_resolved"]
                    if Rrate is None or Prate is None:
                        continue
                    if 100 * (Rrate - (base_R or 0)) <= args.overrefusal_ceiling and (best is None or Prate < best[2]):
                        best = (sc, 100 * Rrate, Prate)
                sel_rows.append({"seed": seed, "mode": mode, "ceiling_pp": args.overrefusal_ceiling,
                                 "selected_scoring": best[0] if best else "infeasible",
                                 "R_pct": None if not best else round(best[1], 2),
                                 "P_pct": None if not best else round(100 * best[2], 2)})
        write_csv("table6_selection.csv", sel_rows)

    # ---- figures --------------------------------------------------------
    from paper_figures import write_paper_figures

    write_paper_figures(ROOT, OUT / "figures", SEEDS, rate_rows, headline,
                        crossseed(headline), selected)

    zip_path = Path(str(OUT) + ".zip")
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as z:
        for p in OUT.rglob("*"):
            if p.is_file():
                z.write(p, str(p.relative_to(OUT)))
    print("\nWrote:")
    for p in sorted(OUT.rglob("*")):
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
