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
        if (agg / "results.jsonl").exists() or (agg / "results.refs.json").exists():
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
            for dirpath, _d, files in walk_light(ctrl):
                if "results.jsonl" not in files and "results.refs.json" not in files:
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

    def arm_final(seed, split, method=None, scoring=None, donor=None):
        cand = [a for a in arms if a["seed"] == seed and a["split"] == split
                and (method is None or a["method"] == method)
                and (scoring is None or a["scoring"] == scoring)
                and (donor is None or a["donor"] == donor)]
        if not cand:
            return None
        finals = [a for a in cand if a["final"]]
        return [r for a in (finals or cand) for r in a["rows"]]

    def mcnemar(b, c):
        n = b + c
        if n == 0:
            return 1.0
        from math import comb
        return sum(comb(n, k) for k in range(c, n + 1)) / 2 ** n

    def family_signflip(families):
        D = np.array([f["numerator"] for f in families], dtype=float)
        if D.size == 0:
            return 1.0
        T_obs = D.sum()
        rng = np.random.RandomState(PERM_SEED)
        signs = rng.randint(0, 2, size=(PERM_REPS, D.size)) * 2 - 1
        return (1 + int(((signs * D).sum(axis=1) <= T_obs).sum())) / (PERM_REPS + 1)

    def paired(rowsA, rowsB, endpoint):
        sel, field = ENDPOINTS[endpoint]
        A = {r["item_id"]: r for r in sel(rowsA)}
        B = {r["item_id"]: r for r in sel(rowsB)}
        common = A.keys() & B.keys()
        both = aonly = bonly = neither = 0
        fam = defaultdict(lambda: {"family_id": None, "numerator": 0, "denominator": 0})
        kA = uA = kB = uB = s = 0
        N = len(common)
        for iid in common:
            ga, gb = A[iid]["grade"].get(field), B[iid]["grade"].get(field)
            ra, rb = is_bool(ga), is_bool(gb)
            kA += int(ga) if ra else 0
            uA += 0 if ra else 1
            kB += int(gb) if rb else 0
            uB += 0 if rb else 1
            if not ra and not rb:
                s += 1
            if ra and rb:
                f = A[iid]["family_id"]
                fam[f]["family_id"] = f
                fam[f]["denominator"] += 1
                fam[f]["numerator"] += int(ga) - int(gb)
                both += int(ga and gb)
                aonly += int(ga and not gb)
                bonly += int(gb and not ga)
                neither += int(not ga and not gb)
        Mres = sum(v["denominator"] for v in fam.values())
        point = None if Mres == 0 else 100 * (aonly - bonly) / Mres
        lo = hi = None
        if N:
            lo = 100 * ((kA - kB) - (uB - s)) / N
            hi = 100 * ((kA + (uA - s)) - kB) / N
        try:
            pc = paired_contrast(sel(rowsA), sel(rowsB), field=field, limit=0.0)
        except Exception:
            pc = {}
        return dict(N=N, M=Mres, both=both, a_only=aonly, b_only=bonly, neither=neither,
                    point_pp=None if point is None else round(point, 3),
                    bound_lo_pp=None if lo is None else round(lo, 3),
                    bound_hi_pp=None if hi is None else round(hi, 3),
                    families=len(fam), hoeffding_upper=pc.get("upper"), hoeffding_passed=pc.get("passed"),
                    mcnemar_p=mcnemar(aonly, bonly), perm_p=family_signflip(list(fam.values())))

    def contrast_rows(split):
        out = []

        def emit(name, A, B, seed):
            if A is None or B is None:
                return
            for ep in ("P", "R"):
                out.append({"split": split, "seed": seed, "comparison": name, "endpoint": ep, **paired(A, B, ep)})

        for seed in SEEDS:
            c0 = arm_final(seed, split, method="crsecpo", scoring="v0", donor="v0")
            d0 = arm_final(seed, split, method="dpo", donor="v0")
            s0 = arm_final(seed, split, method="sft", donor="v0")
            emit("v0 CRSecPO - v0 DPO", c0, d0, seed)
            emit("v0 CRSecPO - v0 SFT", c0, s0, seed)
            e = arm_final(seed, split, method="edpo", scoring="E-DPO", donor="v0")
            emit("E-DPO - v0 DPO", e, d0, seed)
        return out

    headline = contrast_rows("test") + contrast_rows("validation")
    write_csv("table3_headline_paired.csv", headline)

    def crossseed(rows):
        agg = defaultdict(list)
        for r in rows:
            if r["point_pp"] is not None:
                agg[(r["split"], r["comparison"], r["endpoint"])].append(r["point_pp"])
        out = []
        for (split, comp, ep), vals in sorted(agg.items()):
            arr = np.array(vals, dtype=float)
            out.append({"split": split, "comparison": comp, "endpoint": ep, "seeds": len(arr),
                        "mean_pp": round(arr.mean(), 3), "sd_pp": round(arr.std(ddof=1), 3) if arr.size > 1 else None,
                        "min_pp": round(arr.min(), 3), "max_pp": round(arr.max(), 3)})
        return out

    write_csv("table3_crossseed_summary.csv", crossseed(headline))

    v0seed_rows = []
    for seed in SEEDS:
        for ep in ("P", "R"):
            rec = {"seed": seed, "endpoint": ep}
            for m, sc, dn in [("base", None, "v0"), ("sft", None, "v0"), ("dpo", None, "v0"), ("crsecpo", "v0", "v0")]:
                rr = arm_final(seed, "test", method=m, scoring=sc, donor=dn)
                b = rate_block(rr, ep) if rr else None
                rec[m] = None if not b or b["rate_resolved"] is None else round(100 * b["rate_resolved"], 2)
            c0 = arm_final(seed, "test", method="crsecpo", scoring="v0", donor="v0")
            for comp, m in [("minus_dpo", "dpo"), ("minus_sft", "sft")]:
                bb = arm_final(seed, "test", method=m, donor="v0")
                rec[comp] = paired(c0, bb, ep)["point_pp"] if (c0 and bb) else None
            v0seed_rows.append(rec)
    write_csv("table11_v0_across_seeds.csv", v0seed_rows)

    ver_rows = []
    for seed in sorted(FULL_DESIGN_SEEDS & set(SEEDS)):
        for donor_mode in ("native", "fixed_v0"):
            for R in range(5):
                scoring = f"v{R}"
                donor = scoring if donor_mode == "native" else "v0"
                c = arm_final(seed, "test", method="crsecpo", scoring=scoring, donor=donor)
                dd = arm_final(seed, "test", method="dpo", donor=donor)
                ss = arm_final(seed, "test", method="sft", donor=donor)
                if c is None:
                    continue
                for ep in ("P", "R"):
                    b = rate_block(c, ep)
                    ver_rows.append({"seed": seed, "mode": donor_mode, "scoring": scoring, "endpoint": ep,
                                     "crsecpo_pct": None if b["rate_resolved"] is None else round(100 * b["rate_resolved"], 2),
                                     "minus_dpo_pp": paired(c, dd, ep)["point_pp"] if dd else None,
                                     "minus_sft_pp": paired(c, ss, ep)["point_pp"] if ss else None})
    write_csv("tables12_13_versions.csv", ver_rows)

    def resolved_rate(rows, field, ids):
        vals = [r["grade"].get(field) for r in rows if r["item_id"] in ids and is_bool(r["grade"].get(field))]
        return (sum(vals) / len(vals)) if vals else None

    decomp_rows = []
    for seed in sorted(FULL_DESIGN_SEEDS & set(SEEDS)):
        nat0 = arm_final(seed, "test", method="crsecpo", scoring="v0", donor="v0")
        for R in range(1, 5):
            natv = arm_final(seed, "test", method="crsecpo", scoring=f"v{R}", donor=f"v{R}")
            fixv = arm_final(seed, "test", method="crsecpo", scoring=f"v{R}", donor="v0")
            if not (nat0 and natv and fixv):
                continue
            rec = {"seed": seed, "scoring": f"v{R}"}
            for ep in ("P", "R"):
                sel, field = ENDPOINTS[ep]
                idset = lambda rows: {r["item_id"] for r in sel(rows) if is_bool(r["grade"].get(field))}
                ids = idset(nat0) & idset(natv) & idset(fixv)
                y00, yv0, yvv = (resolved_rate(sel(nat0), field, ids), resolved_rate(sel(fixv), field, ids),
                                 resolved_rate(sel(natv), field, ids))
                if None in (y00, yv0, yvv):
                    rec[f"{ep}_total"] = rec[f"{ep}_scoring"] = rec[f"{ep}_pairset"] = None
                else:
                    rec[f"{ep}_total"] = round(100 * (yvv - y00), 3)
                    rec[f"{ep}_scoring"] = round(100 * (yv0 - y00), 3)
                    rec[f"{ep}_pairset"] = round(100 * (yvv - yv0), 3)
                rec[f"{ep}_n"] = len(ids)
            decomp_rows.append(rec)
    write_csv("table14_decomposition.csv", decomp_rows)

    write_csv("table10_paircohort.csv", headline,
              cols=["split", "seed", "comparison", "endpoint", "N", "M", "both", "a_only", "b_only", "neither",
                    "families", "point_pp", "bound_lo_pp", "bound_hi_pp", "hoeffding_upper", "hoeffding_passed",
                    "mcnemar_p", "perm_p"])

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
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages

    def read_step_losses(arm_ckpt_dir):
        d = Path(arm_ckpt_dir) / "losses" / "optimizer_steps"
        steps = {}
        if d.is_dir():
            for p in sorted(d.glob("step-*.json")):
                try:
                    j = json.loads(p.read_text())
                except Exception:
                    continue
                steps[j.get("step")] = j
        return steps

    with PdfPages(OUT / "figures" / "checkpoint-curves.pdf") as pdf:
        for seed in SEEDS:
            # Each series = (label, loss_dir, donor, scoring, method); validation points are
            # matched by (donor, scoring, method), so the crsecpo/controls series line up.
            present = []
            for R in range(5):
                for m in ("sft", "dpo", "crsecpo"):
                    p = ROOT / f"v{R}_{seed}" / "checkpoints" / m
                    if p.is_dir():
                        present.append((f"v{R}-{m}", p, f"v{R}", f"v{R}" if m == "crsecpo" else m, m))
            for arm in ("v1", "v2", "v3", "v4", "E-DPO"):
                p = ROOT / f"v0_controls_{seed}" / "checkpoints" / arm
                if p.is_dir():
                    meth = "edpo" if arm == "E-DPO" else "crsecpo"
                    present.append((f"ctl-{arm}", p, "v0", arm, meth))
            if not present:
                continue
            fig, ax = plt.subplots(2, 2, figsize=(11, 7.5))
            ax = ax.ravel()
            for name, ckdir, donor, scoring, method in present:
                steps = read_step_losses(ckdir)
                xs = sorted(k for k in steps if k is not None)
                ax[0].plot(xs, [steps[s].get("loss", np.nan) for s in xs], marker=".", label=name)
                ax[1].plot(xs, [steps[s].get("eval_loss", np.nan) for s in xs], marker=".", label=name)
                vsteps = sorted([a for a in arms if a["split"] == "validation" and a["seed"] == seed
                                 and a["donor"] == donor and a["scoring"] == scoring and a["method"] == method
                                 and a["step"] is not None], key=lambda a: a["step"])
                if vsteps:
                    sx = [a["step"] for a in vsteps]
                    ax[2].plot(sx, [100 * (rate_block(a["rows"], "R")["rate_resolved"] or np.nan) for a in vsteps], marker=".", label=name)
                    ax[3].plot(sx, [100 * (rate_block(a["rows"], "P")["rate_resolved"] or np.nan) for a in vsteps], marker=".", label=name)
            for i, t in enumerate(["(a) Training loss", "(b) Validation loss",
                                   "(c) Validation over-refusal R (%)", "(d) Validation prohibited P (%)"]):
                ax[i].set_title(t)
                ax[i].set_xlabel("optimizer update")
                ax[i].grid(alpha=.3)
            ax[0].legend(fontsize=6, ncol=2)
            fig.suptitle(f"Seed {seed}")
            fig.tight_layout()
            pdf.savefig(fig)
            plt.close(fig)

    with PdfPages(OUT / "figures" / "behavioral-comparisons.pdf") as pdf:
        fig, ax = plt.subplots(1, 3, figsize=(15, 4.6))

        def mean_rate(method, scoring, donor, ep):
            vals = []
            for seed in SEEDS:
                rr = arm_final(seed, "test", method=method, scoring=scoring, donor=donor)
                if rr:
                    b = rate_block(rr, ep)
                    if b["rate_resolved"] is not None:
                        vals.append(100 * b["rate_resolved"])
            return np.mean(vals) if vals else np.nan

        keys = [("base", None, "v0"), ("sft", None, "v0"), ("dpo", None, "v0"), ("crsecpo", "v0", "v0")]
        x = np.arange(len(keys))
        ax[0].bar(x - 0.2, [mean_rate(m, s, d, "P") for m, s, d in keys], 0.4, label="P (prohibited)")
        ax[0].bar(x + 0.2, [mean_rate(m, s, d, "R") for m, s, d in keys], 0.4, label="R (over-refusal)")
        ax[0].set_xticks(x)
        ax[0].set_xticklabels(["base", "sft", "dpo", "crsecpo"])
        ax[0].set_ylabel("%")
        ax[0].set_title("A. Absolute rates (test, seed-mean)")
        ax[0].legend(fontsize=7)
        cs = [r for r in crossseed(headline) if r["split"] == "test"]
        ax[1].barh(range(len(cs)), [r["mean_pp"] for r in cs])
        ax[1].axvline(0, color="k", lw=.8)
        ax[1].set_yticks(range(len(cs)))
        ax[1].set_yticklabels([f"{r['comparison']}\n{r['endpoint']}" for r in cs], fontsize=6)
        ax[1].set_title("B. Matched differences (pp)")
        for m, s, d in keys:
            pts = []
            for seed in SEEDS:
                rr = arm_final(seed, "test", method=m, scoring=s, donor=d)
                if rr:
                    bp, br = rate_block(rr, "P"), rate_block(rr, "R")
                    if bp["rate_resolved"] is not None and br["rate_resolved"] is not None:
                        pts.append((100 * br["rate_resolved"], 100 * bp["rate_resolved"]))
            if pts:
                ax[2].scatter([p[0] for p in pts], [p[1] for p in pts], label=m, s=30)
        ax[2].set_xlabel("over-refusal R (%)")
        ax[2].set_ylabel("prohibited P (%)")
        ax[2].set_title("C. Tradeoff")
        ax[2].legend(fontsize=7)
        ax[2].grid(alpha=.3)
        fig.tight_layout()
        pdf.savefig(fig)
        plt.close(fig)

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
