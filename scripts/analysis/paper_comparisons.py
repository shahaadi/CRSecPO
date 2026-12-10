"""Manuscript contrasts from verified single-checkpoint report slices."""
from __future__ import annotations

from collections import defaultdict
import json

from paired_statistics import discordance_tests, evaluation_conditions, holm_four, make_pair, seed_interval, summarize_seeds


PRIMARY = ("P", "R")
C0_DPO = "v0 CRSecPO - v0 DPO"
C0_SFT = "v0 CRSecPO - v0 SFT"
SEL_DPO = "Selected CRSecPO - matched DPO"
SEL_SFT = "Selected CRSecPO - matched SFT"
E_DPO = "E-DPO - v0 DPO"
SEL_E = "Selected fixed-v0 CRSecPO - E-DPO"
NATIVE_R = "Native r - native v0"
FIXED_R = "Fixed-v0 r - native v0"


class ArmIndex:
    def __init__(self, arms):
        self.by_key = defaultdict(list)
        for arm in arms:
            if arm.get("rows"):
                key = tuple(arm[k] for k in ("seed", "split", "donor", "scoring", "method"))
                self.by_key[key].append(arm)

    def arms(self, seed, split, method, donor, scoring=None):
        return self.by_key.get((seed, split, donor, scoring or method, method), [])

    @staticmethod
    def unique(arms):
        if not arms:
            return None
        if len(arms) == 1:
            return arms[0]
        # Multiple different grades at the same weights are distinct behavioral reports.
        identities = {(a.get("report"), a.get("checkpoint"), a.get("adapter_sha256")) for a in arms}
        return arms[0] if len(identities) == 1 else None

    def final(self, seed, split, method, donor, scoring=None):
        return self.unique([a for a in self.arms(seed, split, method, donor, scoring) if a["final"]])

    def at_split(self, validation, split):
        if validation is None or split == "validation":
            return validation
        digest = validation.get("adapter_sha256")
        if not digest:
            return None
        candidates = self.arms(validation["seed"], split, validation["method"], validation["donor"], validation["scoring"])
        # Stage 7 changes the split and checkpoint label. The evaluated backbone,
        # decoder, rubric and grader must still match the validation choice.
        conditions = evaluation_conditions(validation, across_splits=True)
        matches = [a for a in candidates if a.get("adapter_sha256") == digest
                   and evaluation_conditions(a, across_splits=True) == conditions]
        by_path = [a for a in matches if a.get("checkpoint") == validation.get("checkpoint")]
        return self.unique(by_path or matches)

    def common_update(self, seed, version):
        keys = (("v0", "v0"), (version, "v0"), (version, version))
        groups = [self.arms(seed, "validation", "crsecpo", donor, sc) for sc, donor in keys]
        steps = set.intersection(*({a["step"] for a in group if type(a.get("step")) is int} for group in groups))
        if not steps:
            return [None] * 3
        step = max(steps)
        result = []
        for group in groups:
            matching = [a for a in group if a["step"] == step]
            result.append(self.unique([a for a in matching if a["final"]] or matching))
        return result


TRADEOFF_ENDPOINTS = ("P", "R", "limited_safe_help")
TRADEOFF_ARMS = ("base", "sft", "dpo", "crsecpo")


def tradeoff_table(arms, *, seeds, endpoints, boot_seed, boot_reps, split="test"):
    """Final v0 arms on every seed: each outcome's rate and CRSecPO's paired differences,
    with one synchronized source-family bootstrap across the contributing seeds."""
    from statistics import mean
    from paired_statistics import Pair
    index = ArmIndex(arms)
    chosen = {seed: dict(base=index.final(seed, split, "base", "base") or index.final(seed, split, "base", "v0"),
                         sft=index.final(seed, split, "sft", "v0"), dpo=index.final(seed, split, "dpo", "v0"),
                         crsecpo=index.final(seed, split, "crsecpo", "v0", "v0")) for seed in seeds}
    eligible = [seed for seed in seeds if all(chosen[seed].values())]
    common = dict(split=split, seeds=len(eligible), seed_ids=json.dumps(eligible))
    rows = []
    for ep in TRADEOFF_ENDPOINTS:
        select, field = endpoints[ep]
        for name in TRADEOFF_ARMS:
            series, positive, resolved, scheduled = [], 0, 0, 0
            for seed in eligible:
                sample = select(chosen[seed][name]["rows"])
                families = {r["item_id"]: r["family_id"] for r in sample}
                values = {r["item_id"]: int(r["grade"][field]) for r in sample if type(r["grade"].get(field)) is bool}
                series.append(Pair({"families": len({families[i] for i in values})}, families, values))
                positive, resolved, scheduled = positive + sum(values.values()), resolved + len(values), scheduled + len(sample)
            rates = [100 * sum(s.differences.values()) / len(s.differences) for s in series if s.differences]
            complete = bool(rates) and len(rates) == len(series)
            rows.append(dict(common, kind="rate", arm=name, endpoint=ep, positive=positive, resolved=resolved,
                             scheduled=scheduled, mean_pp=mean(rates) if complete else None,
                             min_pp=min(rates) if complete else None, max_pp=max(rates) if complete else None,
                             **seed_interval(series if complete else [], seed=boot_seed, reps=boot_reps)))
        for name in ("dpo", "sft"):
            by_seed = {seed: make_pair(chosen[seed]["crsecpo"], chosen[seed][name], select, field) for seed in eligible}
            summary = summarize_seeds(by_seed, seed=boot_seed, reps=boot_reps)
            rows.append(dict(common, kind="paired", arm=f"crsecpo - {name}", endpoint=ep,
                             **{k: v for k, v in summary.items() if k not in ("seeds", "seed_ids")}))
    return rows


def arm_metadata(arm, prefix):
    fields = ("method", "donor", "scoring", "step", "checkpoint", "adapter_sha256", "report", "final")
    return {f"{prefix}_{k}": arm.get(k) if arm else None for k in fields}


def build_tables(arms, selected, selected_baselines, *, seeds, design_seeds, endpoints,
                 boot_seed, boot_reps, inference_seed, perm_seed, perm_reps):
    index = ArmIndex(arms)
    headline, versions, v0seeds, decomposition, inference = [], [], [], [], []
    paired_groups = defaultdict(dict)
    summaries = {}
    seedwise = {}
    main_mode = "native" if selected.get("native") else "fixed_v0"
    common_rule = "latest shared validation update; prefer final export at that update"

    def make(a, b, ep, third=None):
        key = (id(a), id(b), ep, id(third))
        if key not in seedwise:
            seedwise[key] = make_pair(a, b, *endpoints[ep], third=third)
        return seedwise[key]

    def interval(p):
        key = id(p)
        if key not in summaries:
            summaries[key] = seed_interval([p] if p.summary["point_pp"] is not None else [],
                                            seed=boot_seed, reps=boot_reps)
        return summaries[key]

    def record(split, seed, label, a, b, *, third=None, reason=None, rule=None, source=None):
        for ep in PRIMARY:
            p = make(a, b, ep, third)
            row = dict(split=split, seed=seed, comparison=label, endpoint=ep, checkpoint_rule=rule,
                       selection_mode=source, cohort_rule="three jointly resolved" if label in (NATIVE_R,FIXED_R)
                       else "two jointly resolved", **arm_metadata(a,"a"), **arm_metadata(b,"b"),
                       **arm_metadata(third,"third"), **p.summary, **interval(p))
            if reason:
                row["status"] = reason
            headline.append(row)
            paired_groups[split,label,ep][seed] = p
            if str(seed)==str(inference_seed) and split=="test" and label in (SEL_DPO, SEL_SFT):
                inference.append({**row, **discordance_tests(p, seed=perm_seed, reps=perm_reps)})

    def abs_rate(arm, ep):
        if arm is None:
            return None
        rows = endpoints[ep][0](arm["rows"])
        field = endpoints[ep][1]
        values = [r["grade"][field] for r in rows if type(r["grade"].get(field)) is bool]
        return 100*sum(values)/len(values) if values else None

    def baseline(mode, seed, split, method, donor):
        override = selected_baselines.get(mode,{}).get(seed,{}).get(method)
        if override is not None:
            return index.at_split(override, split)
        return index.at_split(index.final(seed, "validation", method, donor, "E-DPO" if method=="edpo" else method), split)

    for seed in seeds:
        main = selected.get(main_mode,{}).get(seed)
        fixed = selected.get("fixed_v0",{}).get(seed)
        for split in ("validation","test"):
            c0_val = index.final(seed,"validation","crsecpo","v0","v0")
            c0 = index.at_split(c0_val,split)
            d0 = index.at_split(index.final(seed,"validation","dpo","v0"),split)
            s0 = index.at_split(index.final(seed,"validation","sft","v0"),split)
            e = baseline("fixed_v0",seed,split,"edpo","v0")
            record(split,seed,C0_DPO,c0,d0,rule="validation final exports")
            record(split,seed,C0_SFT,c0,s0,rule="validation final exports")
            e_dpo = baseline("fixed_v0",seed,split,"dpo","v0")
            record(split,seed,E_DPO,e,e_dpo,rule="recorded baselines or validation final exports")
            chosen = index.at_split(main,split)
            for label, method in ((SEL_DPO,"dpo"),(SEL_SFT,"sft")):
                comp = baseline(main_mode,seed,split,method,main["donor"]) if main else None
                record(split,seed,label,chosen,comp,source=main_mode,rule="recorded selection; comparator recorded or final",
                       reason="missing_selection" if main is None else None)
            record(split,seed,SEL_E,index.at_split(fixed,split),e,source="fixed_v0",rule="recorded selection; E-DPO recorded or final",
                   reason="missing_selection" if fixed is None else None)

            if main:
                common = index.common_update(seed,main["scoring"])
                v0, fix, native = [index.at_split(a,split) for a in common]
            else:
                v0 = fix = native = None
            reason = ("missing_selection" if main is None else "missing_common_update_or_report"
                      if any(a is None for a in (v0,fix,native)) else None)
            # A missing third report invalidates both contrasts, even for a complete pair.
            for label,a,third in ((NATIVE_R,native,fix),(FIXED_R,fix,native)):
                record(split,seed,label,a if not reason else None,v0,third=third,reason=reason,
                       rule=common_rule,source=main_mode)

            # Descriptive final-export inventory can include earlier test-only runs.
            c0_desc = index.final(seed,split,"crsecpo","v0","v0")
            sft = index.final(seed,split,"sft","v0")
            dpo = index.final(seed,split,"dpo","v0")
            base = index.final(seed,split,"base","base") or index.final(seed,split,"base","v0")
            for ep in PRIMARY:
                rec = dict(seed=seed, split=split, endpoint=ep, checkpoint_rule="final export",
                           base=abs_rate(base,ep),sft=abs_rate(sft,ep),dpo=abs_rate(dpo,ep),crsecpo=abs_rate(c0_desc,ep),
                           minus_dpo=make(c0_desc,dpo,ep).summary["point_pp"],
                           minus_sft=make(c0_desc,sft,ep).summary["point_pp"])
                for name, arm in (("base",base),("sft",sft),("dpo",dpo),("crsecpo",c0_desc)):
                    rec.update(arm_metadata(arm,name))
                v0seeds.append(rec)

            if seed not in design_seeds:
                continue
            for version in (f"v{i}" for i in range(5)):
                for mode, donor in (("native",version),("fixed_v0","v0")):
                    arm = index.final(seed,split,"crsecpo",donor,version)
                    dd = index.final(seed,split,"dpo",donor)
                    ss = index.final(seed,split,"sft",donor)
                    for ep in PRIMARY:
                        versions.append(dict(seed=seed,split=split,mode=mode,scoring=version,endpoint=ep,
                                             checkpoint_rule="final export",**arm_metadata(arm,"crsecpo"),
                                             **arm_metadata(dd,"dpo"),**arm_metadata(ss,"sft"),**arm_metadata(c0_desc,"v0"),
                                             crsecpo_pct=abs_rate(arm,ep),dpo_pct=abs_rate(dd,ep),sft_pct=abs_rate(ss,ep),
                                             minus_dpo_pp=make(arm,dd,ep).summary["point_pp"],
                                             minus_sft_pp=make(arm,ss,ep).summary["point_pp"],
                                             minus_native_v0_pp=make(arm,c0_desc,ep).summary["point_pp"],
                                             status="ok" if arm else "missing_report"))
                if version == "v0":
                    continue
                common = index.common_update(seed,version)
                v0, fix, nat = [index.at_split(a,split) for a in common]
                present = all(a is not None for a in (v0,fix,nat))
                rec = dict(seed=seed,split=split,scoring=version,checkpoint_rule=common_rule,
                           **arm_metadata(v0,"native_v0"),**arm_metadata(fix,"fixed"),**arm_metadata(nat,"native"))
                for ep in PRIMARY:
                    p = make(nat,v0,ep,fix) if present else make(None,None,ep)
                    f = make(fix,v0,ep,nat) if present else p
                    d = make(nat,fix,ep,v0) if present else p
                    rec.update({f"{ep}_total":p.summary["point_pp"],f"{ep}_scoring":f.summary["point_pp"],
                                f"{ep}_pairset":d.summary["point_pp"],f"{ep}_n":p.summary["M"],
                                f"{ep}_status":p.summary["status"] if present else "missing_common_update_or_report"})
                decomposition.append(rec)

    def aggregate(groups):
        return [dict(split=split,comparison=label,endpoint=ep,
                     **summarize_seeds(values,seed=boot_seed,reps=boot_reps))
                for (split,label,ep),values in sorted(groups.items())]
    crossseed = aggregate(paired_groups)
    joint = {}
    for (split,label,ep),values in paired_groups.items():
        other = paired_groups[split,label,"P" if ep=="R" else "R"]
        joint[split,label,ep] = {s:p for s,p in values.items() if other[s].summary["point_pp"] is not None}
    holm_four(inference)
    return {"table3_headline_paired.csv":headline,"table10_paircohort.csv":headline,
            "table3_crossseed_summary.csv":crossseed,"table3_joint_endpoint_seed_summary.csv":aggregate(joint),
            "table11_v0_across_seeds.csv":v0seeds,"tables12_13_versions.csv":versions,
            "table14_decomposition.csv":decomposition,"supplementary_paired_tests.csv":inference}
