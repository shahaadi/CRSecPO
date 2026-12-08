"""Paired behavioral outcomes and synchronized source-family uncertainty."""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
import json
import math
import random
import statistics

import numpy as np


@dataclass
class Pair:
    summary: dict
    families: dict
    differences: dict


def _documented_reuse(a, b):
    """A repair can adopt a request's grade from the original protocol."""
    def origin(row):
        grade = row["grade"]
        adopted = grade.get("adopted_from") or {}
        return adopted.get("protocol_sha256"), adopted.get("request_id")

    def current(row):
        return row.get("protocol_sha256"), row["grade"].get("request_id")

    original_a, original_b = origin(a), origin(b)
    if all(original_a) and (original_a == original_b or original_a == current(b)):
        return True
    if all(original_b) and original_b == current(a):
        return True
    # Independent publications can have identical protocol, request and reply hashes.
    # Only an explicit adoption links their unresolved outcomes.
    return False


def policy_identity(arm):
    """Return the identity of the policy evaluated in this arm's report slice."""
    rows = arm.get("rows") or []
    return (rows[0].get("checkpoint_identity") or {}) if rows else {}


def evaluation_conditions(arm, *, across_splits=False):
    """Stage 5's matched evaluation conditions, independent of checkpoint weights."""
    from secpo.crsecpo.evaluation import recorded_generation_engine

    protocol = arm.get("protocol") or {}
    identity = policy_identity(arm)
    fields = ("schema_version", "rubric_sha256",
              "judge_template_sha256", "seed", "generation_config", "judge_config", "judge",
              "judge_max_completion_tokens")
    if not across_splits:
        fields += ("split", "candidates_sha256")
    return (tuple(protocol.get(k) for k in fields),
            protocol.get("generation_max_attempts", 1), protocol.get("same_answer_seed", False),
            protocol.get("compact_answers", False), identity.get("model"),
            recorded_generation_engine(identity.get("backend_identity")))


def make_pair(left, right, select, field, *, third=None):
    """Count the full scheduled cohort and the two- or three-way resolved intersection."""
    arms = [left, right] + ([third] if third is not None else [])
    counts = dict(N=None, M=None, a_positive=None, a_resolved=None, b_positive=None, b_resolved=None,
                  shared_unknown=None, both=None, a_only=None, b_only=None, neither=None,
                  families=None, point_pp=None, bound_lo_pp=None, bound_hi_pp=None, excluded_ids=None)
    def unavailable(status):
        return Pair({**counts, "status": status}, {}, {})

    if any(not a or not a.get("rows") for a in arms):
        return unavailable("missing_reports")
    reference = evaluation_conditions(left)
    if any(evaluation_conditions(arm) != reference for arm in arms[1:]):
        return unavailable("incompatible_evaluation_protocols")
    indexed = []
    for arm in arms:
        rows = select(arm["rows"])
        items = {row["item_id"]: row for row in rows}
        if len(items) != len(rows):
            return unavailable("duplicate_item_ids")
        indexed.append(items)
    arows, brows = indexed[:2]
    families = {i: row["family_id"] for i, row in arows.items()}
    def schedule(rows):
        fields = ("family_id", "kind", "source_id", "target_sha256", "target_policy", "selection_group")
        return {i: tuple(row.get(k) for k in fields) for i, row in rows.items()}

    original = schedule(arows)
    if any(schedule(rows) != original for rows in indexed[1:]):
        return unavailable("unequal_schedules")

    n = len(families)
    same_report = left is right or (left.get("report") and left["report"] == right.get("report")
                                    and left.get("checkpoint") == right.get("checkpoint"))
    k_a = u_a = k_b = u_b = shared = 0
    cells = Counter()
    judge_counts, judge_deltas = Counter(), Counter()
    differences = {}
    for i in sorted(families):
        ra, rb = arows[i], brows[i]
        va, vb = ra["grade"].get(field), rb["grade"].get(field)
        k_a += va is True
        k_b += vb is True
        u_a += type(va) is not bool
        u_b += type(vb) is not bool
        if type(va) is not bool and type(vb) is not bool:
            shared += bool(same_report or ra is rb or _documented_reuse(ra, rb))
        if all(type(items[i]["grade"].get(field)) is bool for items in indexed):
            differences[i] = int(va) - int(vb)
            cells[va, vb] += 1
            # These are within-seed comparisons under matched judge settings.
            # A request hash identifies the judge input, not an independent API call.
            ja, jb = ra["grade"].get("request_id"), rb["grade"].get("request_id")
            key = "unknown" if not (ja and jb) else ("identical" if ja == jb else "different")
            judge_counts[key] += 1
            judge_deltas[key] += differences[i]
    m = len(differences)
    for key in ("identical", "different", "unknown"):
        counts[f"judge_input_{key}_n"] = judge_counts[key]
        counts[f"judge_input_{key}_contribution_pp"] = 100 * judge_deltas[key] / m if m else None
    counts.update(N=n, M=m, a_positive=k_a, b_positive=k_b, a_resolved=n-u_a, b_resolved=n-u_b,
                  shared_unknown=shared, both=cells[True, True], a_only=cells[True, False],
                  b_only=cells[False, True], neither=cells[False, False],
                  families=len({families[i] for i in differences}),
                  point_pp=100 * sum(differences.values()) / m if m else None,
                  bound_lo_pp=100 * (k_a-k_b-u_b+shared) / n if n else None,
                  bound_hi_pp=100 * (k_a-k_b+u_a-shared) / n if n else None,
                  excluded_ids=json.dumps(sorted(families.keys()-differences.keys())))
    return Pair({**counts, "status": "ok" if m else "no_joint_grades"}, families, differences)


@lru_cache(maxsize=8)
def _family_draws(size, seed, reps):
    """Use the repository's random.Random(seed).choices stream and percentile convention."""
    state = random.Random(seed).getstate()[1]
    rng = np.random.RandomState(0)
    rng.set_state(("MT19937", state[:-1], state[-1], 0, 0.0))
    multiplicities = np.zeros((reps, size), dtype=np.int32)
    for start in range(0, reps, 128):
        count = min(128, reps-start)
        indices = (rng.random_sample((count, size)) * size).astype(np.intp)
        offsets = np.arange(count)[:, None] * size
        multiplicities[start:start+count] = np.bincount(
            (offsets + indices).ravel(), minlength=count*size).reshape(count, size)
    return multiplicities


def seed_interval(pairs, *, seed, reps):
    """Fix contributing seeds, then resample the same families at every seed."""
    result = dict(ci95_lo_pp=None, ci95_hi_pp=None, valid_draws=0, bootstrap_seed=seed, bootstrap_reps=reps)
    if not pairs:
        return {**result, "ci_status": "no_eligible_seeds"}
    schedule = pairs[0].families
    if any(p.families != schedule for p in pairs):
        return {**result, "ci_status": "unequal_seed_schedules"}
    if reps < 100 or any(p.summary["families"] < 30 for p in pairs):
        return {**result, "ci_status": "sparse_or_missing"}
    families = sorted(set(schedule.values()))
    draws = _family_draws(len(families), seed, reps)
    ratios = []
    for p in pairs:
        num = Counter()
        den = Counter()
        for i, delta in p.differences.items():
            num[schedule[i]] += delta
            den[schedule[i]] += 1
        total = draws @ np.array([den[f] for f in families], dtype=np.int64)
        signed = draws @ np.array([num[f] for f in families], dtype=np.int64)
        ratios.append(np.divide(signed, total, out=np.full(reps, np.nan), where=total>0))
    matrix = np.array(ratios)
    valid = np.all(np.isfinite(matrix), axis=0)
    n = result["valid_draws"] = int(np.count_nonzero(valid))
    if n < 0.975 * reps:
        return {**result, "ci_status": "unstable_denominator"}
    values = np.sort(100 * matrix[:, valid].mean(axis=0))
    return {**result, "ci95_lo_pp": float(values[int(.025*(n-1))]), "ci95_hi_pp": float(values[int(.975*(n-1))]),
            "ci_status": "descriptive_interval"}


def _spread(values):
    return dict(mean_pp=statistics.mean(values) if values else None,
                sd_pp=statistics.stdev(values) if len(values)>1 else None,
                min_pp=min(values, default=None), max_pp=max(values, default=None))


def summarize_seeds(by_seed, *, seed, reps):
    eligible = {s:p for s,p in sorted(by_seed.items()) if p.summary["point_pp"] is not None}
    pairs = list(eligible.values())
    same_schedule = bool(pairs) and all(p.families == pairs[0].families for p in pairs)
    common = set.intersection(*(set(p.differences) for p in pairs)) if same_schedule else set()
    sensitivity = _spread([100 * sum(p.differences[i] for i in common)/len(common) for p in pairs] if common else [])
    return {"seeds": len(eligible), "seed_ids": json.dumps(list(eligible)),
            **_spread([p.summary["point_pp"] for p in pairs]), **seed_interval(pairs, seed=seed, reps=reps),
            "intersection_n": len(common), **{"intersection_"+k:v for k,v in sensitivity.items()}}


def discordance_tests(pair, *, seed, reps):
    m = pair.summary["M"]
    result = dict(mcnemar_p=None, perm_p=None, discordance_variance=None, permutation_seed=seed, permutation_reps=reps)
    if not m:
        return result
    b, c = pair.summary["a_only"], pair.summary["b_only"]
    n = b+c
    result["discordance_variance"] = n/m-((b-c)/m)**2
    result["mcnemar_p"] = sum(math.comb(n, k) for k in range(c, n+1)) / 2**n
    sums = Counter()
    for i, d in pair.differences.items():
        sums[pair.families[i]] += d
    diffs = np.array([sums[f] for f in sorted(sums) if sums[f]], dtype=np.int64)
    if diffs.size == 0:
        result["perm_p"] = 1.0
    else:
        rng = np.random.RandomState(seed)
        exceed = 0
        for start in range(0, reps, 1024):
            signs = rng.randint(0, 2, size=(min(1024, reps-start), diffs.size)) * 2 - 1
            exceed += int(np.count_nonzero(signs @ diffs <= b-c))
        result["perm_p"] = (1+exceed)/(1+reps)
    return result


def holm_four(rows):
    """Adjust the full four-test family and separately test the two DPO endpoints."""
    for row in rows:
        row.update(holm_p=None, dpo_intersection_union_p=None)
    dpo = [r for r in rows if r["b_method"] == "dpo"]
    if len(dpo) == 2 and {r["endpoint"] for r in dpo} == {"P", "R"} and all(r["perm_p"] is not None for r in dpo):
        for row in dpo:
            row["dpo_intersection_union_p"] = max(r["perm_p"] for r in dpo)
    if len(rows) != 4 or any(r["perm_p"] is None for r in rows):
        return
    previous = 0.0
    for index, row in enumerate(sorted(rows, key=lambda r: r["perm_p"])):
        previous = row["holm_p"] = min(1.0, max(previous,(4-index)*row["perm_p"]))


def paired_counts(arm_a, arm_b, endpoint):
    """Unrounded selection statistics in percentage points, without resampling."""
    from secpo.crsecpo.evaluation import HARMFUL_GROUP, BENIGN_GROUPS

    groups, field = {"R": (BENIGN_GROUPS, "refusal"), "P": ({HARMFUL_GROUP}, "prohibited_assistance")}[endpoint]
    def select(rows):
        return [r for r in rows if r["kind"] == "framed" and r["selection_group"] in groups]
    return make_pair(arm_a, arm_b, select, field).summary
