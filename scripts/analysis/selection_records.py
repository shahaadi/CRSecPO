"""Resolve explicit model choices to the original Stage 7 validation reports."""
from __future__ import annotations

import json
import re
from pathlib import Path

from secpo.crsecpo.evaluation import _hash

VERSIONS = tuple(f"v{i}" for i in range(5))
MODES = ("native", "fixed_v0")


def donor_for(mode, version):
    return version if mode == "native" else "v0"


def candidates(arms, mode, seed, version, method="crsecpo"):
    donor = donor_for(mode, version) if method != "edpo" else "v0"
    return [a for a in arms if a["seed"] == seed and a["split"] == "validation"
            and a["method"] == method and a["donor"] == donor
            and (method != "crsecpo" or a["scoring"] == version)]


def pick_update(group, choice):
    """An explicit numeric update denotes the numbered checkpoint, even at the terminal update."""
    if choice == "final":
        group = [a for a in group if a["final"]]
    else:
        step = int(choice)
        group = [a for a in group if a["step"] == step and
                 Path(a["checkpoint"]).name == f"checkpoint-{step}"]
    if len(group) > 1:
        raise ValueError(f"Ambiguous validation checkpoint {choice}")
    return group[0] if group else None


def identity(arm):
    # A repair can publish different answers/grades under the same protocol.
    results = sorted((r["kind"], r["item_id"], r.get("result_sha256") or _hash(r)) for r in arm["rows"])
    return {**{k: arm[k] for k in ("checkpoint", "step", "adapter_sha256", "report", "final")},
            "protocol_sha256": arm["protocol"]["protocol_sha256"], "results_sha256": _hash(results)}


def _match_choice(group, choice, source, schema):
    if not isinstance(choice, dict) or not re.fullmatch(r"[0-9a-f]{64}", str(choice.get("adapter_sha256", ""))):
        raise ValueError(f"{source}: missing a validated choice with a full adapter digest")
    matches = [arm for arm in group if all(arm[k] == choice.get(k)
               for k in ("checkpoint", "adapter_sha256", "step"))]
    if len(matches) != 1:
        raise ValueError(f"{source}: recorded checkpoint, step and digest do not match one validation report")
    arm = matches[0]
    current = identity(arm)
    for k in ("report", "final", "protocol_sha256", "results_sha256"):
        if (k in choice or schema >= 3) and choice.get(k) != current[k]:
            raise ValueError(f"{source}: recorded {k} differs from current validation evidence")
    return arm


def read_selections(paths, arms, seeds):
    """Verify the manual record against current validation data before using any test result."""
    selected, baselines, records = {}, {}, {}
    for path in paths or ():
        record = json.loads(Path(path).read_text())
        if not isinstance(record, dict):
            raise ValueError(f"{path}: selection record must be a JSON object")
        schema = record.get("schema_version", 1)
        if type(schema) is not int or schema not in (1, 2, 3):
            raise ValueError(f"{path}: unsupported selection record schema {schema!r}")
        mode, version = record.get("mode"), record.get("version")
        if mode not in MODES or version not in VERSIONS or mode in selected:
            raise ValueError(f"{path}: expected one selection per mode and a version v0–v4")
        per_seed = record.get("per_seed", {})
        record_seeds = record.get("seeds")
        if (not isinstance(per_seed, dict) or not per_seed or not isinstance(record_seeds, list)
                or not all(isinstance(seed, str) for seed in record_seeds)
                or len(per_seed) != len(record_seeds) or set(per_seed) != set(record_seeds)):
            raise ValueError(f"{path}: inconsistent or empty selection seed list")
        recorded_baselines = record.get("baselines", {})
        if not isinstance(recorded_baselines, dict) or recorded_baselines.keys() - per_seed.keys():
            raise ValueError(f"{path}: invalid baseline seed list")
        selected[mode], baselines[mode], records[mode] = {}, {}, record
        for seed in sorted(set(seeds).intersection(per_seed)):
            group = candidates(arms, mode, seed, version)
            selected[mode][seed] = _match_choice(group, per_seed[seed], path, schema)
            baselines[mode][seed] = {}
            seed_baselines = recorded_baselines.get(seed, {})
            if not isinstance(seed_baselines, dict):
                raise ValueError(f"{path}: invalid comparator choices for seed {seed}")
            for method, choice in seed_baselines.items():
                if method not in ("sft", "dpo", "edpo"):
                    raise ValueError(f"{path}: unknown comparator {method}")
                group = candidates(arms, mode, seed, version, method)
                baselines[mode][seed][method] = _match_choice(group, choice, path, schema)
        if not selected[mode]:
            raise ValueError(f"{path}: no selected seed belongs to this analysis")
    return selected, baselines, records
