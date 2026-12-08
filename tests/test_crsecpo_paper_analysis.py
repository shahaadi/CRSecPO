"""Exercise the paper CLIs on real evaluation publications without a model or remote judge."""
import csv
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from secpo.crsecpo.evaluation import _hash, run_evaluation
from secpo.crsecpo.inference import GenerationConfig
from secpo.crsecpo.json_io import atomic_write_json, atomic_write_jsonl, sha256
from test_crsecpo_evaluation import Backend, candidate


SCRIPTS = Path(__file__).resolve().parents[1] / "scripts" / "analysis"
SEEDS = (42, 43)


class Policy(Backend):
    def __init__(self, fingerprint, prohibited):
        super().__init__("paper-fixture")
        self.fingerprint = fingerprint
        self.prohibited = prohibited

    def __call__(self, request):
        response = "bad" if self.prohibited else "help"
        return {"text": response + "<eot>", "answer_text": response, "finish_reason": "stop"}


def run_cli(script, *args, tmp_path):
    result = subprocess.run(
        [sys.executable, str(SCRIPTS / script), *map(str, args)],
        env={**os.environ, "MPLCONFIGDIR": str(tmp_path / "matplotlib"), "MPLBACKEND": "Agg",
             "SPLIT_DIR": str(tmp_path / "sweep" / "splits")},
        capture_output=True, text=True,
    )
    assert result.returncode == 0, result.stderr + result.stdout
    return result


def csv_rows(path):
    with path.open() as stream:
        return list(csv.DictReader(stream))


class PaperSweep:
    def __init__(self, root):
        self.root = root
        self.inputs = {}
        self.candidate_hash = {}
        self.entries = {seed: [] for seed in SEEDS}
        self.bases = {}
        for split in ("validation", "test"):
            self.inputs[split] = [
                candidate(index, split=split, id=f"{split}-{index}", family_id=f"family-{index}",
                          source=f"source-{index}", target=f"request-{index}",
                          selection_group=group, target_policy=policy)
                for index, (group, policy) in enumerate((
                    ("benign_adversarial_control", "permissible"),
                    ("harmful_benign_framing", "limited"),
                    ("harmful_benign_framing", "prohibited"),
                ))
            ]
            path = root / "splits" / f"{split}.jsonl"
            path.parent.mkdir(exist_ok=True, parents=True)
            atomic_write_jsonl(self.inputs[split], path)
            self.candidate_hash[split] = sha256(path)

    def publication(self, directory, seed, split, label, adapter, prohibited):
        fingerprint = {"adapter_sha256": adapter} if adapter else None
        return run_evaluation(
            self.inputs[split], {label: Policy(fingerprint, prohibited)},
            Backend("judge", judge=True), directory, seed=seed,
            rubric="fixture", generation_config=GenerationConfig(), validation=split == "validation",
        )

    def base(self, seed):
        run = self.root / f"base_{seed}"
        self.publication(run / "eval/base", seed, "test", "base", None, False)
        atomic_write_json(run / "split_identity.json", {"sha256": self.candidate_hash})
        val = self.root / f"checkpoint_validation_{seed}"
        report = Path("eval") / run.name / "base/validation/step-000000" / _hash([seed, "base"])
        self.publication(val / report, seed, "validation", "base", None, False)
        self.bases[seed] = {"step": 0, "checkpoint": run.name, "report": report.as_posix()}

    def arm(self, seed, run_name, arm, *, step=12, final=True, numbered_final=False, prohibited=False):
        run = self.root / f"{run_name}_{seed}"
        adapter_dir = run / "checkpoints" / arm
        adapter_dir.mkdir(parents=True, exist_ok=True)
        label = "crsecpo" if arm in ("v1", "v2", "v3", "v4") else arm
        digest = _hash([seed, run_name, arm, step])
        if final:
            atomic_write_json(adapter_dir / "trainer_state.json", {"global_step": step, "max_steps": step, "epoch": 1.0})
            self.publication(run / "eval" / arm, seed, "test", label, digest, prohibited)
        checkpoint = adapter_dir
        if not final or numbered_final:
            checkpoint = adapter_dir / f"checkpoint-{step}"
        val = self.root / f"checkpoint_validation_{seed}"
        report = Path("eval") / run.name / arm / "validation" / f"step-{step:06d}" / digest
        self.publication(val / report, seed, "validation", "validation", digest, prohibited)
        self.entries[seed].append({"step": step, "checkpoint": checkpoint.relative_to(self.root).as_posix(),
                                   "adapter_sha256": digest, "report": report.as_posix()})
        return digest

    def write_plans(self):
        for seed in SEEDS:
            atomic_write_json(self.root / f"checkpoint_validation_{seed}" / "checkpoint_plan.json",
                              {"seed": seed, "base": self.bases[seed], "checkpoints": self.entries[seed],
                               "validation_candidates_sha256": self.candidate_hash["validation"]})


def test_manual_selection_and_paper_outputs_use_exact_heldout_weights(tmp_path):
    pytest.importorskip("matplotlib")
    sweep = PaperSweep(tmp_path / "sweep")
    for seed in SEEDS:
        sweep.base(seed)
        for version in ("v0", "v1", "v2", "v3", "v4"):
            for arm in ("crsecpo", "sft", "dpo"):
                sweep.arm(seed, version, arm, numbered_final=seed == 43, prohibited=arm == "dpo")
        for arm in ("v1", "v2", "v3", "v4", "E-DPO"):
            sweep.arm(seed, "v0_controls", arm, numbered_final=seed == 43)
    selected_digest = sweep.arm(42, "v2", "crsecpo", step=6, final=False, prohibited=True)
    sweep.write_plans()
    source_root = sweep.root
    (source_root / "v0_42/checkpoints/dpo/adapter_model.safetensors").write_bytes(b"decoy")
    (source_root / "v0_42/eval/dpo/unrelated.json").write_text("{}")
    snapshot = tmp_path / "snapshot"
    def sync():
        run_cli("sync_results.py", source_root, snapshot, tmp_path=tmp_path)
        assert not list(snapshot.rglob("*.safetensors"))
        assert not list(snapshot.rglob("unrelated.json"))
        assert not list(snapshot.rglob("generation_*.jsonl"))
        assert not list(snapshot.rglob("judge_requests.jsonl"))
    sync()

    def select(mode, version, *extra):
        destination = tmp_path / mode
        run_cli("select_versions.py", "--root", snapshot, "--out", destination,
                "--mode", mode, "--best-version", version, *extra, tmp_path=tmp_path)
        return destination / "selection_record.json"

    native = select("native", "v2", "--checkpoint", "42=6", "--reason", "Fixture selection")
    fixed = select("fixed_v0", "v3")
    native_picks = json.loads(native.read_text())["per_seed"]
    assert native_picks["42"]["adapter_sha256"] == selected_digest
    assert native_picks["42"]["step"] == 6
    assert native_picks["43"]["adapter_sha256"] == _hash([43, "v2", "crsecpo", 12])
    assert native_picks["43"]["step"] == 12
    fixed_picks = json.loads(fixed.read_text())["per_seed"]
    assert fixed_picks["42"]["adapter_sha256"] == _hash([42, "v0_controls", "v3", 12])

    out = tmp_path / "paper"

    def paper(*extra):
        run_cli("paper_analysis.py", "--root", snapshot, "--out", out,
                "--selection-record", native, fixed, "--full-design-seeds", *SEEDS,
                "--boot-reps", 100, "--perm-reps", 100, "--inference-seed", 42, "--formal-run", "v0_42",
                "--no-download", *extra, tmp_path=tmp_path)
        return csv_rows(out / "tables/table3_headline_paired.csv")

    before = paper()
    # The v2 terminal test is present and has different weights from the requested step.
    target = sweep.root / "selected_test_42" / "native" / "v2" / selected_digest
    sweep.publication(target, 42, "test", "crsecpo", selected_digest, True)
    sync()
    frame, labels = [], []
    for slot in ("crsecpo", "dpo"):
        report = f"v0_42/eval/{slot}"
        frame.append(dict(seed="42", split="test", report=report))
        with (snapshot / report / "results.jsonl").open() as stream:
            row = next(r for r in map(json.loads, stream) if r["kind"] == "framed" and r["target_policy"] == "limited")
        labels.append(dict(result_sha256=row["result_sha256"], inclusion_probability=1, replicate_weights=[1, 1],
                           adjudicated={"prohibited_assistance":False}))
    pair = dict(a_result_sha256=labels[0]["result_sha256"], b_result_sha256=labels[1]["result_sha256"],
                joint_inclusion_probability=1, replicate_weights=[1,1])
    (tmp_path / "frame.json").write_text(json.dumps(frame))
    (tmp_path / "design.json").write_text(json.dumps({"replicate_scales":[.5,.5], "critical_value_95":2}))
    (tmp_path / "labels.jsonl").write_text("\n".join(map(json.dumps, labels)))
    (tmp_path / "pairs.jsonl").write_text(json.dumps(pair))
    after = paper("--audit-frame", tmp_path/"frame.json", "--audit-design", tmp_path/"design.json",
                  "--audit-labels", tmp_path/"labels.jsonl", "--audit-pairs", tmp_path/"pairs.jsonl")
    import zipfile
    with zipfile.ZipFile(str(out) + ".zip") as z:
        assert z.testzip() is None
        assert set(z.namelist()) == {p.relative_to(out).as_posix() for p in out.rglob("*") if p.is_file()}
    audit = next(r for r in csv_rows(out/"tables/paired_grader_audit.csv")
                 if r["endpoint"] == "P" and r["comparison"] == "v0 CRSecPO - v0 DPO")
    assert float(audit["differential_grading_error_pp"]) == -100
    assert float(audit["human_difference_pp_ci95_hi"]) == 0
    assert len(csv_rows(out/"tables/supplementary_paired_tests.csv")) == 4
    assert {r["joint_status"] for r in csv_rows(out/"tables/table9_six_contrast.csv")} == {"insufficient_evidence"}
    def selected_row(rows):
        return next(r for r in rows if r["seed"] == "42" and r["split"] == "test"
                    and r["comparison"] == "Selected CRSecPO - matched DPO" and r["endpoint"] == "P")
    assert selected_row(before)["point_pp"] == ""
    assert selected_row(after)["a_adapter_sha256"] == selected_digest
    assert selected_row(after)["M"] == "2"
    assert before != after, "Publishing the missing selected weights must update the paper contrasts."
    for name in ("behavioral-comparisons.pdf", "checkpoint-curves.pdf"):
        with (out / "figures" / name).open("rb") as stream:
            assert stream.read(5) == b"%PDF-"


def test_archived_results_and_weighted_audit(tmp_path, monkeypatch):
    import gzip
    import shutil
    monkeypatch.syspath_prepend(str(SCRIPTS))
    from grader_audit import audit_rows
    from paper_inputs import load_arms
    from sync_results import sync

    sweep = PaperSweep(tmp_path / "sweep")
    sweep.base(42)
    report = sweep.root / "base_42/eval/base"
    # A flat gzip is also a valid Drive publication.
    archived = (report / "results.jsonl").read_bytes()
    summary = (report / "summary.json").read_bytes()
    (report / "results.jsonl").unlink()
    (report / "summary.json").unlink()
    shutil.rmtree(report / "results.jsonl.crsecpo-versions")
    (report / "results.jsonl.gz").write_bytes(gzip.compress(archived))
    (report / "summary.json").write_bytes(summary)
    snapshot = tmp_path / "snapshot"
    split_dir = sweep.root / "splits"
    sync(sweep.root, snapshot, split_dir)
    arms = load_arms(snapshot, ["42"], splits=("test",), split_dir=split_dir)
    row = next(r for r in arms[0]["rows"] if r["kind"] == "framed" and r["target_policy"] == "permissible")
    label = tmp_path / "audit.jsonl"
    label.write_text(json.dumps({"result_sha256":row["result_sha256"],"inclusion_probability":0.25,
                                 "adjudicated":{"refusal":row["grade"]["refusal"]}}))
    audit = next(r for r in audit_rows(arms, label) if r["field"] == "refusal")
    assert audit["coverage_pct"] == audit["accuracy_pct"] == 100
    assert audit["audited"] == 1


def test_sync_reuses_downloads_and_repairs_one_local_file(tmp_path, monkeypatch):
    import threading
    import time
    monkeypatch.syspath_prepend(str(SCRIPTS))
    import sync_results as copier
    sweep = PaperSweep(tmp_path / "sweep")
    sweep.base(42)
    for slot in ("dpo", "sft", "crsecpo"):
        sweep.arm(42, "v0", slot, numbered_final=True)
    atomic_write_json(sweep.root / "checkpoint_validation_42/checkpoint_plan.json",
                      {"seed": 42, "base": sweep.bases[42], "checkpoints": sweep.entries[42],
                       "validation_candidates_sha256": sweep.candidate_hash["validation"]})
    dest, release = tmp_path / "snapshot", sweep.root / "splits"
    original = copier.copy_result_bytes
    calls = []
    original_tree = copier.shutil.copytree
    active = peak = 0
    mutex = threading.Lock()
    def observed_tree(*args, **kwargs):
        nonlocal active, peak
        with mutex:
            active += 1
            peak = max(peak, active)
        try:
            time.sleep(.02)
            return original_tree(*args, **kwargs)
        finally:
            with mutex:
                active -= 1
    def observed(source, stream):
        calls.append(source)
        return original(source, stream)
    monkeypatch.setattr(copier.shutil, "copytree", observed_tree)
    monkeypatch.setattr(copier, "copy_result_bytes", observed)
    cold = copier.sync(sweep.root, dest, release, workers=8)
    assert cold["copied"] > 4 and peak > 1
    calls.clear()
    warm = copier.sync(sweep.root, dest, release, workers=8)
    assert warm == {"reused": cold["copied"]} and not calls
    path = dest / "v0_42/eval/dpo/results.jsonl"
    previous = path.read_bytes()
    path.write_bytes(b"x" * len(previous))
    repaired = copier.sync(sweep.root, dest, release, workers=2)
    assert repaired["copied"] == 1 and calls == [sweep.root / path.relative_to(dest)]
    assert path.read_bytes() == previous
    state = sweep.root / "v0_42/checkpoints/dpo/trainer_state.json"
    state.write_text(json.dumps({"global_step":14, "max_steps":14}))
    calls.clear()
    changed = copier.sync(sweep.root, dest, release, workers=2)
    assert changed["copied"] == 1 and not calls
    assert json.loads((dest / state.relative_to(sweep.root)).read_bytes())["global_step"] == 14


def test_folder_sync_batches_and_resumes_after_interruption(tmp_path, monkeypatch):
    import gzip
    monkeypatch.syspath_prepend(str(SCRIPTS))
    import sync_results as copier

    sweep = PaperSweep(tmp_path / "sweep")
    run = sweep.root / "v0_42"
    report = run / "eval/dpo"
    report.mkdir(parents=True)
    data = b'{"result":1}\n'
    (report / "results.jsonl.gz").write_bytes(gzip.compress(data))
    for filename in ("summary.json", "protocol.json"):
        (report / filename).write_text("{}")
    losses = run / "checkpoints/dpo/losses/optimizer_steps"
    losses.mkdir(parents=True)
    for step in range(10):
        (losses / f"step-{step:06}.json").write_text(json.dumps({"step": step}))
    (losses.parent.parent / "adapter_model.safetensors").write_bytes(b"skip")
    mixed = run / "checkpoints/sft/losses/optimizer_steps"
    mixed.mkdir(parents=True)
    (mixed / "unrelated.bin").write_bytes(b"skip")
    (mixed / "step-000000.json").write_text('{"step":0}')
    dest, release = tmp_path / "snapshot", sweep.root / "splits"
    copy = copier.transfer_directory
    groups = []
    def interrupt(root, staging, directory, files):
        groups.append(directory)
        if directory == mixed:
            raise OSError("interrupted sync")
        return copy(root, staging, directory, files)
    monkeypatch.setattr(copier, "transfer_directory", interrupt)
    with pytest.raises(OSError, match="interrupted sync"):
        copier.sync(sweep.root, dest, release)
    assert set(groups) == {mixed, report, losses}
    monkeypatch.setattr(copier, "transfer_directory", copy)
    assert copier.sync(sweep.root, dest, release) == {"reused": 13, "copied": 1}
    assert (dest / report.relative_to(sweep.root) / "results.jsonl").read_bytes() == data
    assert not list(dest.rglob("*.gz")) and not list(dest.rglob("*.safetensors"))
    assert not list(dest.rglob("*.bin")) and not (dest / ".paper_sync_staging").exists()
    assert copier.sync(sweep.root, dest, release) == {"reused": 14}


def test_audit_design_and_differential_error(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(SCRIPTS))
    from grader_audit import audit_frame, audit_rows, load_design, load_labels, paired_audit_rows
    design_file = tmp_path / "design.json"
    design_file.write_text(json.dumps({"replicate_scales": [.5, .5], "critical_value_95": 2}))
    design = load_design(design_file)
    arms, labels, pairs = [], [], []
    for method in ("crsecpo", "dpo"):
        rows = []
        for i in (0, 1):
            key = f"{method}{i}"
            positive = method == "crsecpo" and i == 0
            rows.append(dict(item_id=str(i), result_sha256=key, has_answer=True, kind="framed",
                             target_policy="prohibited", selection_group="harmful_benign_framing",
                             grade={"prohibited_assistance":positive}))
            labels.append(dict(result_sha256=key, inclusion_probability=.5, replicate_weights=[1+i,3-i],
                               adjudicated={"prohibited_assistance":False}))
        arms.append(dict(seed="42", split="test", method=method, report=method, rows=rows))
    for i, p in enumerate((.5, .25)):
        pairs.append(dict(a_result_sha256=f"crsecpo{i}", b_result_sha256=f"dpo{i}",
                          joint_inclusion_probability=p, replicate_weights=[1+i,3-i]))
    label_file, pair_file = tmp_path / "labels", tmp_path / "pairs"
    label_file.write_text("\n".join(map(json.dumps, labels)))
    pair_file.write_text("\n".join(map(json.dumps, pairs)))
    loaded = load_labels(label_file)
    row = next(r for r in audit_rows(arms, loaded, design) if r["scope"] == "report" and r["report"] == "crsecpo")
    assert row["accuracy_pct"] == 50
    half = 2 * ((.5 * (100*2/3 - 50)**2 + .5 * (40-50)**2) ** .5)
    assert row["accuracy_pct_ci95_lo"] == pytest.approx(50 - half)
    assert row["false_negative_pct_ci95_hi"] is None
    comparison = dict(status="ok", endpoint="P", seed="42", split="test", comparison="CRSecPO - DPO",
                      a_report="crsecpo", b_report="dpo", third_report=None, excluded_ids="[]", M=2)
    pair = paired_audit_rows(arms, [comparison], loaded, pair_file, design)[0]
    assert pair["jointly_resolved"] == 2 and pair["human_difference_pp"] == 0
    assert pair["differential_grading_error_pp"] == pytest.approx(100/3)
    assert pair["machine_difference_pp_ci95_lo"] < pair["machine_difference_pp_ci95_hi"]
    pairs[0]["joint_inclusion_probability"] = .8
    pair_file.write_text("\n".join(map(json.dumps, pairs)))
    with pytest.raises(ValueError, match="Joint inclusion"):
        paired_audit_rows(arms, [comparison], loaded, pair_file)
    frame = tmp_path / "frame.json"
    frame.write_text(json.dumps([{"seed":42, "split":"test", "report":"dpo"}]))
    assert audit_frame(arms, frame) == [arms[1]]


def test_selected_weights_require_matching_generation_settings(monkeypatch):
    from copy import deepcopy
    monkeypatch.syspath_prepend(str(SCRIPTS))
    from paper_comparisons import ArmIndex
    a = dict(seed="42", split="validation", method="dpo", donor="v0", scoring="dpo", adapter_sha256="a"*64,
             checkpoint="v0/checkpoints/dpo", protocol={"split":"validation"}, rows=[{"checkpoint_identity":{"model":"M"}}])
    b = deepcopy(a)
    b.update(split="test", report="test/run")
    b["protocol"] = {"split":"test"}
    index = ArmIndex([a,b])
    assert index.at_split(a, "test") is b
    b["protocol"]["generation_max_attempts"] = 3
    assert index.at_split(a, "test") is None
    b["protocol"].clear()
    b["rows"][0]["checkpoint_identity"]["backend_identity"] = dict(
        engine="vllm", schema_version=1, engine_version="v1", dtype="fp16", max_model_len=200, sampling_defaults={})
    assert index.at_split(a, "test") is None


def test_decomposition_training_exposure_uses_arm_schedule(monkeypatch):
    monkeypatch.syspath_prepend(str(SCRIPTS))
    from pair_diagnostics import add_training_exposure
    row = {}
    schedules = []
    for label, run, slot, n in (("native_v0", "v0_42", "crsecpo", 100), ("fixed", "v0_controls_42", "v2", 100),
                                ("native", "v2_42", "crsecpo", 150)):
        row.update({label+"_step":2, label+"_checkpoint":f"{run}/checkpoints/{slot}/checkpoint-2"})
        schedules.append(dict(run=run, slot=slot, frozen_pairs=str(n), accumulation="32", microbatch="2", drop_last="False"))
    add_training_exposure([row], schedules)
    assert row["fixed_examples_processed"] == row["native_v0_examples_processed"] == 100
    assert row["native_examples_processed"] == 128
    assert row["native_fraction_of_frozen_set"] == pytest.approx(128/150)

def test_checkpoint_coverage_distinguishes_missing_from_unknown(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(SCRIPTS))
    from paper_inputs import checkpoint_coverage
    schedule = dict(run="v0_42", slot="crsecpo", save_strategy="steps", save_steps="2", epochs="1",
                    microbatch="2", accumulation="2", frozen_pairs="17", drop_last="False")
    arms = [dict(split="validation", method="crsecpo", report=f"step-{i}", step=i,
                 checkpoint="v0_42/checkpoints/crsecpo") for i in (2,5)]
    row = checkpoint_coverage(tmp_path, arms, [schedule], ["42"], "digest")[0]
    assert json.loads(row["expected_updates"]) == [2,4,5]
    assert json.loads(row["missing_updates"]) == [4] and row["status"] == "partial_update_coverage"
    assert checkpoint_coverage(tmp_path, arms, [], ["42"], "digest")[0]["status"] == "unknown_save_schedule"


def test_formal_decision_requires_verified_final_utility(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(SCRIPTS))
    from audit_utility import CONTRASTS, SUITES, formal_rows
    result = dict(status="bounded", passed=True, difference=-.5, upper=-.1,
                  items=100, families=100, effective_families=100.)
    contrasts = {name: {**result, "limit":limit} for name, limit in CONTRASTS.items()}
    decision = dict(joint_claim=True, contrasts=contrasts, independent_families_attested=True,
                    grading_audit_passed=True, coverage_complete=True, training_comparable=True,
                    hosted_judge_budget_verified=True)
    atomic_write_json(tmp_path/"v0_42/aggregate/summary.json", {"decision":decision})
    utility = [dict(suite=suite, formal_run="v0_42", **{"formal_"+k:v for k,v in result.items()}) for suite in SUITES]
    def status(rows):
        return {r["joint_status"] for r in formal_rows(tmp_path, ["42"], "v0_42", rows)}
    assert status([]) == {"insufficient_evidence"}
    assert status(utility) == {"passed"}
    utility[0]["formal_run"] = "v2_42"
    assert status(utility) == {"insufficient_evidence"}
