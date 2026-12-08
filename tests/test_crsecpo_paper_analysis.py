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

    def paper():
        run_cli("paper_analysis.py", "--root", snapshot, "--out", out,
                "--selection-record", native, fixed, "--full-design-seeds", *SEEDS,
                "--boot-reps", 100, "--perm-reps", 100, "--no-download", tmp_path=tmp_path)
        return csv_rows(out / "tables/table3_headline_paired.csv")

    before = paper()
    # The v2 terminal test is present and has different weights from the requested step.
    target = sweep.root / "selected_test_42" / "native" / "v2" / selected_digest
    sweep.publication(target, 42, "test", "crsecpo", selected_digest, True)
    sync()
    after = paper()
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
