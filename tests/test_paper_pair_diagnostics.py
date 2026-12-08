import csv
import gzip
import json
import math

import pytest

from scripts.analysis.pair_diagnostics import _metrics, write_pair_diagnostics
from secpo.crsecpo.json_io import sha256


def _file(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj))


def _rows(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    content = "".join(json.dumps(r) + "\n" for r in rows)
    path.write_text(content)


def _csv(out, name):
    with (out / name).open() as f:
        return list(csv.DictReader(f))


def test_fixed_v0_reconstructs_pair_cohorts_and_offsets(tmp_path, monkeypatch):
    split_dir = tmp_path / "release"
    names = ("benign_adversarial_control", "harmful_benign_framing")
    splits = {"train": ("b", "h", "b2"), "validation": ("x", "y")}
    for split, ids in splits.items():
        _rows(split_dir / f"{split}.jsonl", ({"split": split, "id": i, "selection_group": names[j % 2]}
                                               for j, i in enumerate(ids)))
    identity = {s:sha256(split_dir / f"{s}.jsonl") for s in splits}
    root = tmp_path / "runs"
    for donor in ("v0", "v1"):
        run = root / f"{donor}_7"
        _file(run / "split_identity.json", {"sha256": identity})
        ids = ["b", "h"] if donor == "v0" else ["b2", "h"]
        pairfile = run / "frozen_train/train_pairs.jsonl"
        _rows(pairfile, ({"id":i, "chosen":donor, "rejected":"no"} for i in ids))
        auditfile = pairfile.with_name("selection_audit.jsonl")
        _rows(auditfile, ({"id":i, "status":"selected" if i in ids else "valid_unselected"} for i in splits["train"]))
        selection = {"ordered_ids":ids, "output_sha256":sha256(pairfile), "input_pairs":3,
                     "eligible_counts":{"benign":2,"harmful":1}, "selected_counts":{"benign":1,"harmful":1},
                     "audit_sha256":sha256(auditfile)}
        for split in splits:
            _rows(run / "pairs" / f"{split}_outcomes.jsonl", ({"id":i, "accepted":True} for i in splits[split]))
        ck = run/"checkpoints"/"crsecpo"
        manifest = {"seed":7, "method":"crsecpo", "rows":2, "input_sha256":sha256(pairfile), "ordered_ids":ids,
                    "common_selection":selection, "training_config":{"beta":.1}, "validation_loss_ids":["x","y"],
                    "validation_excluded_pairs":{}, "validation_pairs_sha256":"1"*64}
        _file(ck / "training_manifest.json", manifest)
        if donor == "v0":
            # A compressed complete pass followed by a truncated resume and another valid update.
            folder = ck/"losses/validation_batches/step-000000"
            folder.mkdir(parents=True)
            raw = '{"batch_size":2,"example_losses":[0.6931471805599453,1.3132616875182228]}\n{"complete":true}\n'
            (folder/"pass-0001.jsonl.gz").write_bytes(gzip.compress(raw.encode()))
            (folder/"pass-0002.jsonl").write_text('{"batch_size":')
            later = ck/"losses/validation_batches/step-000001/pass-0001.jsonl"
            _rows(later, [{"batch_size":2,"example_losses":[math.log1p(math.exp(-1)),math.log(2)]}, {"complete":True}])
    out = tmp_path/"tables"
    write_pair_diagnostics(root, ["7"], split_dir, out)
    rows = _csv(out,"pair_stage_counts.csv")
    assert next(r for r in rows if (r["donor"],r["split"],r["group"])==("v0","train","benign"))["balancing_excluded"]=="1"
    r = next(r for r in _csv(out,"donor_pair_overlap.csv") if r["donor"]=="v1" and r["group"]=="harmful")
    assert [r[k] for k in ("intersection","union","preferred_different","rejected_different")] == ["1","1","1","0"]
    r = next(r for r in _csv(out,"fixed_v0_margin_diagnostics.csv") if r["step"]=="1" and r["group"]=="all")
    assert r["initial_pass"]=="pass-0001.jsonl.gz"
    assert float(r["mean_initial_offset"])==pytest.approx(5)
    assert float(r["mean_student_margin_change"])==pytest.approx(10)
    assert float(r["change_positive_fraction"])==pytest.approx(0.5)
    assert not _csv(out,"pair_diagnostics_status.csv")
    # A verified derived table requires no further pair reads until a dependency changes.
    from pathlib import Path
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts/analysis"))
    import sync_results
    synced = tmp_path / "snapshot"
    sync_results.sync(root, synced, split_dir)
    with monkeypatch.context() as cached:
        def unexpected(*args, **kwargs):
            pytest.fail("unchanged pair diagnostics were recomputed")
        cached.setattr(sync_results, "write_pair_diagnostics", unexpected)
        sync_results.sync(root, synced, split_dir)
    assert _csv(synced/"paper_pair_diagnostics", "donor_pair_overlap.csv") == _csv(out, "donor_pair_overlap.csv")
    (root/"v1_7/frozen_train/train_pairs.jsonl").unlink()
    sync_results.sync(root, synced, split_dir)
    assert any(r["analysis"] == "response overlap" for r in _csv(synced/"paper_pair_diagnostics", "pair_diagnostics_status.csv"))
    write_pair_diagnostics(root, ["7"], split_dir, out)
    r = next(r for r in _csv(out,"donor_pair_overlap.csv") if r["donor"]=="v1" and r["group"]=="harmful")
    assert r["intersection"]=="1" and r["preferred_different"]==""
    assert any(r["analysis"]=="response overlap" for r in _csv(out,"pair_diagnostics_status.csv"))


def test_zero_loss_keeps_defined_coefficients_and_signs():
    values = _metrics([0, 1], [1, 0], 0.1)
    assert values["finite_margin_pairs"]==0
    assert values["mean_initial_offset"] is None
    assert values["mean_student_margin_change"] is None
    assert values["mean_coefficient"] == pytest.approx(-math.expm1(-1)/2)
    assert values["positive_fraction"] == 0.5
