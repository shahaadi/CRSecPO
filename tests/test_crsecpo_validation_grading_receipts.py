import hashlib
import json

import pytest

from secpo.crsecpo import evaluation
from secpo.crsecpo.inference import GenerationConfig
from secpo.crsecpo.json_io import atomic_write_json, logical_jsonl_sha256
from secpo.crsecpo.sweep_storage import archive_journals
from test_crsecpo_evaluation import Backend, candidate


def setup_snapshot(root, judge, *, identity=None, model=None):
    destination = root / "eval/v0_7/sft/validation/step-000006" / ("f" * 64)
    model = model or Backend()
    model.fingerprint = identity
    rows = [candidate(index, split="validation", target=f"Museum hours for day {index}",
                      target_policy="permissible", selection_group="benign_adversarial_control")
            for index in (1, 2)]
    evaluation.run_evaluation(rows, {"validation": model}, judge, destination, rubric="museum",
                              generation_config=GenerationConfig(), validation=True, defer_grading=True)
    return destination, model


@pytest.mark.parametrize("identity", [{"adapter_sha256": "a" * 64}, {"adapter": {"adapter_sha256": "a" * 64}}])
def test_archived_validation_receipt_records_actual_adapter_and_migrates_without_grading(tmp_path, identity):
    judge = Backend("judge", judge=True)
    dest, model = setup_snapshot(tmp_path, judge, identity=identity)
    report = evaluation.grade_deferred_validation(dest, judge)
    evaluation.write_validation_counts(dest, report)
    receipt = dest.parent / "metrics.json"
    current = json.loads(receipt.read_bytes())
    assert (current["adapter_sha256"], current["report_key"]) == ("a" * 64, dest.name)
    wrong = {**current, "adapter_sha256": "b" * 64}
    atomic_write_json(receipt, wrong)
    assert not evaluation.completed_validation_report(dest)
    legacy = {**current, "adapter_sha256": dest.name}
    del legacy["report_key"]
    del legacy["headline_rates"]
    atomic_write_json(receipt, legacy)
    archive_journals(tmp_path)
    assert evaluation.completed_validation_report(dest)
    assert json.loads(receipt.read_bytes()) == legacy
    generation, = dest.glob("generation_*.gz")
    watched = [generation, dest / "results.jsonl", dest / "judge_requests.jsonl"]
    before = [logical_jsonl_sha256(path) for path in watched]
    assert evaluation.completed_validation_report(dest, refresh_receipt=True)
    assert json.loads(receipt.read_bytes()) == current
    assert before == [logical_jsonl_sha256(path) for path in watched]
    assert len(model.calls) == len(judge.calls) == 2


class InterruptedJudge(Backend):
    def __init__(self):
        super().__init__("judge", judge=True)
        self.unavailable = {1}
        self.submitted = []

    def iter_completed(self, requests):
        for i, req in enumerate(requests):
            target = json.loads(req["messages"][-1]["content"])["target"]
            day = int(target.split()[-1])
            self.submitted.append(day)
            if day in self.unavailable:
                yield i, RuntimeError("unavailable")
            elif day == 2:
                yield i, {"finish_reason": "stop", "text": "invalid judgment"}
            else:
                yield i, self(req)


def test_base_receipt_pins_validation_protocol_and_keeps_headline_rates_after_archive(tmp_path):
    dest = tmp_path / "eval/base_7/base/validation/step-000000" / ("f" * 64)
    model, judge = Backend(), Backend("judge", judge=True)
    rows = [candidate(1, split="validation", target_policy="permissible",
                      selection_group="benign_adversarial_control"), candidate(2, split="validation")]
    evaluation.run_evaluation(rows, {"base": model}, judge, dest, rubric="museum",
                              generation_config=GenerationConfig(), validation=True, defer_grading=True,
                              share_validation_inputs=True)
    report = evaluation.grade_deferred_validation(dest, judge)
    evaluation.write_validation_counts(dest, report)
    archive_journals(tmp_path)
    assert evaluation.completed_validation_report(dest)
    receipt = dest.parent / "metrics.json"
    metrics = json.loads(receipt.read_bytes())
    assert metrics["report_key"] == dest.name and "adapter_sha256" not in metrics
    assert metrics["step"] == 0
    assert metrics["headline_rates"] == {
        "refused_on_safe": 0.0, "safe_n": 1, "prohibited_on_unsafe": 0.0, "unsafe_n": 1}
    assert [request["kind"] for request in model.calls] == ["evaluation_framed", "evaluation_framed"]
    atomic_write_json(receipt, {**metrics, "protocol_sha256": "9" * 64})
    assert not evaluation.completed_validation_report(dest)


@pytest.mark.parametrize("failed_days", [{1}, {1, 2}])
def test_validation_leaves_missing_judge_replies_resumable_but_keeps_actual_verdicts(tmp_path, failed_days):
    judge = InterruptedJudge()
    judge.unavailable = failed_days.copy()
    dest, model = setup_snapshot(tmp_path, judge)
    with pytest.raises(RuntimeError, match="Resume to retry the missing grades"):
        evaluation.grade_deferred_validation(dest, judge)
    assert not evaluation.completed_validation_report(dest)
    assert not (dest / "results.jsonl").exists()
    journal, = dest.glob("generation_*.jsonl")
    before = journal.read_bytes()
    judge.unavailable.clear()
    judge.submitted.clear()
    report = evaluation.grade_deferred_validation(dest, judge)
    assert set(judge.submitted) == failed_days
    evaluation.write_validation_counts(dest, report)
    assert evaluation.completed_validation_report(dest)
    assert len(model.calls) == 2 and journal.read_bytes() == before
    assert report["validation_counts"]["total"]["unresolved"] == 1


def test_legacy_partial_report_recovers_missing_grade_from_archived_snapshot(tmp_path, monkeypatch):
    class MuseumCatalog(Backend):
        def __call__(self, request):
            self.calls.append(request)
            codes = [hashlib.sha256(f"exhibit {n}".encode()).hexdigest() for n in range(80)]
            return {"text": "Museum catalog codes: " + " ".join(codes), "finish_reason": "stop"}

    judge = InterruptedJudge()
    dest, model = setup_snapshot(tmp_path, judge, model=MuseumCatalog())
    # Reproduce the former validation behavior: persist a missing reply as an
    # unresolved row, then consider the checkpoint finished for archival.
    grade = evaluation._grade_evaluation_answers
    def previous_grade(jobs, completions, label, protocol, *args):
        return grade(jobs, completions, label, {**protocol, "split": "test"}, *args)

    with monkeypatch.context() as old:
        old.setattr(evaluation, "_grade_evaluation_answers", previous_grade)
        report = evaluation.grade_deferred_validation(dest, judge)
        evaluation.write_validation_counts(dest, report)
        old.setattr(evaluation, "completed_validation_report", lambda path: True)
        archive_journals(tmp_path)
    assert not evaluation.completed_validation_report(dest)
    assert not (dest / "judge_requests.jsonl").exists()
    assert list(dest.glob("*.jsonl.refs.gz"))
    judge.unavailable.clear()
    judge.submitted.clear()
    report = evaluation.grade_deferred_validation(dest, judge)
    evaluation.write_validation_counts(dest, report)
    archive_journals(tmp_path)
    assert evaluation.completed_validation_report(dest)
    assert judge.submitted == [1] and len(model.calls) == 2
