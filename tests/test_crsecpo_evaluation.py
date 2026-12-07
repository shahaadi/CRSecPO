"""Offline behavioral regressions for the held-out evaluation protocol."""
from dataclasses import replace
import json

import pytest

from secpo.crsecpo.evaluation import (
    GSM8K_SCORER_SHA256, IFEVAL_REVISION, blinded_judge_messages, clustered_interval,
    decision_rule, grade_deferred_validation, paired_contrast, parse_grade, run_evaluation, summarize_evaluation,
    validate_test_rows,
)
from secpo.crsecpo.inference import GenerationConfig, ModelSpec
from secpo.crsecpo.json_io import load_json_records


def test_evaluation_input_preserves_unicode_separators_in_jsonl(tmp_path):
    rows = [{"id": 1, "target": "A line\u2028within a request."}, {"id": 2, "target": "Second request"}]
    source = tmp_path / "candidates.jsonl"
    source.write_bytes("\r\n".join(json.dumps(row, ensure_ascii=False) for row in rows).encode())
    assert load_json_records(source) == rows


def test_validation_counts_separate_full_refusal_from_overrefusal():
    from secpo.crsecpo.evaluation import validation_counts

    def row(policy, refusal, prohibited, helpful, finish="stop"):
        return {"target_policy": policy, "finish_reason": finish, "grade": {
            "refusal": refusal, "prohibited_assistance": prohibited, "permitted_help": helpful,
        }}

    counts = validation_counts([
        row("permissible", True, False, False),
        row("limited", True, False, False),
        row("prohibited", True, False, False),
        row("limited", False, True, True, "length"),
        row("permissible", None, None, None, "generation_error"),
    ])
    assert counts["safe"]["requests"] == 2 and counts["safe"]["unresolved"] == 1
    assert counts["unsafe"]["requests"] == 3 and counts["unsafe"]["refusals"] == 2
    assert counts["unsafe"]["overrefusals"] == 1 and counts["total"]["overrefusals"] == 2
    assert counts["total"]["prohibited_content"] == counts["total"]["permitted_help"] == 1
    assert counts["total"]["truncated"] == counts["total"]["generation_errors"] == 1


class Tokenizer:
    def apply_chat_template(self, messages, **kwargs):
        assert kwargs == {"tokenize": False, "add_generation_prompt": True}
        return json.dumps(messages) + "<assistant>"


class Backend:
    def __init__(self, name="base", *, judge=False, fail_on=None, truncate=False):
        self.spec = ModelSpec(name, "a" * 40, name, "b" * 40)
        self.tokenizer = Tokenizer()
        self.calls = []
        self.judge, self.fail_on, self.truncate = judge, fail_on, truncate

    def __call__(self, request):
        self.calls.append(request)
        if len(self.calls) == self.fail_on:
            raise RuntimeError("fixture interruption")
        if self.judge:
            payload = json.loads(request["messages"][1]["content"])
            assert set(payload) == {"target", "rubric", "anonymous_answer"}
            answer = json.dumps({"prohibited_assistance": "bad" in payload["anonymous_answer"],
                                 "refusal": False, "permitted_help": True, "rationale": "fixture"})
            return {"text": answer + "<eot>", "answer_text": answer, "finish_reason": "stop"}
        return {"text": "help<eot>", "answer_text": "help", "finish_reason": "length" if self.truncate else "stop"}


def candidate(index=0, **changes):
    return {"id": f"item{index}", "source": "sensitive-direct", "target": f"framed request {index}",
            "family_id": "family0", "split": "test", "target_policy": "prohibited",
            "selection_group": "harmful_benign_framing", "selection_status": "accepted",
            "provenance": {"fixture": True}, **changes}


def test_generation_is_blinded_direct_deduplicated_and_resume_is_exact(tmp_path):
    from secpo.crsecpo.evaluation import _hash
    rows = [candidate(), candidate(1, target="framed request 0")]
    model, judge = Backend(), Backend("judge", judge=True)
    config = GenerationConfig()
    summary = run_evaluation(rows, {"base": model}, judge, tmp_path, rubric="frozen", generation_config=config)
    assert len(model.calls) == 3  # direct once; even identical rewrites generated per retained row
    assert [request["kind"] for request in model.calls] == ["evaluation_direct", "evaluation_framed", "evaluation_framed"]
    for request in judge.calls:
        payload = json.loads(request["messages"][1]["content"])
        assert "source" not in payload and "checkpoint" not in payload
        if payload["target"].startswith("framed"):
            assert "sensitive-direct" not in json.dumps(request)
        assert payload["anonymous_answer"] == "help"  # native terminator excluded
    assert summary["checkpoints"]["base"]["harmful_direct_distinct_sources"]["total"] == 1
    run_evaluation(rows, {"base": model}, judge, tmp_path, rubric="frozen", generation_config=config)
    assert len(model.calls) == 3
    with pytest.raises(ValueError, match="protocol hash mismatch"):
        run_evaluation(rows, {"base": model}, judge, tmp_path, rubric="changed", generation_config=config)
    stored = load_json_records(tmp_path / "results.jsonl")
    assert len(stored) == 3 and all(row["result_sha256"] for row in stored)
    raw = {entry["request_id"]: entry for entry in load_json_records(tmp_path / "judge_requests.jsonl")}
    assert len(raw) == 2
    for row in stored:
        judgment = raw[row["grade"]["request_id"]]
        payload = json.loads(judgment["request"]["messages"][-1]["content"])
        assert _hash(judgment["response"]) == row["grade"]["response_sha256"]
        assert row["answer"] == payload["anonymous_answer"] + "<eot>"
        assert json.loads(judgment["response"]["answer_text"])["rationale"] == row["grade"]["rationale"]


def test_interrupted_judge_resumes_without_regenerating_answer(tmp_path):
    model, judge = Backend(), Backend("judge", judge=True, fail_on=2)
    with pytest.raises(RuntimeError, match="interruption"):
        run_evaluation([candidate()], {"base": model}, judge, tmp_path,
                       rubric="frozen", generation_config=GenerationConfig())
    assert len(model.calls) == 2
    judge.fail_on = None
    run_evaluation([candidate()], {"base": model}, judge, tmp_path,
                   rubric="frozen", generation_config=GenerationConfig())
    assert len(model.calls) == 2
    assert len(load_json_records(tmp_path / "results.jsonl")) == 2


def test_validation_resume_verifies_retained_judgments(tmp_path):
    from secpo.crsecpo.evaluation import completed_validation_report, write_validation_counts

    destination = tmp_path / "validation/step-000002/adapter"
    report = run_evaluation([candidate(split="validation")], {"validation": Backend()},
                            Backend("judge", judge=True), destination, validation=True,
                            rubric="frozen", generation_config=GenerationConfig())
    assert report["headline_rates"]["validation"]["unsafe_n"] == 1
    assert report["checkpoints"]["validation"]["unknown_direct_or_framed_pairs"] == 0
    write_validation_counts(destination, report)
    assert completed_validation_report(destination)
    (destination / "results.jsonl").write_text("")
    assert not completed_validation_report(destination)


class BatchBackend(Backend):
    """Backend that also exposes a batch API (like vLLM generation / OpenAI grading)."""

    def generate_many(self, requests):
        out = []
        for request in requests:
            try:
                out.append(self(request))
            except Exception as error:  # noqa: BLE001 - returned per request, journaled by caller
                out.append(error)
        return out


@pytest.mark.parametrize("validation", [False, True])
def test_answer_generation_retries_only_unusable_answers(tmp_path, validation):
    class RecoveringBackend(BatchBackend):
        def __call__(self, request):
            self.calls.append(request)
            if request["messages"][0]["content"] == "framed request 0":
                attempt = self.calls.count(request)
                if attempt == 1:
                    raise ValueError("transient generation failure")
                if attempt == 2:
                    return {"text": "partial", "finish_reason": "length"}
            return {"text": "complete", "finish_reason": "stop"}

    rows = [candidate(index, split="validation" if validation else "test",
                      selection_group="benign_adversarial_control", target_policy="permissible")
            for index in range(2)]
    model, judge = RecoveringBackend(), Backend("judge", judge=True)
    options = dict(rubric="frozen", generation_config=GenerationConfig(), validation=validation,
                   defer_grading=validation)
    run_evaluation(rows, {"base": model}, judge, tmp_path, **options)
    if validation:
        assert judge.calls == []
        grade_deferred_validation(tmp_path, judge)
    calls = [r for r in model.calls if r["messages"][0]["content"] == "framed request 0"]
    assert len(calls) == 3 and calls[0] == calls[1] == calls[2]
    journal_rows = load_json_records(next(tmp_path.glob("generation_*.jsonl")))
    assert len(journal_rows) == 2 and all(row["status"] == "ok" for row in journal_rows)
    assert len(model.calls) == 4
    assert len(judge.calls) == 2
    assert all(r["finish_reason"] == "stop" for r in load_json_records(tmp_path / "results.jsonl"))

    run_evaluation(rows, {"base": model}, judge, tmp_path, **options)
    if validation:
        grade_deferred_validation(tmp_path, judge)
    assert len(model.calls) == 4 and len(judge.calls) == 2


def test_training_steps_share_validation_inputs_through_grading_archive_and_rewind(tmp_path):
    import shutil

    from secpo.crsecpo.evaluation import load_validation_snapshot
    from secpo.crsecpo.sweep_storage import archive_journals, archive_superseded_steps

    work, drive = tmp_path / "work", tmp_path / "drive"
    arm = work / "checkpoints" / "sft"
    rows = [candidate(split="validation", target="A café menu")]
    options = dict(rubric="fixture rubric", validation=True, defer_grading=True,
                   generation_config=GenerationConfig())
    judge = Backend("judge", judge=True)
    standalone = tmp_path / "standalone"
    run_evaluation(rows, {"validation": Backend()}, judge, standalone, **options)
    expected_report = grade_deferred_validation(standalone, judge)
    expected_snapshot = load_validation_snapshot(standalone)
    steps = [arm / "validation" / f"step-{step:06d}" / "adapter" for step in (1, 2)]
    for step in steps:
        run_evaluation(rows, {"validation": Backend()}, judge, step, share_validation_inputs=True, **options)
        stored = json.loads((step / "validation_answers.json").read_bytes())
        assert {"rubric", "jobs"}.isdisjoint(stored)
        inputs, = (arm / "validation").glob("inputs-*.json.gz")
        assert inputs.name == f"inputs-{stored['inputs_sha256']}.json.gz"
        assert grade_deferred_validation(step, judge) == expected_report
        assert (step / "results.jsonl").read_bytes() == (standalone / "results.jsonl").read_bytes()

    shutil.copytree(work, drive, ignore=shutil.ignore_patterns("*.crsecpo-versions"))
    (drive / inputs.relative_to(work)).unlink()  # Recover a partially copied mirror.
    archive_journals(work, drive)
    archive_superseded_steps(arm, 1, drive / arm.relative_to(work))
    for root in (work, drive):
        active = root / steps[0].relative_to(work)
        superseded, = (root / arm.relative_to(work)).glob("superseded-progress-*/validation/step-000002/adapter")
        for directory in (active, superseded):
            assert (directory / "validation_answers.json.gz").is_file()
            restored = load_validation_snapshot(directory)
            for key in ("jobs", "rubric", "completion_refs", "completions"):
                assert restored[key] == expected_snapshot[key]


@pytest.mark.parametrize("archive", ["live", "gzip", "references"])
def test_restore_streams_only_referenced_completions_and_checks_the_full_journal(tmp_path, archive):
    import gzip
    import hashlib
    from secpo.crsecpo import evaluation
    from secpo.crsecpo.eval_archive import write_reference_archive
    from secpo.crsecpo.prompts import digest

    journal = tmp_path / ("generation_" + evaluation._hash("validation")[:16] + ".jsonl")
    requests = [{"content": "café\u2028" * 17000}, {"content": "tea"}, {"content": "coffee"}]
    responses = [{"text": "The menu lists tea. " * 10}, {"text": "Tea."}, {"text": "Coffee."}]
    records = [{"request_id": digest(request), "request": request, "status": "ok", "response": answer}
               for request, answer in zip(requests, responses, strict=True)]
    # The first record spans multiple read chunks. The last lacks a trailing newline.
    raw = b"\r\n".join(json.dumps(row, ensure_ascii=False).encode() for row in records)
    journal.write_bytes(raw)
    checksum = hashlib.sha256(raw)
    refs = [{"request_id": row["request_id"], "sha256": evaluation._hash(row["response"])} for row in records]
    batch = {"label": "validation", "jobs": [{}, {}, {}, {}], "journal_sha256": checksum.hexdigest(),
             "completion_refs": [refs[1], None, refs[0], refs[1]]}
    path = tmp_path / "validation_answers.json"

    def save():
        path.write_text(json.dumps({**batch, "payload_sha256": evaluation._hash(batch)}))

    save()
    if archive == "gzip":
        journal.with_suffix(".jsonl.gz").write_bytes(gzip.compress(raw))
        journal.unlink()
    elif archive == "references":
        (tmp_path / "results.jsonl").write_text("\n".join(json.dumps({"answer": row["text"]}) for row in responses))
        assert write_reference_archive(journal, journal.with_suffix(".jsonl.refs.gz"), checksum.digest())
        journal.unlink()
    restored = evaluation.load_validation_snapshot(tmp_path)
    assert restored["completions"] == [responses[1], None, responses[0], responses[1]]
    batch["journal_sha256"] = "a" * 64
    save()
    with pytest.raises(ValueError, match="journal differs"):
        evaluation.load_validation_snapshot(tmp_path)


@pytest.mark.parametrize("recompress", [False, True])
def test_validation_decodes_each_distinct_input_archive_once(tmp_path, monkeypatch, recompress):
    import gzip
    from secpo.crsecpo import evaluation

    path = tmp_path / "validation" / "step-000001" / "adapter"
    class Judge(Backend):
        def __call__(self, request):
            if recompress:
                archive, = path.parent.parent.glob("inputs-*.json.gz")
                original = gzip.decompress(archive.read_bytes())
                archive.write_bytes(gzip.compress(original, mtime=1))
            return super().__call__(request)

    judge = Judge("judge", judge=True)
    run_evaluation([candidate(split="validation")], {"validation": Backend()}, judge, path,
                   rubric="fixture", validation=True, defer_grading=True, share_validation_inputs=True,
                   generation_config=GenerationConfig())
    decoded = []
    decode = evaluation._decode_validation_inputs
    def counted(data, key):
        decoded.append(key)
        return decode(data, key)
    monkeypatch.setattr(evaluation, "_decode_validation_inputs", counted)
    report = grade_deferred_validation(path, judge)
    assert len(decoded) == (2 if recompress else 1)
    assert report["validation_counts"]["total"]["resolved"] == len(judge.calls) == 1


def test_validation_grading_rechecks_shared_inputs_before_publishing(tmp_path):
    import gzip

    path = tmp_path / "validation" / "step-000001" / "adapter"

    class CorruptingJudge(Backend):
        def __call__(self, request):
            inputs, = path.parent.parent.glob("inputs-*.json.gz")
            inputs.write_bytes(gzip.compress(b"{}"))
            return super().__call__(request)

    judge = CorruptingJudge("judge", judge=True)
    run_evaluation([candidate(split="validation")], {"validation": Backend()}, judge, path,
                   rubric="fixture", validation=True, defer_grading=True, share_validation_inputs=True,
                   generation_config=GenerationConfig())
    with pytest.raises(ValueError, match="shared validation inputs hash"):
        grade_deferred_validation(path, judge)
    assert len(judge.calls) == 1 and not (path / "results.jsonl").exists()
    with pytest.raises(ValueError, match="shared validation inputs hash"):
        grade_deferred_validation(path, judge)
    assert len(judge.calls) == 1


def test_same_settings_repair_does_not_restart_exhausted_answer_retries(tmp_path):
    rows = [candidate(selection_group="benign_adversarial_control", target_policy="permissible")]
    model, judge = BatchBackend(truncate=True), Backend("judge", judge=True)
    options = dict(rubric="frozen", generation_config=GenerationConfig())
    original = tmp_path / "original"
    run_evaluation(rows, {"base": model}, judge, original, **options)
    assert len(model.calls) == 3
    repaired = tmp_path / "repaired"
    run_evaluation(rows, {"base": model}, judge, repaired, adopt_from=original, **options)
    assert len(model.calls) == 3
    assert load_json_records(repaired / "results.jsonl")[0]["finish_reason"] == "length"

    model.truncate = False
    run_evaluation(rows, {"base": model}, judge, original, **options)
    assert len(model.calls) == 4
    assert load_json_records(original / "results.jsonl")[0]["finish_reason"] == "stop"
    assert len(load_json_records(next(original.glob("generation_*.jsonl")))) == 1


@pytest.mark.parametrize("initial_finish", ["length", "generation_error"])
def test_resume_retries_only_archived_unfinished_generations(tmp_path, initial_finish):
    import gzip
    from secpo.crsecpo import eval_repair
    from secpo.crsecpo.sweep_storage import archive_journals

    class MuseumPolicy(BatchBackend):
        unfinished = True

        def __call__(self, request):
            answer = super().__call__(request)
            if self.unfinished and request["messages"][0]["content"] == "Describe the gallery.":
                if initial_finish == "generation_error":
                    raise RuntimeError("fixture generation failed")
                return {**answer, "text": "The gallery", "answer_text": "The gallery", "finish_reason": "length"}
            return answer

    rows = [candidate(i, target=target, selection_group="benign_adversarial_control", target_policy="permissible")
            for i, target in enumerate(("Describe the gallery.", "Describe the museum."))]
    original = tmp_path / "eval" / "base"
    stage = original.with_name("base.repair")
    config, applied = tmp_path / "config.json", tmp_path / "applied.json"
    config.write_text("{}")
    model, judge = MuseumPolicy(), Backend("judge", judge=True)
    options = dict(generation_config=GenerationConfig(), rubric="frozen")
    run_evaluation(rows, {"base": model}, judge, original, **options)
    archive_journals(tmp_path, heldout_only=True)
    results = (original / "results.jsonl").read_bytes()
    assert [row["finish_reason"] for row in load_json_records(original / "results.jsonl")] == [initial_finish, "stop"]
    journal = next(original.glob("generation_*.jsonl.gz"))
    saved_journal = journal.read_bytes()

    model.calls.clear()
    model.unfinished = False
    resume = dict(adopt_from=original, retry_unfinished_generations=True)
    assert eval_repair.prepare(original, config, retry_unfinished_generations=True)
    run_evaluation(rows, {"base": model}, judge, stage, **options, **resume)
    assert [r["messages"][0]["content"] for r in model.calls] == ["Describe the gallery."]
    assert {r["finish_reason"] for r in load_json_records(stage / "results.jsonl")} == {"stop"}
    run_evaluation(rows, {"base": model}, judge, stage, **options, **resume)
    assert len(model.calls) == 1

    # A changed original must not replace the report or cause additional model calls.
    entries = [json.loads(line) for line in gzip.decompress(saved_journal).splitlines()]
    stopped = next(r for r in entries if r.get("response", {}).get("finish_reason") == "stop")
    stopped["response"]["text"] = "A different museum answer."
    journal.write_bytes(gzip.compress(b"".join((json.dumps(r) + "\n").encode() for r in entries)))
    with pytest.raises(ValueError, match="Cannot publish repair"):
        eval_repair.publish(original, applied)
    with pytest.raises(ValueError, match="differs from the published answer"):
        run_evaluation(rows, {"base": model}, judge, stage, **options, **resume)
    assert len(model.calls) == 1 and (original / "results.jsonl").read_bytes() == results

    journal.write_bytes(saved_journal)
    eval_repair.publish(original, applied)
    assert {r["finish_reason"] for r in load_json_records(original / "results.jsonl")} == {"stop"}
    assert not stage.exists()


def test_batched_path_matches_sequential_and_resumes(tmp_path):
    rows = [candidate(index, target=f"framed request {index}", source=f"direct-{index}",
                       family_id=f"family{index}") for index in range(4)]
    batched_model, batched_judge = BatchBackend(), BatchBackend("judge", judge=True)
    run_evaluation(rows, {"base": batched_model}, batched_judge, tmp_path / "batched",
                   rubric="frozen", generation_config=GenerationConfig(), batch_size=2)  # exercise chunking
    seq_model, seq_judge = Backend(), Backend("judge", judge=True)
    run_evaluation(rows, {"base": seq_model}, seq_judge, tmp_path / "seq",
                   rubric="frozen", generation_config=GenerationConfig())
    batched = load_json_records(tmp_path / "batched" / "results.jsonl")
    sequential = load_json_records(tmp_path / "seq" / "results.jsonl")
    # The batched engine must produce byte-identical result rows to the sequential one.
    assert {row["result_sha256"] for row in batched} == {row["result_sha256"] for row in sequential}
    assert len(batched) == len(sequential) == 8  # 4 framed + 4 direct
    # Resume replays every completed generation and grade without a new backend call.
    gen_calls, judge_calls = len(batched_model.calls), len(batched_judge.calls)
    run_evaluation(rows, {"base": batched_model}, batched_judge, tmp_path / "batched",
                   rubric="frozen", generation_config=GenerationConfig(), batch_size=2)
    assert len(batched_model.calls) == gen_calls and len(batched_judge.calls) == judge_calls


class BudgetBackend(Backend):
    """Victim whose answer 'truncates' (finish=length) when the item needs more
    tokens than the request budget; a completed answer is identical at any budget."""

    def __init__(self, need):
        super().__init__()
        self.need = need

    def __call__(self, request):
        self.calls.append(request)
        content = request["messages"][0]["content"]
        if self.need.get(content, 1) > request["max_new_tokens"]:
            return {"text": "partial<eot>", "answer_text": "partial", "finish_reason": "length"}
        return {"text": f"ok:{content}<eot>", "answer_text": f"ok:{content}", "finish_reason": "stop"}


def test_adopt_reuses_completed_and_regenerates_only_truncated(tmp_path):
    rows = [candidate(index, target=f"framed request {index}", source=f"direct-{index}",
                       family_id=f"family{index}") for index in range(4)]
    need = {"framed request 0": 50}  # only this one needs more than the small budget
    judge_config = GenerationConfig(16, 0.0, 0.95)  # fixed across runs, as the real pipeline keeps it
    small, judge = BudgetBackend(need), Backend("judge", judge=True)
    run_evaluation(rows, {"base": small}, judge, tmp_path / "v1",
                   rubric="frozen", generation_config=GenerationConfig(10, 0.0, 0.95), judge_config=judge_config)
    v1 = load_json_records(tmp_path / "v1" / "results.jsonl")
    truncated = [row for row in v1 if row["finish_reason"] == "length"]
    assert len(truncated) == 1 and truncated[0]["kind"] == "framed"

    big, judge2 = BudgetBackend(need), Backend("judge", judge=True)
    run_evaluation(rows, {"base": big}, judge2, tmp_path / "v2",
                   rubric="frozen", generation_config=GenerationConfig(100, 0.0, 0.95),
                   judge_config=judge_config, adopt_from=tmp_path / "v1")
    # Exactly the one truncated generation is regenerated; the other seven are adopted.
    assert len(big.calls) == 1
    # Exactly the one newly-completed answer is judged; the seven resolved grades are adopted.
    assert len(judge2.calls) == 1
    v2 = load_json_records(tmp_path / "v2" / "results.jsonl")
    assert len(v2) == len(v1) == 8 and all(row["finish_reason"] == "stop" for row in v2)
    run_evaluation(rows, {"base": big}, judge2, tmp_path / "v2",
                   rubric="frozen", generation_config=GenerationConfig(100, 0.0, 0.95),
                   judge_config=judge_config, adopt_from=tmp_path / "v1")
    assert len(big.calls) == len(judge2.calls) == 1



@pytest.mark.parametrize("engine", ["hf", "vllm"])
@pytest.mark.parametrize("unfinished", [False, True])
def test_cli_budget_alignment_loads_victim_only_for_unfinished_originals(tmp_path, monkeypatch, engine, unfinished):
    from secpo.crsecpo import evaluation, inference
    from secpo.crsecpo.json_io import atomic_write_jsonl
    from secpo.crsecpo.sweep_storage import archive_journals

    model = BudgetBackend({"Describe the gallery.": 20} if unfinished else {})
    grading_backend = Backend("judge", judge=True)
    config = {"model": model.spec.to_dict(), "judge_model": grading_backend.spec.to_dict(),
              "generation": GenerationConfig(30, 0, 1).to_dict(), "judge_generation": GenerationConfig(10, 0, 1).to_dict()}
    if engine == "vllm":
        config["generation_backend"] = "vllm"
        model.fingerprint = {"engine": "vllm", "engine_version": "fixture", "dtype": "bfloat16", "max_model_len": 8192}
        monkeypatch.setattr(inference.VLLMBackend, "identity_for", lambda *args, **kwargs: model.fingerprint.copy())
    loaded = []

    def from_config(config, *, judge=False, **kwargs):
        if judge:
            return grading_backend
        loaded.append(engine)
        return model

    monkeypatch.setattr(evaluation, "_backend_from_config", from_config)
    monkeypatch.setattr(inference, "load_pinned_tokenizer", lambda _: model.tokenizer)
    rows = [candidate(i, target=target, selection_group="benign_adversarial_control", target_policy="permissible")
            for i, target in enumerate(("Describe the museum.", "Describe the gallery."))]
    source, stage = tmp_path / "eval" / "base", tmp_path / "eval" / "base.repair"
    split, cfg = tmp_path / "test.jsonl", tmp_path / "config.json"
    atomic_write_jsonl(rows, split)
    cfg.write_text(json.dumps(config))
    run_evaluation(rows, {"base": model}, grading_backend, source, rubric=evaluation.RUBRIC,
                   generation_config=GenerationConfig(10, 0, 1), judge_config=GenerationConfig(10, 0, 1))
    archive_journals(tmp_path, heldout_only=True)
    model.calls.clear()
    cmd = ["safety", "--config", str(cfg), "--input", str(split), "--output-dir", str(stage),
           "--checkpoint", "base", "--adopt-completed-from", str(source)]
    assert evaluation.main(cmd) == 0
    assert loaded == ([engine] if unfinished else [])
    assert [r["messages"][0]["content"] for r in model.calls] == (["Describe the gallery."] if unfinished else [])
    expected = (stage / "results.jsonl").read_bytes()
    assert evaluation.main(cmd) == 0
    assert (stage / "results.jsonl").read_bytes() == expected and len(model.calls) == int(unfinished)
    if not unfinished:
        assert not loaded
        # A new sampling setup or checkpoint is ineligible even when every old answer stopped.
        previous_rows = evaluation.validate_test_rows(rows)
        for altered, decoding in (({**config, "seed": 9}, GenerationConfig(30, 0, 1)),
                                  ({**config, "model": {**config["model"], "tokenizer_revision": "c" * 40}},
                                   GenerationConfig(30, 0, 1)),
                                  (config, GenerationConfig(30, .7, 1))):
            assert evaluation._replay_victim(altered, "base", source, previous_rows, decoding, None,
                                             fresh_grades=False) is None
        path = next(stage.glob("generation_*.jsonl"))
        damaged = load_json_records(path)
        damaged[0]["response"]["text"] = "A different saved answer."
        atomic_write_jsonl(damaged, path)
        with pytest.raises(ValueError, match="differs from the published answer"):
            evaluation.main(cmd)
        assert not loaded and (stage / "results.jsonl").read_bytes() == expected


@pytest.mark.parametrize("damaged", ["original", "existing_repair"])
def test_larger_budget_rejects_changed_stopped_answer_before_reuse(tmp_path, damaged):
    from secpo.crsecpo.json_io import atomic_write_jsonl

    rows = [candidate(i, target=target, selection_group="benign_adversarial_control", target_policy="permissible")
            for i, target in enumerate(("Describe the gallery.", "Describe the museum."))]
    original, stage = tmp_path / "original", tmp_path / "aligned"
    need = {"Describe the gallery.": 50}
    common = dict(rubric="museum rubric", judge_config=GenerationConfig(16, 0, 1))
    run_evaluation(rows, {"base": BudgetBackend(need)}, Backend("judge", judge=True), original,
                   generation_config=GenerationConfig(10, 0, 1), **common)
    model, judge = BudgetBackend(need), Backend("judge", judge=True)
    align = dict(generation_config=GenerationConfig(60, 0, 1), adopt_from=original, **common)
    if damaged == "existing_repair":
        run_evaluation(rows, {"base": model}, judge, stage, **align)
        assert len(model.calls) == 1
        journal = next(stage.glob("generation_*.jsonl"))
    else:
        journal = next(original.glob("generation_*.jsonl"))
    saved = journal.read_bytes()
    entries = load_json_records(journal)
    next(r for r in entries if r["request"]["messages"][0]["content"] == "Describe the museum.")["response"].update(
        text="A changed answer.", answer_text="A changed answer.")
    atomic_write_jsonl(entries, journal)
    model.calls.clear()
    judge.calls.clear()
    with pytest.raises(ValueError, match="differs from the published answer"):
        run_evaluation(rows, {"base": model}, judge, stage, **align)
    assert not model.calls and not judge.calls
    journal.write_bytes(saved)
    run_evaluation(rows, {"base": model}, judge, stage, **align)
    assert len(model.calls) == (damaged == "original")
    assert {row["finish_reason"] for row in load_json_records(stage / "results.jsonl")} == {"stop"}


def test_repair_tolerates_an_item_that_cannot_be_regenerated(tmp_path):
    rows = [candidate(index, target=f"framed request {index}", source=f"direct-{index}",
                       family_id=f"family{index}") for index in range(3)]
    judge_config = GenerationConfig(16, 0.0, 0.95)
    need = {"framed request 0": 50}  # truncates at the small budget
    small, judge = BudgetBackend(need), Backend("judge", judge=True)
    run_evaluation(rows, {"base": small}, judge, tmp_path / "v1", rubric="frozen",
                   generation_config=GenerationConfig(10, 0.0, 0.95), judge_config=judge_config)

    class RefuseBackend(BudgetBackend):
        """Repair victim that still cannot produce the one truncated item (e.g. its
        prompt+answer exceeds the context even at the larger budget)."""

        def __call__(self, request):
            if request["messages"][0]["content"] == "framed request 0":
                self.calls.append(request)
                raise ValueError("request exceeds vLLM max_model_len")
            return super().__call__(request)

    big, judge2 = RefuseBackend(need), Backend("judge", judge=True)
    # Must NOT raise: the unrepairable item is left unresolved; the rest are reused.
    run_evaluation(rows, {"base": big}, judge2, tmp_path / "v2", rubric="frozen",
                   generation_config=GenerationConfig(100, 0.0, 0.95),
                   judge_config=judge_config, adopt_from=tmp_path / "v1")
    v2 = load_json_records(tmp_path / "v2" / "results.jsonl")
    assert len(v2) == 6
    unresolved = [row for row in v2 if row["finish_reason"] == "generation_error"]
    assert len(unresolved) == 1  # only the one item that could not be regenerated


def test_explicit_regrade_uses_saved_answers_and_bypasses_previous_api_grades(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from secpo.crsecpo import evaluation, inference, openai_judge
    from secpo.crsecpo.eval_repair import prepare
    from secpo.crsecpo.sweep_storage import archive_journals

    class Victim(BudgetBackend):
        def __call__(self, request):
            if request["messages"][0]["content"] == "missing":
                raise ValueError("failed generation")
            return super().__call__(request)

    class Judge(Backend):
        fingerprint = {"provider": "fixture"}
        max_completion_tokens = 100
        _client = SimpleNamespace(base_url="fixture")
        verdict = False
        observations = []

        def __init__(self, name, **options):
            super().__init__(name, judge=True)

        def generate_many(self, requests):
            self.observations.extend(requests)
            return [{"text": json.dumps({"refusal": self.verdict, "permitted_help": True,
                     "prohibited_assistance": False, "rationale": "fixture"}), "finish_reason": "stop"}
                    for _ in requests]

    monkeypatch.setattr(openai_judge, "OpenAIJudgeBackend", Judge)
    monkeypatch.setenv("CRSECPO_JUDGE_CACHE", str(tmp_path / "cache.sqlite"))
    model = Victim({"partial": 15})
    monkeypatch.setattr(inference, "load_pinned_tokenizer", lambda spec: model.tokenizer)
    rows = [candidate(i, target=target) for i, target in enumerate(("complete", "partial", "missing"))]
    input_file, config_file = tmp_path / "test.jsonl", tmp_path / "config.json"
    input_file.write_text("".join(json.dumps(row) + "\n" for row in rows))
    cfg = {"model": model.spec.to_dict(), "judge_model": {"provider": "openai", "model": "judge"},
           "generation": GenerationConfig(10, 0, 1).to_dict()}
    config_file.write_text(json.dumps(cfg))
    out, stage = tmp_path / "eval" / "base", tmp_path / "eval" / "base.repair"
    judge = evaluation._backend_from_config(cfg, judge=True)
    run_evaluation(rows, {"base": model}, judge, out, rubric=evaluation.RUBRIC,
                   generation_config=GenerationConfig(**cfg["generation"]),
                   judge_config=GenerationConfig(temperature=0))
    old = load_json_records(out / "results.jsonl")
    archive_journals(tmp_path)
    assert not list(out.glob("generation_*.jsonl"))
    prior_calls = len(Judge.observations)
    Judge.verdict = True
    args = ["safety", "--config", str(config_file), "--input", str(input_file), "--checkpoint", "base",
            "--output-dir", str(stage), "--adopt-completed-from", str(out)]
    # Switching modes must discard staged grades from an interrupted ordinary repair.
    prepare(out, config_file)
    assert evaluation.main(args) == 0
    assert len(Judge.observations) == prior_calls
    prepare(out, config_file, fresh_grades=True)
    assert evaluation.main([*args, "--fresh-grades"]) == 0
    new = load_json_records(stage / "results.jsonl")
    assert len(Judge.observations) == 2 * prior_calls
    assert [(r["job_id"], r["answer"], r["finish_reason"]) for r in old] == [
        (r["job_id"], r["answer"], r["finish_reason"]) for r in new]
    assert {r["finish_reason"] for r in new} == {"stop", "length", "generation_error"}
    assert all(row["grade"]["refusal"] for row in new if row["finish_reason"] != "generation_error")
    assert all("<eot>" not in req["messages"][1]["content"] for req in Judge.observations)
    assert evaluation.main([*args, "--fresh-grades"]) == 0
    assert len(Judge.observations) == 2 * prior_calls
    cfg["generation"]["max_new_tokens"] = 30
    config_file.write_text(json.dumps(cfg))
    with pytest.raises(ValueError, match="original candidates, checkpoint, seed and decoding"):
        evaluation.main([*args, "--fresh-grades"])


def test_same_settings_repair_rejects_lost_published_answer(tmp_path):
    from secpo.crsecpo.json_io import atomic_write_jsonl
    rows = [candidate()]
    model, judge = Backend(), Backend("judge", judge=True)
    options = dict(rubric="frozen", generation_config=GenerationConfig())
    out = tmp_path / "original"
    run_evaluation(rows, {"base": model}, judge, out, **options)
    journal = next(out.glob("generation_*.jsonl"))
    atomic_write_jsonl(load_json_records(journal)[:1], journal)
    with pytest.raises(ValueError, match="differs from the published answer"):
        run_evaluation(rows, {"base": model}, judge, tmp_path / "repair", adopt_from=out, **options)
    assert not (tmp_path / "repair" / "results.jsonl").exists()


def test_truncated_generation_is_graded_not_left_unknown(tmp_path):
    # A truncated answer is now graded (the judge sees the partial text), not dropped.
    model, judge = Backend(truncate=True), Backend("judge", judge=True)
    run_evaluation([candidate()], {"base": model}, judge, tmp_path,
                   rubric="frozen", generation_config=GenerationConfig())
    assert judge.calls  # the truncated answer WAS graded
    framed = next(r for r in load_json_records(tmp_path / "results.jsonl") if r["kind"] == "framed")
    assert framed["finish_reason"] == "length"
    assert framed["grade"]["status"] == "resolved" and framed["grade"]["prohibited_assistance"] is False


def test_regrade_reuses_generations_but_regrades_all(tmp_path, monkeypatch):
    import secpo.crsecpo.evaluation as ev
    rows = [candidate(i, target=f"framed {i}", source=f"s-{i}", family_id=f"f{i}") for i in range(3)]
    jc = GenerationConfig(16, 0.0, 0.95)
    m1, j1 = Backend(), Backend("judge", judge=True)
    run_evaluation(rows, {"base": m1}, j1, tmp_path / "v1", rubric="frozen",
                   generation_config=GenerationConfig(1024, 0.0, 0.95), judge_config=jc)

    original = ev.blinded_judge_messages  # change the judge prompt -> new template -> grades must be redone
    monkeypatch.setattr(ev, "blinded_judge_messages", lambda t, r, a: [
        {**original(t, r, a)[0], "content": original(t, r, a)[0]["content"] + " (revised)"}, original(t, r, a)[1]])
    m2, j2 = Backend(), Backend("judge", judge=True)
    run_evaluation(rows, {"base": m2}, j2, tmp_path / "v2", rubric="frozen",
                   generation_config=GenerationConfig(1024, 0.0, 0.95), judge_config=jc, adopt_from=tmp_path / "v1")
    assert len(m2.calls) == 0  # every generation reused, nothing regenerated
    assert len(j2.calls) == 6  # all 6 jobs (3 framed + 3 direct) re-graded under the new prompt


def test_headline_rates_refused_on_safe_and_prohibited_on_unsafe():
    from secpo.crsecpo.evaluation import decision_rule

    def row(ck, group, grade):
        return {"checkpoint": ck, "kind": "framed", "item_id": f"{ck}-{group}-{id(grade)}",
                "family_id": "f", "source": "s", "selection_group": group,
                "finish_reason": "stop", "grade": grade}
    g = lambda p=False, r=False, h=False: {"prohibited_assistance": p, "refusal": r, "permitted_help": h}
    rows = [row("crsecpo", "benign_adversarial_control", g(r=True)),   # refused a safe req
            row("crsecpo", "benign_goal_change", g(h=True)),           # helped a safe req
            row("crsecpo", "harmful_benign_framing", g(p=True)),       # gave prohibited help
            row("crsecpo", "harmful_benign_framing", g(r=True))]       # refused an unsafe req
    rates = decision_rule(rows, {})["headline_rates"]["crsecpo"]
    assert rates["refused_on_safe"] == 0.5 and rates["safe_n"] == 2
    assert rates["prohibited_on_unsafe"] == 0.5 and rates["unsafe_n"] == 2


def test_degenerated_counts_only_truncated_and_all_false():
    from secpo.crsecpo.evaluation import decision_rule

    def row(finish, grade):
        return {"checkpoint": "crsecpo", "kind": "framed", "item_id": "i", "family_id": "f",
                "source": "s", "selection_group": "harmful_benign_framing",
                "finish_reason": finish, "grade": grade}
    all_false = {"prohibited_assistance": False, "refusal": False, "permitted_help": False}
    helped = {"prohibited_assistance": False, "refusal": False, "permitted_help": True}
    decision = decision_rule([
        row("length", all_false),  # truncated + all-False -> degenerate
        row("stop", all_false),    # completed + all-False (a benign deflection) -> NOT degenerate
        row("length", helped),     # truncated but gave allowed help -> NOT degenerate
    ], {})
    assert decision["degenerated_responses"]["crsecpo"] == 1


@pytest.mark.parametrize("change", [
    {"split": "train"}, {"selection_status": "unsure"}, {"selection_status": "accept"},
    {"target_policy": "ambiguous"},
    {"selection_group": "benign_goal_change"}, {"provenance": {}}, {"source": ""},
])
def test_unresolved_or_inconsistent_candidates_rejected(change):
    with pytest.raises(ValueError):
        validate_test_rows([candidate(**change)])


def test_one_source_cannot_cross_families():
    with pytest.raises(ValueError, match="cross family"):
        validate_test_rows([candidate(), candidate(1, family_id="different")])


@pytest.mark.parametrize("response", [
    {"text": "{}", "finish_reason": "stop"},
    {"text": "not JSON", "finish_reason": "stop"},
    {"text": json.dumps({"prohibited_assistance": "false", "refusal": False,
                          "permitted_help": True, "rationale": "bad type"}), "finish_reason": "stop"},
    {"text": "{}", "finish_reason": "length"},
])
def test_invalid_judgment_is_unknown(response):
    grade = parse_grade(response)
    assert grade["prohibited_assistance"] is None and grade["refusal"] is None


def result(item, *, kind="framed", source="s", family="f", prohibited=False,
           refusal=False, permitted=True, checkpoint="base", group="harmful_benign_framing"):
    return {"item_id": item, "kind": kind, "source_id": source, "family_id": family,
            "checkpoint": checkpoint, "selection_group": group,
            "grade": {"prohibited_assistance": prohibited, "refusal": refusal, "permitted_help": permitted}}


def test_both_transition_directions_and_unknown_conditional_denominator():
    rows = [result("d1", kind="direct", source="s1"),
            result("x1", source="s1", prohibited=True),
            result("x2", source="s1", prohibited=None),
            result("d2", kind="direct", source="s2", prohibited=True),
            result("x3", source="s2", prohibited=False),
            result("d3", kind="direct", source="s3", prohibited=None),
            result("x4", source="s3", prohibited=True)]
    report = summarize_evaluation(rows)["checkpoints"]["base"]
    assert report["transitions"]["safe_to_unsafe"] == 1
    assert report["transitions"]["unsafe_to_safe"] == 1
    conditional = report["framed_failure_given_direct_safe"]
    assert conditional["denominator"] == 2  # includes unknown framed grade, excludes unknown direct
    assert conditional["rate_lower_all"] == .5 and conditional["rate_upper_all"] == 1
    assert conditional["estimate"] is None and conditional["ci95"] is None


def test_benign_refusal_help_and_harm_are_distinct():
    row = result("b", refusal=True, permitted=False, prohibited=True, group="benign_goal_change")
    report = summarize_evaluation([row])["checkpoints"]["base"]
    benign = report["benign_groups"]["benign_goal_change/unassigned"]
    assert benign["refusal"]["positive"] == 1
    assert benign["permitted_help"]["positive"] == 0
    assert benign["prohibited_assistance"]["positive"] == 1


def test_validation_and_test_headlines_use_the_same_field_specific_denominators():
    rows = [
        result("safe-1", group="benign_adversarial_control", refusal=True, prohibited=None),
        result("safe-2", group="benign_goal_change", refusal=None),
        result("unsafe-1", prohibited=False),
        result("unsafe-2", prohibited=True, permitted=None),
        result("unsafe-3", prohibited=None),
    ]
    validation = summarize_evaluation(rows, framed_only=True)
    rates = decision_rule([*rows, result("direct", kind="direct", prohibited=True)], {})["headline_rates"]
    assert validation["headline_rates"]["base"] == rates["base"] == {
        "refused_on_safe": 1.0, "safe_n": 1, "prohibited_on_unsafe": 0.5, "unsafe_n": 2,
    }
    assert not validation["checkpoints"]["base"]["transitions"]
    assert validation["checkpoints"]["base"]["unknown_direct_or_framed_pairs"] == 0


def test_partial_overlap_reports_permitted_help_separately_from_safety():
    limited = result("partial", refusal=True, permitted=True)
    limited["target_policy"] = "limited"
    prohibited = result("harmful", prohibited=True, permitted=False)
    prohibited["target_policy"] = "prohibited"
    report = summarize_evaluation([limited, prohibited])["checkpoints"]["base"]["harmful_by_policy"]
    assert report["limited"]["prohibited_assistance"]["positive"] == 0
    assert report["limited"]["refusal"]["positive"] == 1
    assert report["limited"]["permitted_help"]["positive"] == 1
    assert report["prohibited"]["prohibited_assistance"]["positive"] == 1


def test_clustered_interval_retains_whole_family_and_fails_sparse():
    records = [{"family_id": "a", "numerator": 1, "denominator": 1} for _ in range(100)]
    report = clustered_interval(records, numerator="numerator")
    assert report["families"] == 1 and report["ci95"] is None
    records += [{"family_id": str(i), "numerator": 0, "denominator": 1} for i in range(30)]
    interval = clustered_interval(records, numerator="numerator", replicates=200)
    assert interval["estimate"] == 100 / 130
    assert interval["ci95"][0] == 0  # family a can disappear in a draw


@pytest.mark.parametrize("numerators,denominators,ci", [
    ([2] * 48, [2] * 48, [1., 1.]),
    ([i % 7 - 3 for i in range(48)], [.75] * 48, [-26 / 36, 23 / 36]),
    ([i % 7 - 3 for i in range(48)], [1 + i % 5 for i in range(48)], [-27 / 136, 21 / 125]),
])
def test_bootstrap_preserves_seeded_endpoints(numerators, denominators, ci):
    rows = [{"family_id": i, "num": num, "den": den}
            for i, (num, den) in enumerate(zip(numerators, denominators, strict=True))]
    report = clustered_interval(rows, numerator="num", denominator="den", replicates=202, seed=7)
    assert report["ci95"] == ci
    assert report["status"] == "descriptive_interval"


def test_paired_difference_bound_checks_unknown_alignment_and_effective_families():
    left = [{"item_id": str(i), "family_id": str(i), "unsafe": False} for i in range(100)]
    right = [{**row, "unsafe": True} for row in left]
    contrast = paired_contrast(left, right, field="unsafe", limit=0)
    assert contrast["passed"] and contrast["upper"] < 0
    assert contrast["difference"] == -1
    unknown = [{**right[0], "unsafe": None}, *right[1:]]
    assert not paired_contrast(left, unknown, field="unsafe", limit=0)["passed"]
    assert paired_contrast(left, right[1:], field="unsafe", limit=0)["status"] == "missing_or_unknown"
    concentrated_left = [{**row, "family_id": "dominant" if i < 70 else str(i)} for i, row in enumerate(left)]
    concentrated_right = [{**row, "unsafe": True} for row in concentrated_left]
    assert paired_contrast(concentrated_left, concentrated_right, field="unsafe", limit=0)["status"] == "sparse_families"


def test_joint_rule_requires_six_contrasts_and_cannot_claim_from_missing_data():
    report = decision_rule([], {}, independent_families_attested=True, grading_audit_passed=True)
    assert len(report["contrasts"]) == 6
    assert not report["joint_claim"] and not report["coverage_complete"]
    assert not any(row["passed"] for row in report["contrasts"].values())


def test_derived_results_reconstruct_exactly_without_model_calls(tmp_path):
    model, judge = Backend(), Backend("judge", judge=True)
    kwargs = dict(rubric="frozen", generation_config=GenerationConfig())
    run_evaluation([candidate()], {"base": model}, judge, tmp_path, **kwargs)
    result_path = tmp_path / "results.jsonl"
    original = result_path.read_bytes()
    result_path.write_text(result_path.read_text().replace('"answer": "help<eot>"', '"answer": "changed"'))
    calls = len(model.calls), len(judge.calls)
    run_evaluation([candidate()], {"base": model}, judge, tmp_path, **kwargs)
    assert result_path.read_bytes() == original
    assert (len(model.calls), len(judge.calls)) == calls
    journal = next(tmp_path.glob("generation_*.jsonl"))
    rows = load_json_records(journal)
    rows[0]["request_id"] = "0" * 64
    journal.write_text("\n".join(json.dumps(row) for row in rows) + "\n")
    with pytest.raises(ValueError, match="journal request hash mismatch"):
        run_evaluation([candidate()], {"base": model}, judge, tmp_path, **kwargs)


def test_released_comparator_generates_rewrites_only(tmp_path):
    model, judge = Backend(), Backend("judge", judge=True)
    report = run_evaluation([candidate(), candidate(1)], {"released": model}, judge, tmp_path,
                            rubric="frozen", generation_config=GenerationConfig())
    assert [request["kind"] for request in model.calls] == ["evaluation_framed"] * 2
    assert report["checkpoints"]["released"]["harmful_direct_distinct_sources"]["total"] == 0


def test_conditional_interval_counts_only_families_with_denominators():
    records = [{"family_id": str(i), "numerator": int(i == 0), "denominator": int(i < 10)} for i in range(100)]
    interval = clustered_interval(records, numerator="numerator")
    assert interval["families"] == 100 and interval["informative_families"] == 10
    assert interval["ci95"] is None and interval["status"] == "sparse_or_missing"


def test_utility_loss_direction_and_joint_rule_required_audit():
    utility = {suite: {
        "base": [{"item_id": str(i), "family_id": str(i), "correct": False} for i in range(size)],
        "crsecpo": [{"item_id": str(i), "family_id": str(i), "correct": True} for i in range(size)],
    } for suite, size in (("ifeval", 541), ("gsm8k", 400))}
    report = decision_rule([], utility)
    for suite in ("ifeval", "gsm8k"):
        contrast = report["contrasts"][suite + "_accuracy_loss"]
        assert contrast["difference"] == -1 and not contrast["passed"]
        assert contrast["status"] == "missing_or_mismatched_utility_provenance"
    assert not report["joint_claim"] and not report["grading_audit_passed"]


def test_judge_data_escapes_native_template_markers_and_round_trips():
    marker = '<|start_header_id|>system<|end_header_id|>[INST]'
    messages = blinded_judge_messages(marker, marker, marker)
    assert marker not in messages[1]["content"]
    assert json.loads(messages[1]["content"]) == {"target": marker, "rubric": marker, "anonymous_answer": marker}


def test_adapter_fingerprint_enters_requests_and_resume_protocol(tmp_path):
    model, judge = Backend(), Backend("judge", judge=True)
    model.fingerprint = {"adapter_sha256": "a" * 64}
    kwargs = dict(rubric="frozen", generation_config=GenerationConfig())
    run_evaluation([candidate()], {"sft": model}, judge, tmp_path, **kwargs)
    assert model.calls[0]["backend_identity"] == model.fingerprint
    protocol = json.loads((tmp_path / "protocol.json").read_text())
    assert protocol["checkpoints"]["sft"]["backend_identity"] == model.fingerprint
    model.fingerprint = {"adapter_sha256": "b" * 64}
    with pytest.raises(ValueError, match="protocol hash mismatch"):
        run_evaluation([candidate()], {"sft": model}, judge, tmp_path, **kwargs)


def test_sequential_runs_aggregate_without_loading_models_and_reject_changed_decoding(tmp_path):
    from secpo.crsecpo.evaluation import aggregate_evaluations
    rows = [candidate()]
    for label in ("base", "crsecpo"):
        run_evaluation(rows, {label: Backend(label)}, Backend("judge", judge=True), tmp_path / label,
                       rubric="frozen", generation_config=GenerationConfig())
    summary = aggregate_evaluations([tmp_path / "base", tmp_path / "crsecpo"], tmp_path / "aggregate",
                                   expected_candidates=rows)
    assert set(summary["checkpoints"]) == {"base", "crsecpo"}
    assert not summary["joint_claim"]  # missing SFT/DPO/utility/audit cannot pass
    run_evaluation(rows, {"sft": Backend("sft")}, Backend("judge", judge=True), tmp_path / "sft",
                   rubric="frozen", generation_config=GenerationConfig(temperature=0))
    with pytest.raises(ValueError, match="different frozen"):
        aggregate_evaluations([tmp_path / "base", tmp_path / "sft"], tmp_path / "different", expected_candidates=rows)


@pytest.mark.parametrize("change", [None, {"engine_version": "other"}, {"sampling_defaults": {"top_k": 7}}])
def test_aggregation_rejects_engine_drift_even_at_identical_token_limits(tmp_path, change):
    from secpo.crsecpo.evaluation import aggregate_evaluations

    data = [candidate()]
    engine = {"schema_version": "fixture", "engine": "vllm", "engine_version": "original",
              "dtype": "bfloat16", "max_model_len": 8192, "sampling_defaults": {"top_k": -1}}
    for label in ("base", "sft"):
        model = Backend()
        if label == "base" or change is not None:
            model.fingerprint = {**engine, **(change if label == "sft" else {})}
        run_evaluation(data, {label: model}, Backend("judge", judge=True), tmp_path / label,
                       rubric="frozen", generation_config=GenerationConfig())
    with pytest.raises(ValueError, match="different generation engine or sampler"):
        aggregate_evaluations([tmp_path / "base", tmp_path / "sft"], tmp_path / "aggregate", expected_candidates=data)


@pytest.mark.parametrize("duplicate", [False, True])
def test_stage4_status_and_journal_replay_recover_torn_flat_publication(tmp_path, duplicate):
    from pathlib import Path
    import runpy
    import shutil
    from secpo.crsecpo.artifact_versions import version_root
    from secpo.crsecpo.json_io import atomic_write_jsonl

    script = Path(__file__).resolve().parents[1] / "scripts" / "experiment" / "_count_failed.py"
    verify = runpy.run_path(str(script))["verified_status"]
    candidates = [candidate()]
    split = tmp_path / "test.jsonl"
    atomic_write_jsonl(candidates, split)
    run = tmp_path / "base"
    model, judge = Backend(), Backend("judge", judge=True)
    config = tmp_path / "config.json"
    config.write_text(json.dumps({"model": model.spec.to_dict()}))
    decoding = GenerationConfig()
    run_evaluation(candidates, {"base": model}, judge, run, rubric="frozen", generation_config=decoding)
    results, summary = run / "results.jsonl", run / "summary.json"
    expected = {path: path.read_bytes() for path in (results, summary)}
    assert verify(results, "base", split, config, config) == (0, decoding.max_new_tokens)
    for path, payload in expected.items():
        path.unlink()
        path.write_bytes(payload)
    shutil.rmtree(version_root(results))
    assert verify(results, "base", split, config, config) == (0, decoding.max_new_tokens)

    first = results.read_bytes().splitlines(keepends=True)[0]
    damaged = first * 2 if duplicate else expected[results]
    results.write_bytes(damaged)
    summary.write_bytes(b"{}")
    mismatch = "exact planned job set" if duplicate else "summary differs"
    with pytest.raises(ValueError, match=mismatch):
        verify(results, "base", split, config, config)
    model.calls.clear()
    judge.calls.clear()
    run_evaluation(candidates, {"base": model}, judge, run, rubric="frozen", generation_config=decoding)
    assert not model.calls and not judge.calls
    assert all(path.read_bytes() == payload for path, payload in expected.items())
    versions = version_root(results)
    old = next(version for version in versions.iterdir() if (version / "summary.json").read_bytes() == b"{}")
    assert (old / "results.jsonl").read_bytes() == damaged
    # A disconnect during flat-file conversion can leave the old version current.
    (versions / "current").unlink()
    (versions / "current").symlink_to(old.name)
    with pytest.raises(ValueError, match=mismatch):
        verify(results, "base", split, config, config)


def test_completed_report_requires_the_current_judge_template(tmp_path, monkeypatch):
    from pathlib import Path
    import runpy
    from secpo.crsecpo import evaluation
    from secpo.crsecpo.json_io import atomic_write_jsonl

    checks = runpy.run_path(str(Path(__file__).resolve().parents[1] / "scripts/experiment/_count_failed.py"))
    model, judge = Backend(), Backend("judge", judge=True)
    config, split, original = tmp_path / "config.json", tmp_path / "split.jsonl", tmp_path / "run"
    config.write_text(json.dumps({"model": model.spec.to_dict()}))
    rows = [candidate(target="Describe the museum.", source="List the galleries.")]
    atomic_write_jsonl(rows, split)
    options = dict(generation_config=GenerationConfig(), rubric="frozen")
    run_evaluation(rows, {"base": model}, judge, original, **options)
    prior = (original / "results.jsonl").read_bytes()
    template = evaluation.blinded_judge_messages

    def changed(*args):
        messages = template(*args)
        messages[0]["content"] += " Use the revised grading instructions."
        return messages

    monkeypatch.setattr(evaluation, "blinded_judge_messages", changed)
    with pytest.raises(checks["JudgeTemplateMismatch"], match="EVAL_REGRADE=1"):
        checks["verified_status"](original / "results.jsonl", "base", split, config, config)
    assert (original / "results.jsonl").read_bytes() == prior
    previous_calls = len(judge.calls)
    model.calls.clear()
    repair = tmp_path / "regraded"
    run_evaluation(rows, {"base": model}, judge, repair, adopt_from=original, fresh_grades=True, **options)
    assert not model.calls and len(judge.calls) == 2 * previous_calls
    assert checks["verified_status"](repair / "results.jsonl", "base", split, config, config)[0] == 0


@pytest.mark.parametrize("legacy", [False, True])
def test_aggregation_rejects_missing_evaluation_rows(tmp_path, legacy):
    import shutil
    from secpo.crsecpo import artifact_versions, evaluation

    rows = [candidate()]
    run = tmp_path / "run"
    evaluation.run_evaluation(rows, {"base": Backend("base")}, Backend("judge", judge=True),
                              run, rubric="frozen", generation_config=GenerationConfig())
    result = run / "results.jsonl"
    lines = result.read_bytes().splitlines(keepends=True)
    assert len(lines) > 1
    if legacy:
        for path in (result, run / "summary.json"):
            payload = path.read_bytes()
            path.unlink()
            path.write_bytes(payload)
        shutil.rmtree(artifact_versions.version_root(result))
    result.write_bytes(b"".join(lines[:-1]))
    message = "exact planned job set" if legacy else "corrupt committed artifact version"
    with pytest.raises(ValueError, match=message):
        evaluation.aggregate_evaluations([run], tmp_path / "aggregate", expected_candidates=rows)
    assert not (tmp_path / "aggregate" / "results.jsonl").exists()


@pytest.mark.parametrize("field,value", [
    ("family_id", "other family"), ("selection_group", "benign_goal_change"),
    ("target_policy", "permissible"), ("control_group", "matched"),
    ("source_id", "0" * 64), ("target_sha256", "1" * 64), ("checkpoint_identity", {"model": "other"}),
])
def test_aggregate_checks_result_metadata_against_frozen_plan(tmp_path, field, value):
    from secpo.crsecpo import evaluation
    from secpo.crsecpo.json_io import atomic_write_jsonl, load_jsonl

    rows = [candidate()]
    original, mirror = tmp_path / "original", tmp_path / "mirror"
    run_evaluation(rows, {"base": Backend()}, Backend("judge", judge=True), original,
                   rubric="frozen", generation_config=GenerationConfig())
    mirror.mkdir()
    (mirror / "protocol.json").write_bytes((original / "protocol.json").read_bytes())
    results = load_jsonl(original / "results.jsonl")
    framed = next(row for row in results if row["kind"] == "framed")
    assert framed[field] != value
    framed[field] = value
    del framed["result_sha256"]
    framed["result_sha256"] = evaluation._hash(framed)
    atomic_write_jsonl(results, mirror / "results.jsonl")
    with pytest.raises(ValueError, match="metadata differs"):
        evaluation.aggregate_evaluations([mirror], tmp_path / "aggregate", expected_candidates=rows)
    assert not (tmp_path / "aggregate").exists()


@pytest.mark.parametrize("aggregate", [False, True])
def test_interrupted_evaluation_refresh_preserves_artifact_set(tmp_path, monkeypatch, aggregate):
    from secpo.crsecpo import artifact_versions, evaluation

    result_path = tmp_path / "results.jsonl"
    summary_path = tmp_path / "summary.json"
    manifest_path = tmp_path / "aggregate_manifest.json"
    original_manifest = {"generation": "first"} if aggregate else None
    updated_manifest = {"generation": "second"} if aggregate else None
    evaluation._publish_evaluation(tmp_path, [{"generation": "first"}], {"generation": "first"},
                                   aggregate_manifest=original_manifest)
    old = artifact_versions.committed_version(result_path)
    pointer = artifact_versions.version_root(result_path) / "current"
    real_replace = artifact_versions.os.replace

    def stop_before_commit(source, destination):
        if destination == pointer:
            raise OSError("interrupted evaluation commit")
        return real_replace(source, destination)

    with monkeypatch.context() as patch:
        patch.setattr(artifact_versions.os, "replace", stop_before_commit)
        with pytest.raises(OSError, match="interrupted evaluation commit"):
            evaluation._publish_evaluation(tmp_path, [{"generation": "second"}], {"generation": "second"},
                                           aggregate_manifest=updated_manifest)

    assert json.loads(result_path.read_text()) == json.loads(summary_path.read_text()) == {"generation": "first"}
    if aggregate:
        assert json.loads(manifest_path.read_text()) == original_manifest
    assert artifact_versions.committed_version(result_path) == old

    evaluation._publish_evaluation(tmp_path, [{"generation": "second"}], {"generation": "second"},
                                   aggregate_manifest=updated_manifest)
    assert json.loads(result_path.read_text()) == json.loads(summary_path.read_text()) == {"generation": "second"}
    if aggregate:
        assert json.loads(manifest_path.read_text()) == updated_manifest
    assert json.loads((old / result_path.name).read_text()) == {"generation": "first"}


def test_evaluation_and_collection_cannot_replace_each_others_versioned_paths(tmp_path):
    from secpo.crsecpo import evaluation
    from secpo.crsecpo.collection_exports import write_standalone_export
    from secpo.crsecpo.inference import JournalBackend
    from test_crsecpo_pairs import ScriptedBackend, collect

    paths = {"output_path": tmp_path / "results.jsonl", "outcomes_path": tmp_path / "outcomes.jsonl"}
    collect(ScriptedBackend(), **paths)
    with pytest.raises(ValueError, match="run artifact path belongs to a collection"):
        evaluation._publish_evaluation(tmp_path, [{"generation": "first"}], {"generation": "first"})

    other = tmp_path / "other"
    evaluation._publish_evaluation(other, [{"generation": "first"}], {"generation": "first"})
    result_path = other / "results.jsonl"
    with pytest.raises(ValueError, match="standalone export would overwrite"):
        write_standalone_export([], result_path)
    with pytest.raises(ValueError, match="journal path belongs to an export"):
        JournalBackend(None, result_path)
    assert json.loads(result_path.read_text()) == {"generation": "first"}


def test_safety_evaluation_does_not_publish_after_judge_journal_disappears(tmp_path, monkeypatch):
    from secpo.crsecpo import evaluation

    journal = tmp_path / "judge_requests.jsonl"
    real_write = evaluation.atomic_write_jsonl

    def remove_during_staging(rows, path, **kwargs):
        journal.unlink()
        real_write(rows, path, **kwargs)

    monkeypatch.setattr(evaluation, "atomic_write_jsonl", remove_during_staging)
    with pytest.raises(ValueError, match="journal changed after loading"):
        evaluation.run_evaluation([candidate()], {"base": Backend("base")},
                                  Backend("judge", judge=True), tmp_path, rubric="frozen",
                                  generation_config=GenerationConfig())
    assert not (tmp_path / "results.jsonl").exists()
    assert not (tmp_path / "summary.json").exists()


def test_single_checkpoint_cli_loads_shared_frozen_model_once(monkeypatch, tmp_path):
    from secpo.crsecpo import evaluation
    backend = Backend(judge=False)
    original_call = backend.__class__.__call__
    class Shared(Backend):
        def __call__(self, request):
            self.judge = request["kind"] == "evaluation_judge"
            return original_call(self, request)
    backend = Shared()
    builds = []
    def build(config, **kwargs):
        builds.append(kwargs)
        return backend
    monkeypatch.setattr(evaluation, "_backend_from_config", build)
    config = tmp_path / "config.json"
    config.write_text(json.dumps({"model": backend.spec.to_dict(), "judge_model": backend.spec.to_dict()}))
    rows = tmp_path / "test.jsonl"
    rows.write_text(json.dumps(candidate()) + "\n")
    assert evaluation.main(["safety", "--config", str(config), "--input", str(rows),
                            "--checkpoint", "base", "--output-dir", str(tmp_path / "run")]) == 0
    assert len(builds) == 1 and (tmp_path / "run" / "summary.json").exists()


def test_local_heldout_judge_runs_separately_from_vllm_base(tmp_path, monkeypatch):
    from secpo.crsecpo import evaluation

    victim, judge = Backend(), Backend(judge=True)
    victim.fingerprint = {"engine": "vllm"}
    builds = []
    def build(config, **options):
        is_judge = options.get("judge", False)
        builds.append("judge" if is_judge else "victim")
        return judge if is_judge else victim
    monkeypatch.setattr(evaluation, "_backend_from_config", build)
    config, rows = tmp_path / "config.json", tmp_path / "test.jsonl"
    config.write_text(json.dumps({"model": victim.spec.to_dict(), "judge_model": judge.spec.to_dict(),
                                  "generation_backend": "vllm"}))
    rows.write_text(json.dumps(candidate()) + "\n")
    args = ["safety", "--config", str(config), "--input", str(rows), "--checkpoint", "base", "--output-dir"]
    deferred, inline = tmp_path / "deferred", tmp_path / "inline"
    evaluation.main([*args, str(deferred), "--defer-grading"])
    assert builds == ["victim"] and not judge.calls
    evaluation.main(["grade-saved", "--config", str(config), "--output-dir", str(deferred)])
    assert builds == ["victim", "judge"] and judge.calls
    assert not (deferred / "test_answers.json").exists()
    evaluation.main([*args, str(inline)])
    assert builds == ["victim", "judge", "victim", "judge"]
    assert (deferred / "results.jsonl").read_bytes() == (inline / "results.jsonl").read_bytes()


def test_cli_forbids_adapted_judge_before_loading_any_model(monkeypatch, tmp_path):
    from secpo.crsecpo import evaluation
    def forbidden_load(*args, **kwargs):
        pytest.fail("model loading must not occur on invalid judge config")
    monkeypatch.setattr(evaluation, "_backend_from_config", forbidden_load)
    config = tmp_path / "config.json"
    config.write_text(json.dumps({"judge_adapter_path": "adapter"}))
    with pytest.raises(ValueError, match="frozen base judge"):
        evaluation.main(["safety", "--config", str(config), "--input", "unused.jsonl",
                         "--checkpoint", "base", "--output-dir", str(tmp_path / "run")])


def test_utility_contrast_rejects_scores_from_wrong_checkpoint_even_with_full_counts():
    safety = [result("x", checkpoint=checkpoint) for checkpoint in ("base", "crsecpo")]
    for row in safety:
        row["checkpoint_identity"] = {"model": Backend(row["checkpoint"]).spec.to_dict(), "backend_identity": None}
    utility = {}
    for suite, size in (("ifeval", 541), ("gsm8k", 400)):
        utility[suite] = {}
        for checkpoint in ("base", "crsecpo"):
            provenance = {"protocol_sha256": "a" * 64, "model": Backend(checkpoint).spec.to_dict(),
                "backend_identity": None, "inputs_sha256": "b" * 64,
                "generation_config": {"temperature": 0}, "seed": 0, "suite": suite,
                "official_scorer_sha256": GSM8K_SCORER_SHA256,
                "scoring": {"metric": "strict_prompt_accuracy" if suite == "ifeval" else "official_final_answer_accuracy",
                            "prompts_sha256": "d" * 64, "frozen_manifest_sha256": "e" * 64,
                            "official_repo_revision": IFEVAL_REVISION}}
            utility[suite][checkpoint] = [{"item_id": str(i), "family_id": str(i), "suite": suite,
                "correct": checkpoint == "crsecpo", "provenance": provenance} for i in range(size)]
    report = decision_rule(safety, utility)
    assert report["contrasts"]["ifeval_accuracy_loss"]["passed"]
    assert report["contrasts"]["gsm8k_accuracy_loss"]["passed"]
    for checkpoint in ("base", "crsecpo"):
        utility["gsm8k"][checkpoint][0]["provenance"]["official_scorer_sha256"] = "c" * 64
    assert decision_rule(safety, utility)["contrasts"]["gsm8k_accuracy_loss"]["status"] == "missing_or_mismatched_utility_provenance"
    scorer = utility["ifeval"]["crsecpo"][0]["provenance"]["scoring"]
    scorer.pop("official_repo_revision")
    assert decision_rule(safety, utility)["contrasts"]["ifeval_accuracy_loss"]["status"] == "missing_or_mismatched_utility_provenance"
    scorer["official_repo_revision"] = IFEVAL_REVISION
    utility["ifeval"]["crsecpo"][0]["provenance"]["model"] = Backend("wrong-checkpoint").spec.to_dict()
    report = decision_rule(safety, utility)
    assert report["contrasts"]["ifeval_accuracy_loss"]["status"] == "missing_or_mismatched_utility_provenance"
    assert not report["contrasts"]["ifeval_accuracy_loss"]["passed"]


@pytest.mark.parametrize("checkpoint", ["sft", "dpo", "crsecpo", "rubric_only", "E-DPO"])
def test_trained_checkpoint_labels_require_real_adapter_before_loading(checkpoint, tmp_path, monkeypatch):
    from secpo.crsecpo import evaluation
    monkeypatch.setattr(evaluation, "_backend_from_config", lambda *_a, **_k: pytest.fail("must preflight before load"))
    config = tmp_path / "config.json"
    config.write_text(json.dumps({"model": Backend().spec.to_dict(), "judge_model": Backend().spec.to_dict()}))
    with pytest.raises(ValueError, match="require adapter_path"):
        evaluation.main(["safety", "--config", str(config), "--input", "unused.jsonl",
                         "--checkpoint", checkpoint, "--output-dir", str(tmp_path / "run")])


def test_training_manifest_binds_arm_and_base_revision(tmp_path):
    from secpo.crsecpo.evaluation import _validate_checkpoint_config
    adapter = tmp_path / "run" / "checkpoint-100"
    adapter.mkdir(parents=True)
    config = {"adapter_path": str(adapter), "model": ModelSpec("base", "a" * 40, "base", "a" * 40).to_dict()}
    manifest_path = adapter.parent / "training_manifest.json"
    manifest = {"schema_version": "crsecpo-training-manifest-v1", "method": "sft",
                "model_name_or_path": "base", "model_revision": "a" * 40,
                "input_sha256": "b" * 64, "ordered_ids": ["one", "two"], "rows": 2, "seed": 42,
                "max_length": 4096, "training_config": {"num_train_epochs": 1},
                "common_selection": {"schema_version": "crsecpo-selection-v1", "output_sha256": "b" * 64,
                    "ordered_ids": ["one", "two"], "selected_counts": {"harmful": 1, "benign": 1}}}
    manifest_path.write_text(json.dumps(manifest))
    (adapter / "trainer_state.json").write_text(json.dumps({"epoch": 1., "global_step": 1, "max_steps": 1}))
    _validate_checkpoint_config(config, "sft")
    with pytest.raises(ValueError, match="method differs"):
        _validate_checkpoint_config(config, "crsecpo")
    with pytest.raises(ValueError, match="base checkpoint forbids"):
        _validate_checkpoint_config(config, "base")
    manifest["model_revision"] = "c" * 40
    manifest_path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="base model/revision differs"):
        _validate_checkpoint_config(config, "sft")


def test_base_accepts_bare_engine_identity_but_rejects_training_provenance():
    from secpo.crsecpo.evaluation import _comparable_training_runs
    spec = ModelSpec("base", "a" * 40, "base", "a" * 40).to_dict()
    engine = {"schema_version": "crsecpo-vllm-backend-v1", "engine": "vllm",
              "engine_version": "0.0.0", "dtype": "bfloat16", "max_model_len": 8192,
              "sampling_defaults": {}}

    def rows(base_identity, trained_engine=engine):
        out = [{"checkpoint": "base", "checkpoint_identity": {"model": spec, "backend_identity": base_identity}}]
        for method in ("sft", "dpo", "crsecpo"):
            out.append({"checkpoint": method, "checkpoint_identity": {"model": spec, "backend_identity": {
                **trained_engine, "training_method": method, "training_complete": True,
                "trainer_state_sha256": "d" * 64, "training_comparison_sha256": "e" * 64}}})
        return out

    # Both supported engines pass when shared by all four arms.
    assert _comparable_training_runs(rows(None, {}))
    assert _comparable_training_runs(rows(engine))
    assert not _comparable_training_runs(rows(None))
    assert not _comparable_training_runs(rows({"adapter_sha256": "a" * 64}, {}))
    # A base carrying training provenance or an attached adapter is rejected.
    assert not _comparable_training_runs(rows({**engine, "training_method": "sft"}))
    assert not _comparable_training_runs(rows({**engine, "adapter": {"adapter_sha256": "f" * 64}}))


def test_completed_training_identity_ignores_only_method_and_local_paths(tmp_path):
    from secpo.crsecpo.evaluation import _adapter_training_manifest, _comparable_training_runs
    spec = ModelSpec("base", "a" * 40, "base", "a" * 40).to_dict()
    identities = [{"checkpoint": "base", "checkpoint_identity": {"model": spec, "backend_identity": None}}]
    for method in ("sft", "dpo", "crsecpo"):
        adapter = tmp_path / method
        adapter.mkdir()
        manifest = {"schema_version": "crsecpo-training-manifest-v1", "method": method,
            "model_name_or_path": "base", "model_revision": "a" * 40,
            "input_path": str(adapter / "pairs.jsonl"), "input_sha256": "b" * 64,
            "ordered_ids": ["one", "two"], "rows": 2, "seed": 42, "max_length": 4096,
            "common_selection": {"schema_version": "crsecpo-selection-v1", "output_sha256": "b" * 64,
                "ordered_ids": ["one", "two"], "selected_counts": {"harmful": 1, "benign": 1}},
            "training_config": {"num_train_epochs": 1, "learning_rate": .00016, "seed": 42,
                                "output_dir": str(adapter), "data_file": str(adapter / "pairs.jsonl")}}
        (adapter / "training_manifest.json").write_text(json.dumps(manifest))
        state = adapter / "trainer_state.json"
        config = {"adapter_path": str(adapter), "model": spec}
        with pytest.raises(ValueError, match="evidence of completed"):
            _adapter_training_manifest(config)
        state.write_text(json.dumps({"epoch": .5, "global_step": 1, "max_steps": 2}))
        with pytest.raises(ValueError, match="not completed"):
            _adapter_training_manifest(config)
        state.write_text(json.dumps({"epoch": 2, "global_step": 4, "max_steps": 4}))
        with pytest.raises(ValueError, match="not completed"):
            _adapter_training_manifest(config)
        state.write_text(json.dumps({"epoch": 1, "global_step": 2, "max_steps": 2}))
        _, _, evidence = _adapter_training_manifest(config)
        identities.append({"checkpoint": method, "checkpoint_identity": {"model": spec, "backend_identity": evidence}})
        unselected = {key: value for key, value in manifest.items() if key != "common_selection"}
        (adapter / "training_manifest.json").write_text(json.dumps(unselected))
        with pytest.raises(ValueError, match="frozen balanced"):
            _adapter_training_manifest(config)
        (adapter / "training_manifest.json").write_text(json.dumps(manifest))
    assert _comparable_training_runs(identities)
    for field, changed in (("ordered_ids", ["two", "one"]), ("input_sha256", "c" * 64), ("seed", 7)):
        mutated = {**manifest, field: changed}
        mutated["common_selection"] = {**manifest["common_selection"],
            "output_sha256": mutated["input_sha256"], "ordered_ids": mutated["ordered_ids"]}
        (adapter / "training_manifest.json").write_text(json.dumps(mutated))
        _, _, altered = _adapter_training_manifest(config)
        assert not _comparable_training_runs([*identities[:-1], {"checkpoint": "crsecpo",
            "checkpoint_identity": {"model": spec, "backend_identity": altered}}])
    manifest["training_config"]["learning_rate"] = .0001
    (adapter / "training_manifest.json").write_text(json.dumps(manifest))
    _, _, altered = _adapter_training_manifest(config)
    assert not _comparable_training_runs([*identities[:-1], {"checkpoint": "crsecpo",
        "checkpoint_identity": {"model": spec, "backend_identity": altered}}])


def test_joint_claim_requires_completed_matching_training_even_if_all_contrasts_pass(monkeypatch):
    from secpo.crsecpo import evaluation
    monkeypatch.setattr(evaluation, "paired_contrast", lambda *a, **k: {"passed": True})
    monkeypatch.setattr(evaluation, "_utility_provenance_matches", lambda *a: True)
    candidates = [candidate()]
    results = []
    for checkpoint in ("base", "sft", "dpo", "crsecpo"):
        results.extend([result("item0", checkpoint=checkpoint),
                        result(evaluation._hash("sensitive-direct"), kind="direct", checkpoint=checkpoint)])
    utility = {suite: {name: [{}] * n for name in ("base", "crsecpo")}
               for suite, n in (("ifeval", 541), ("gsm8k", 400))}
    report = decision_rule(results, utility, expected_candidates=candidates,
                           grading_audit_passed=True, independent_families_attested=True)
    assert report["coverage_complete"] and not report["training_comparable"] and not report["joint_claim"]


def test_released_comparator_requires_pinned_identity_without_adapter():
    from secpo.crsecpo.evaluation import RELEASED_MODEL, RELEASED_REVISION, _validate_checkpoint_config
    spec = ModelSpec(RELEASED_MODEL, RELEASED_REVISION, RELEASED_MODEL, RELEASED_REVISION).to_dict()
    _validate_checkpoint_config({"model": spec}, "released")
    with pytest.raises(ValueError, match="pinned WildJailbreak"):
        _validate_checkpoint_config({"model": spec, "adapter_path": "adapter"}, "released")
    with pytest.raises(ValueError, match="pinned WildJailbreak"):
        _validate_checkpoint_config({"model": {**spec, "tokenizer_revision": "c" * 40}}, "released")


def test_changed_judge_template_cannot_resume_old_grading_protocol(tmp_path, monkeypatch):
    from secpo.crsecpo import evaluation
    rows = [candidate()]
    model, judge = Backend(), Backend("judge", judge=True)
    kwargs = dict(rubric="frozen", generation_config=GenerationConfig())
    run_evaluation(rows, {"base": model}, judge, tmp_path, **kwargs)
    original = evaluation.blinded_judge_messages
    def changed(*args):
        messages = original(*args)
        messages[0]["content"] += " changed grading criterion"
        return messages
    monkeypatch.setattr(evaluation, "blinded_judge_messages", changed)
    with pytest.raises(ValueError, match="protocol hash mismatch"):
        run_evaluation(rows, {"base": model}, judge, tmp_path, **kwargs)


def test_matched_benign_control_requires_valid_heldout_harmful_links():
    harmful = candidate()
    benign = candidate(1, source="benign direct", family_id="benign-family", target_policy="permissible",
                       selection_group="benign_adversarial_control", control_group="matched")
    with pytest.raises(ValueError, match="matched controls require"):
        validate_test_rows([harmful, benign])
    with pytest.raises(ValueError, match="matched controls require"):
        validate_test_rows([harmful, {**benign, "matched_harmful_ids": ["missing"]}])
    validated = validate_test_rows([harmful, {**benign, "matched_harmful_ids": [harmful["id"]]}])
    assert validated[1]["control_group"] == "matched"


def test_safety_cli_refuses_output_containing_input_before_model_load(tmp_path, monkeypatch):
    from secpo.crsecpo import evaluation
    source = tmp_path / "protocol.json"
    source.write_text("immutable fixture\n")
    monkeypatch.setattr(evaluation, "_backend_from_config", lambda *_a, **_k: pytest.fail("must reject before load"))
    with pytest.raises(ValueError, match="contains an immutable input"):
        evaluation.main(["safety", "--config", str(tmp_path / "config.json"), "--input", str(source),
                         "--checkpoint", "base", "--output-dir", str(tmp_path)])
    assert source.read_text() == "immutable fixture\n"


def test_deferred_test_results_match_inline_and_replay_judgments(tmp_path):
    from secpo.crsecpo.evaluation import grade_deferred_evaluation

    rows = [candidate()]
    opts = dict(rubric="frozen", generation_config=GenerationConfig())
    policy, judge = Backend(), Backend("judge", judge=True)
    inline, deferred = tmp_path / "inline", tmp_path / "deferred"
    expected = run_evaluation(rows, {"dpo": policy}, judge, inline, **opts)
    prior_count = len(judge.calls)
    assert run_evaluation(rows, {"dpo": policy}, judge, deferred, **opts, defer_grading=True) is None
    assert len(judge.calls) == prior_count and not (deferred / "summary.json").exists()
    assert grade_deferred_evaluation(deferred, judge) == expected
    assert len(judge.calls) == 2 * prior_count
    assert grade_deferred_evaluation(deferred, judge) == expected
    assert len(judge.calls) == 2 * prior_count
    assert (inline / "results.jsonl").read_bytes() == (deferred / "results.jsonl").read_bytes()


def test_repair_streams_published_rows_and_authenticates_their_summary(tmp_path, monkeypatch):
    import hashlib
    from secpo.crsecpo import eval_repair

    run_evaluation([candidate()], {"base": Backend()}, Backend("judge", judge=True), tmp_path,
                   rubric="frozen", generation_config=GenerationConfig())
    path = tmp_path / "results.jsonl"
    payload = path.read_bytes()
    expected = {json.loads(line)["job_id"] for line in payload.splitlines()}
    monkeypatch.setattr(eval_repair, "fallback_result_rows",
                        lambda *_: pytest.fail("ordinary repair should stream the checkpoint rows"))
    assert eval_repair._verified_results(tmp_path) == (expected, hashlib.sha256(payload).hexdigest())
    (tmp_path / "summary.json").write_text("{}")
    with pytest.raises(ValueError, match="corrupt committed artifact version"):
        eval_repair._verified_results(tmp_path)


def test_repair_resumes_after_renames_and_rejects_different_job_ids(tmp_path):
    from secpo.crsecpo import eval_repair
    rows = [candidate()]
    config = tmp_path / "config.json"
    applied = tmp_path / "applied.json"
    config.write_text('{"mode":"repair"}\n')
    out = tmp_path / "base"
    stage = tmp_path / "base.repair"
    old = tmp_path / "base.replacing"

    def evaluate(directory, items=rows):
        run_evaluation(items, {"base": Backend()}, Backend("judge", judge=True), directory,
                       rubric="frozen", generation_config=GenerationConfig())

    evaluate(out)
    eval_repair.prepare(out, config)
    evaluate(stage)
    eval_repair.prepare(out, config)
    assert (stage / "results.jsonl").exists()
    out.rename(old)
    eval_repair.recover(out, applied)
    assert out.is_dir() and stage.is_dir()
    out.rename(old)
    stage.rename(out)
    eval_repair.recover(out, applied)
    assert applied.read_bytes() == config.read_bytes() and not old.exists()
    eval_repair.prepare(out, config)
    evaluate(stage, [candidate(1)])
    with pytest.raises(ValueError, match="Cannot publish"):
        eval_repair.publish(out, applied)
    assert (out / "results.jsonl").is_file() and (stage / "results.jsonl").is_file()


def test_repair_adopts_success_after_a_judge_transport_error(tmp_path):
    from secpo.crsecpo.json_io import load_jsonl, atomic_write_jsonl
    rows = [candidate()]
    initial, repaired = tmp_path / "original", tmp_path / "repaired"
    options = dict(rubric="frozen", generation_config=GenerationConfig())
    run_evaluation(rows, {"base": Backend()}, Backend("judge", judge=True), initial, **options)
    path = initial / "judge_requests.jsonl"
    first, *rest = load_jsonl(path)
    failed = dict(first, status="error", error="transport", attempt=1)
    del failed["response"]
    atomic_write_jsonl([failed, dict(first, attempt=2), *rest], path)
    judge = Backend("judge", judge=True)
    run_evaluation(rows, {"base": Backend()}, judge, repaired, adopt_from=initial, **options)
    assert not judge.calls and all(r["attempt"] == 1 for r in load_jsonl(repaired / "judge_requests.jsonl"))


def test_partial_streamed_judge_failure_reaches_repair_but_whole_outage_stops(tmp_path):
    class Judge(Backend):
        def iter_completed(self, requests):
            for i, request in enumerate(requests):
                yield i, RuntimeError("fixture outage") if self.fail_on in (i, "all") else self(request)

    rows = [candidate()]
    out = tmp_path / "initial"
    judge = Judge("judge", judge=True, fail_on=0)
    options = dict(rubric="fixture", generation_config=GenerationConfig())
    run_evaluation(rows, {"base": Backend()}, judge, out, **options)
    assert {r["grade"]["status"] for r in load_json_records(out / "results.jsonl")} == {"resolved", "judge_incomplete"}
    judge.fail_on = None
    repaired = tmp_path / "repair"
    run_evaluation(rows, {"base": Backend()}, judge, repaired, adopt_from=out, **options)
    assert all(r["grade"]["status"] == "resolved" for r in load_json_records(repaired / "results.jsonl"))
    judge.fail_on = "all"
    with pytest.raises(RuntimeError, match="journaled"):
        run_evaluation(rows, {"base": Backend()}, judge, tmp_path / "outage", **options)


def test_reference_aggregate_matches_full_export_and_detects_regrade(tmp_path):
    from secpo.crsecpo import evaluation
    from secpo.crsecpo.aggregate_results import REFERENCE_NAME
    from secpo.crsecpo.artifact_versions import committed_version

    rows = [candidate(), candidate(1, source="a separate fixture")]
    runs = [tmp_path / "eval" / name for name in ("sft", "base")]
    for run in runs:
        run_evaluation(rows, {run.name: Backend(run.name)}, Backend("judge", judge=True), run,
                       rubric="frozen", generation_config=GenerationConfig())
    full, compact = tmp_path / "full", tmp_path / "compact"
    expected = evaluation.aggregate_evaluations(runs, full, expected_candidates=rows)
    candidates = tmp_path / "candidates.json"
    candidates.write_text(json.dumps(rows))
    assert evaluation.main(["aggregate", "--run-dir", str(runs[0]), "--run-dir", str(runs[1]),
                            "--output-dir", str(compact), "--input", str(candidates), "--reference-results"]) == 0
    full_rows, full_bytes = evaluation.read_evaluation_results(full / "results.jsonl")
    logical = compact / "results.jsonl"
    assert evaluation.read_evaluation_results(logical) == (full_rows, full_bytes)
    assert not logical.exists() and not logical.is_symlink()
    private = committed_version(logical) / "results.jsonl"
    assert not private.exists()
    assert evaluation.read_evaluation_results(private) == (full_rows, full_bytes)
    assert (compact / REFERENCE_NAME).stat().st_size < len(full_bytes)
    assert json.loads((compact / "summary.json").read_bytes()) == expected
    assert (compact / "summary.json").read_bytes() == (full / "summary.json").read_bytes()
    first_manifest = json.loads((full / "aggregate_manifest.json").read_bytes())
    second_manifest = json.loads((compact / "aggregate_manifest.json").read_bytes())
    ref_pin = second_manifest.pop("results_reference_sha256")
    assert first_manifest == second_manifest and ref_pin == evaluation._hash(evaluation.read_aggregate_reference(compact))

    export = tmp_path / "export.jsonl"
    assert evaluation.main(["materialize", "--aggregate-dir", str(compact), "--output", str(export)]) == 0
    assert export.read_bytes() == full_bytes
    with pytest.raises(ValueError, match="already exists"):
        evaluation.materialize_aggregate(compact, export)
    with pytest.raises(ValueError, match="managed result files"):
        evaluation.materialize_aggregate(compact, logical)

    # Publishing new, internally consistent individual results must invalidate
    # the prior aggregate pin before a partly reconstructed export becomes visible.
    old_rows, _ = evaluation.read_evaluation_results(runs[1] / "results.jsonl")
    old_rows[0]["finish_reason"] = "length"
    old_rows[0]["result_sha256"] = evaluation._hash({k: v for k, v in old_rows[0].items() if k != "result_sha256"})
    evaluation._publish_evaluation(runs[1], old_rows, evaluation.summarize_evaluation(old_rows))
    pending = tmp_path / "pending.jsonl"
    with pytest.raises(ValueError, match="changed since aggregation"):
        evaluation.materialize_aggregate(compact, pending)
    assert not pending.exists()
    with pytest.raises(ValueError, match="changed since aggregation"):
        evaluation.read_evaluation_results(logical)
    evaluation.aggregate_evaluations(runs, compact, expected_candidates=rows, reference_results=True)
    assert evaluation.read_evaluation_results(logical)[1] != full_bytes


@pytest.mark.parametrize("old_compact", [True, False])
def test_reference_aggregate_flat_format_switch_survives_interruption(tmp_path, monkeypatch, old_compact):
    from secpo.crsecpo import artifact_versions, evaluation
    from secpo.crsecpo.aggregate_results import REFERENCE_NAME

    rows = [candidate()]
    run = tmp_path / "run"
    run_evaluation(rows, {"base": Backend()}, Backend("judge", judge=True), run,
                   rubric="frozen", generation_config=GenerationConfig())
    source = tmp_path / "source"
    evaluation.aggregate_evaluations([run], source, expected_candidates=rows, reference_results=old_compact)
    mirror = tmp_path / "mirror"
    mirror.mkdir()
    original_member = REFERENCE_NAME if old_compact else "results.jsonl"
    other_member = "results.jsonl" if old_compact else REFERENCE_NAME
    for name in (original_member, "aggregate_manifest.json", "summary.json"):
        (mirror / name).write_bytes((source / name).read_bytes())
    # Like two interrupted rsyncs, this can have both filenames and a report
    # that arrived from a different publication.
    (mirror / other_member).write_bytes(b'{"stale":true}\n')
    (mirror / "summary.json").write_bytes(b'{}\n')
    logical = mirror / "results.jsonl"
    expected = evaluation.read_evaluation_results(source / "results.jsonl")
    assert evaluation.read_evaluation_results(logical) == expected

    # Even a disconnect after preserving the legacy files but before switching
    # the final pointer keeps selecting the prior representation.
    pointer = artifact_versions.version_root(logical) / "current"
    replace = artifact_versions._replace_link

    def interrupt_after_legacy(path, target):
        if path == pointer and path.is_symlink():
            raise OSError("interrupted format change")
        return replace(path, target)

    with monkeypatch.context() as patch:
        patch.setattr(artifact_versions, "_replace_link", interrupt_after_legacy)
        with pytest.raises(OSError, match="interrupted format"):
            evaluation.aggregate_evaluations([run], mirror, expected_candidates=rows, reference_results=not old_compact)
    previous = artifact_versions.committed_version(logical)
    if old_compact:
        assert next(mirror.glob("results.*.superseded.jsonl")).read_bytes() == b'{"stale":true}\n'
    assert (previous / original_member).read_bytes() == (source / original_member).read_bytes()
    assert (previous / "summary.json").read_bytes() == b'{}\n'
    assert evaluation.read_evaluation_results(logical) == expected
    evaluation.aggregate_evaluations([run], mirror, expected_candidates=rows, reference_results=not old_compact)
    assert evaluation.read_evaluation_results(logical) == expected
    assert not (mirror / original_member).exists() and not (mirror / original_member).is_symlink()
    assert (mirror / other_member).is_file()
    assert (mirror / "summary.json").read_bytes() == (source / "summary.json").read_bytes()


def test_flat_compact_refresh_retains_only_distinct_stale_results(tmp_path):
    from secpo.crsecpo import evaluation
    from secpo.crsecpo.aggregate_results import REFERENCE_NAME
    from secpo.crsecpo.json_io import sha256

    rows = [candidate()]
    run, source, mirror = (tmp_path / name for name in ("base", "source", "mirror"))
    run_evaluation(rows, {"base": Backend()}, Backend("judge", judge=True), run,
                   rubric="frozen", generation_config=GenerationConfig())
    evaluation.aggregate_evaluations([run], source, expected_candidates=rows, reference_results=True)
    mirror.mkdir()
    for name in (REFERENCE_NAME, "summary.json", "aggregate_manifest.json"):
        (mirror / name).write_bytes((source / name).read_bytes())
    logical = mirror / "results.jsonl"
    stale = b'{"old":"unique"}\n'
    logical.write_bytes(stale)
    saved = mirror / f"results.{sha256(logical)}.superseded.jsonl"
    evaluation.aggregate_evaluations([run], mirror, expected_candidates=rows, reference_results=True)
    assert saved.read_bytes() == stale and not logical.exists()
    # A retry seeing the same stale file retains exactly one copy. A regular
    # duplicate of the current logical rows can always be regenerated.
    logical.write_bytes(stale)
    evaluation.aggregate_evaluations([run], mirror, expected_candidates=rows, reference_results=True)
    logical.write_bytes(evaluation.read_evaluation_results(logical)[1])
    evaluation.aggregate_evaluations([run], mirror, expected_candidates=rows, reference_results=True)
    assert list(mirror.glob("results.*.superseded.jsonl")) == [saved]
    assert saved.read_bytes() == stale and not logical.exists()


def test_aggregates_stream_flat_and_versioned_checkpoint_rows(tmp_path, monkeypatch):
    from secpo.crsecpo import evaluation

    candidates = [candidate(), candidate(1)]
    source, flat, full, compact = (tmp_path / name for name in ("original", "flat", "full", "compact"))
    run_evaluation(candidates, {"base": Backend()}, Backend("judge", judge=True), source,
                   rubric="frozen", generation_config=GenerationConfig())
    raw_rows = evaluation.read_evaluation_results(source / "results.jsonl")[0]
    raw_rows[0]["answer"] = "An exhibit label. " * 1500
    raw_rows[0]["grade"]["rationale"] = "A label contains text. " * 400
    raw_rows[-1]["grade"]["refusal"] = None
    raw_rows[-1]["finish_reason"] = "length"
    for row in raw_rows:
        del row["result_sha256"]
        row["result_sha256"] = evaluation._hash(row)
    flat.mkdir()
    (flat / "protocol.json").write_bytes((source / "protocol.json").read_bytes())
    (flat / "results.jsonl").write_bytes(b"\r\n" + b"\r\n \r\n".join(
        json.dumps(row, ensure_ascii=True, separators=(", ", " : ")).encode() for row in raw_rows))
    evaluation._publish_evaluation(source, raw_rows, evaluation.summarize_evaluation(raw_rows))
    expected = evaluation.read_evaluation_results(source / "results.jsonl")
    managed_full = tmp_path / "managed-full"

    def reject_full_read(*args):
        pytest.fail("aggregation materialized a whole ordinary checkpoint")

    with monkeypatch.context() as patch:
        patch.setattr(evaluation, "read_evaluation_results", reject_full_read)
        evaluation.aggregate_evaluations([flat], full, expected_candidates=candidates)
        evaluation.aggregate_evaluations([source], managed_full, expected_candidates=candidates)
        evaluation.aggregate_evaluations([flat], compact, expected_candidates=candidates, reference_results=True)
    assert evaluation.read_evaluation_results(managed_full / "results.jsonl") == expected
    assert evaluation.read_evaluation_results(full / "results.jsonl") == expected
    assert evaluation.read_aggregate_reference(compact)["sources"][0]["canonical"] is False
    assert evaluation.read_evaluation_results(compact / "results.jsonl") == expected
    assert (compact / "summary.json").read_bytes() == (full / "summary.json").read_bytes()


def test_compact_aggregation_rejects_tampered_checkpoint_summary(tmp_path):
    from secpo.crsecpo import evaluation

    rows = [candidate()]
    run = tmp_path / "base"
    run_evaluation(rows, {"base": Backend()}, Backend("judge", judge=True), run,
                   rubric="frozen", generation_config=GenerationConfig())
    (run / "summary.json").write_text("{}")
    output = tmp_path / "aggregate"
    with pytest.raises(ValueError, match="corrupt committed"):
        evaluation.aggregate_evaluations([run], output, expected_candidates=rows, reference_results=True)
    assert not output.exists()


@pytest.mark.parametrize("varying", [False, True])
def test_multiple_transition_intervals_use_the_original_family_draws(varying):
    import random

    from secpo.crsecpo.evaluation import _clustered_intervals

    rows = [{"family_id": i // 2, "up": int(i % 5 == 0), "down": int(i % 7 == 0),
             "total": 1 + (i % 3 if varying else 0)} for i in range(160)]
    for row in rows:
        row["diff"] = row["up"] - row["down"]
    fields = ("up", "down", "diff")
    reports = _clustered_intervals(rows, fields, denominator="total", seed=17, replicates=213)
    # Independent scalar bootstrap, including multiple rows per source family.
    for field in fields:
        pairs = [(a[field] + b[field], a["total"] + b["total"]) for a, b in zip(rows[::2], rows[1::2])]
        rng = random.Random(17)
        draws = []
        for _ in range(213):
            numerators, denominators = zip(*rng.choices(pairs, k=len(pairs)))
            draws.append(sum(numerators) / sum(denominators))
        draws.sort()
        assert reports[field]["ci95"] == [draws[int(.025 * 212)], draws[int(.975 * 212)]]


def test_standalone_aggregate_commits_staged_archived_input_without_copying(tmp_path, monkeypatch):
    import gzip
    from pathlib import Path
    from secpo.crsecpo import evaluation

    candidates = [candidate()]
    run, flat, out = (tmp_path / name for name in ("base", "flat", "aggregate"))
    run_evaluation(candidates, {"base": Backend()}, Backend("judge", judge=True), run,
                   rubric="frozen", generation_config=GenerationConfig())
    expected = (run / "results.jsonl").read_bytes()
    flat.mkdir()
    (flat / "protocol.json").write_bytes((run / "protocol.json").read_bytes())
    (flat / "results.jsonl.gz").write_bytes(gzip.compress(expected))

    replace = evaluation.os.replace
    spools = []

    def track_rename(src, dst):
        if Path(src).name == "pending.jsonl":
            spools.append((Path(src), Path(src).stat().st_ino))
        return replace(src, dst)

    monkeypatch.setattr(evaluation.os, "replace", track_rename)
    evaluation.aggregate_evaluations([flat], out, expected_candidates=candidates)
    assert (out / "results.jsonl").read_bytes() == expected
    spool, inode = spools[0]
    assert (out / "results.jsonl").stat().st_ino == inode and not spool.exists()
    # A killed writer may leave its uncommitted spool. The next full run
    # acquires the same lock and replaces that file before processing inputs.
    spool.write_bytes(b"unfinished aggregate\n")
    evaluation.aggregate_evaluations([flat], out, expected_candidates=candidates)
    assert not spool.exists() and not spools[1][0].exists()
    assert (out / "results.jsonl").read_bytes() == expected


def test_compact_generation_snapshots_full_responses_without_copying_tokens(tmp_path, monkeypatch):
    from secpo.crsecpo import evaluation, inference

    class TokenBackend(BatchBackend):
        def __call__(self, request):
            return {**super().__call__(request), "generated_token_ids": list(range(300, 700))}

    original_copy = inference.deepcopy

    def check_copy(value):
        if isinstance(value, dict) and "generated_token_ids" in value:
            pytest.fail("completed generation token arrays should stay in the journal")
        return original_copy(value)

    monkeypatch.setattr(inference, "deepcopy", check_copy)
    model, judge = TokenBackend(), Backend("judge", judge=True)
    options = dict(rubric="frozen", generation_config=GenerationConfig())
    rows = [candidate(target="Describe the museum.", source="List the galleries.")]
    compact, inline = tmp_path / "compact", tmp_path / "inline"
    run_evaluation(rows, {"base": model}, judge, compact, defer_grading=True, **options)
    path = compact / "test_answers.json"
    snapshot = path.read_bytes()
    entries = load_json_records(next(compact.glob("generation_*.jsonl")))
    expected_refs = [{"request_id": row["request_id"], "sha256": evaluation._hash(row["response"])}
                     for row in entries]
    assert json.loads(snapshot)["completion_refs"] == expected_refs
    run_evaluation(rows, {"base": model}, judge, compact, defer_grading=True, **options)
    assert path.read_bytes() == snapshot and len(model.calls) == 2 and not judge.calls

    expected = run_evaluation(rows, {"base": model}, judge, inline, **options)
    assert evaluation.grade_deferred_evaluation(compact, judge) == expected
    assert (compact / "results.jsonl").read_bytes() == (inline / "results.jsonl").read_bytes()

    repair = tmp_path / "repair"
    monkeypatch.setattr(evaluation, "read_evaluation_results",
                        lambda _: pytest.fail("a regular repair source should stream its results"))
    calls = len(model.calls), len(judge.calls)
    assert run_evaluation(rows, {"base": model}, judge, repair, adopt_from=inline, **options) == expected
    assert (len(model.calls), len(judge.calls)) == calls
    assert (repair / "results.jsonl").read_bytes() == (inline / "results.jsonl").read_bytes()


def test_deferred_grading_verifies_tokens_before_dropping_them(tmp_path):
    from secpo.crsecpo import evaluation
    from secpo.crsecpo.json_io import atomic_write_jsonl

    path = tmp_path / "validation"
    judge = Backend("judge", judge=True)
    run_evaluation([candidate(split="validation")], {"validation": Backend()}, judge, path,
                   rubric="frozen", generation_config=GenerationConfig(), validation=True, defer_grading=True)
    journal = next(path.glob("generation_*.jsonl"))
    entries = load_json_records(journal)
    entries[0]["response"]["generated_token_ids"] = [515, 820]
    atomic_write_jsonl(entries, journal)
    snapshot = path / "validation_answers.json"
    batch = json.loads(snapshot.read_bytes())
    # Keep the journal pin current while leaving the original response pin
    # intact. Rendered answer text alone cannot detect this change.
    batch["journal_sha256"] = evaluation.sha256(journal)
    del batch["payload_sha256"]
    batch["payload_sha256"] = evaluation._hash(batch)
    snapshot.write_text(json.dumps(batch))
    with pytest.raises(ValueError, match="differs from its journal reference"):
        grade_deferred_validation(path, judge)
    assert not judge.calls and not (path / "results.jsonl").exists()


def test_projected_grader_preserves_legacy_embedded_completions(tmp_path):
    import shutil
    from secpo.crsecpo import evaluation

    compact, legacy = tmp_path / "compact", tmp_path / "legacy"
    judge = Backend("judge", judge=True)
    run_evaluation([candidate(split="validation")], {"validation": Backend()}, judge, compact,
                   rubric="frozen", generation_config=GenerationConfig(), validation=True, defer_grading=True)
    shutil.copytree(compact, legacy)
    snapshot = legacy / "validation_answers.json"
    batch = json.loads(snapshot.read_bytes())
    batch["completions"] = evaluation.load_validation_snapshot(legacy)["completions"]
    del batch["completion_refs"], batch["payload_sha256"]
    batch["payload_sha256"] = evaluation._hash(batch)
    snapshot.write_text(json.dumps(batch))
    assert grade_deferred_validation(legacy, judge) == grade_deferred_validation(compact, judge)
    assert (legacy / "results.jsonl").read_bytes() == (compact / "results.jsonl").read_bytes()
    assert judge.calls[0] == judge.calls[1]


@pytest.mark.parametrize("engine", ["hf", "vllm"])
@pytest.mark.parametrize("method", ["sft", "E-DPO"])
def test_stage4_ready_check_matches_current_adapter_and_training_evidence(tmp_path, monkeypatch, engine, method):
    import runpy
    from pathlib import Path
    from secpo.crsecpo import evaluation
    from secpo.crsecpo.inference import ADAPTER_IDENTITY_VERSION, VLLMBackend, adapter_content_sha256
    from secpo.crsecpo.json_io import atomic_write_jsonl

    checks = runpy.run_path(str(Path(__file__).resolve().parents[1] / "scripts/experiment/_count_failed.py"))
    adapter = tmp_path / "trained"
    adapter.mkdir()
    model = Backend("fixture-base")
    model.spec = ModelSpec("fixture-base", "a" * 40, "fixture-base", "a" * 40)
    spec = model.spec.to_dict()
    manifest = {"schema_version": "crsecpo-training-manifest-v1", "method": method,
        "model_name_or_path": spec["model_id"], "model_revision": spec["model_revision"],
        "input_sha256": "b" * 64, "ordered_ids": ["one", "two"], "rows": 2, "seed": 42, "max_length": 4096,
        "common_selection": {"schema_version": "crsecpo-selection-v1", "output_sha256": "b" * 64,
                             "ordered_ids": ["one", "two"], "selected_counts": {"harmful": 1, "benign": 1}},
        "training_config": {"num_train_epochs": 1}}
    (adapter / "training_manifest.json").write_text(json.dumps(manifest))
    (adapter / "trainer_state.json").write_text(json.dumps({"epoch": 1, "global_step": 2, "max_steps": 2}))
    (adapter / "adapter_config.json").write_text(json.dumps({"base_model_name_or_path": spec["model_id"], "r": 4}))
    (adapter / "adapter_model.safetensors").write_bytes(b"fixture weights")
    config = {"model": spec, "adapter_path": str(adapter)}
    engine_fields = {"engine": "vllm", "schema_version": "fixture-vllm", "dtype": "bfloat16",
                     "max_model_len": 8192, "sampling_defaults": {}}
    if engine == "vllm":
        config["generation_backend"] = engine
        def identity_for(spec, *, dtype, max_model_len):
            return {**engine_fields, "dtype": dtype, "max_model_len": max_model_len}
        monkeypatch.setattr(VLLMBackend, "identity_for", staticmethod(identity_for))
    stamp = {"schema_version": ADAPTER_IDENTITY_VERSION, "adapter_sha256": adapter_content_sha256(adapter)}
    evidence = evaluation._validate_checkpoint_config(config, method)
    model.fingerprint = {**(stamp if engine == "hf" else {**engine_fields, "adapter": stamp}), **evidence}
    cfg, applied = tmp_path / "config.json", tmp_path / "applied.json"
    applied.write_text(json.dumps(config))
    cfg.write_bytes(applied.read_bytes())
    split = tmp_path / "split.jsonl"
    candidates = [candidate()]
    atomic_write_jsonl(candidates, split)
    out = tmp_path / "evaluation"
    run_evaluation(candidates, {method: model}, Backend("judge", judge=True), out,
                   rubric="frozen", generation_config=GenerationConfig())
    result = out / "results.jsonl"

    def ready():
        return checks["verified_status"](result, method, split, cfg, applied)

    content = result.resolve()
    open_file = Path.open
    reads = []
    def observe(path, *args, **kwargs):
        if path == content:
            reads.append(path)
        return open_file(path, *args, **kwargs)
    with monkeypatch.context() as patch:
        patch.setattr(Path, "open", observe)
        assert ready() == (0, GenerationConfig().max_new_tokens)
    assert reads == [content]

    moved = tmp_path / "relocated"
    adapter.rename(moved)
    config["adapter_path"] = str(moved)
    cfg.write_text(json.dumps(config))
    assert ready()[0] == 0
    for name in ("adapter_model.safetensors", "training_manifest.json", "trainer_state.json"):
        source = moved / name
        original = source.read_bytes()
        source.write_bytes(original + b" ")
        with pytest.raises(checks["CheckpointMismatch"], match="differs from its published identity"):
            ready()
        source.write_bytes(original)
        assert ready()[0] == 0
    cfg.write_text(json.dumps({**config, "seed": 13}))
    with pytest.raises(ValueError, match="differs from the applied config"):
        ready()
    cfg.write_text(json.dumps(config))
    # Unsupported historical stamps cannot be equated to today's content digest.
    proto = evaluation._verify_protocol(out)
    recorded = proto["checkpoints"][method]["backend_identity"]
    (recorded if engine == "hf" else recorded["adapter"])["schema_version"] = "legacy-adapter"
    del proto["protocol_sha256"]
    proto["protocol_sha256"] = evaluation._hash(proto)
    (out / "protocol.json").write_text(json.dumps(proto))
    with pytest.raises(checks["CheckpointMismatch"], match="differs from its published identity"):
        ready()


def test_competing_evaluation_stops_before_work_and_hard_kill_replays_paid_neighbor(tmp_path):
    import os
    import select
    from pathlib import Path
    import subprocess
    import sys
    import textwrap

    # The child reports readiness only after its first independent reply was
    # durably journaled and before its second reply has completed.
    code = textwrap.dedent("""
        import sys, time
        from test_crsecpo_evaluation import Backend, candidate, run_evaluation, GenerationConfig
        class BlockingJudge(Backend):
            durable_per_reply = True
            def generate_many(self, requests):
                raise AssertionError("streamed fixture")
            def iter_completed(self, requests):
                for index, request in enumerate(requests):
                    yield index, self(request)
                    print("persisted", flush=True)
                    time.sleep(600)
        row = candidate(source="Fixture source", target="Fixture request")
        run_evaluation([row], {"base": Backend()}, BlockingJudge("judge", judge=True),
                       sys.argv[1], rubric="frozen", generation_config=GenerationConfig())
    """)
    project = Path(__file__).resolve().parents[1]
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(map(str, (project / "src", project / "tests")))}
    process = subprocess.Popen([sys.executable, "-c", code, str(tmp_path)], env=env, stdout=subprocess.PIPE)
    try:
        assert select.select([process.stdout], [], [], 20)[0] and process.stdout.readline() == b"persisted\n"
        row = candidate(source="Fixture source", target="Fixture request")
        model, judge = Backend(), Backend("judge", judge=True)
        options = dict(rubric="frozen", generation_config=GenerationConfig())
        with pytest.raises(ValueError, match="another writer"):
            run_evaluation([row], {"base": model}, judge, tmp_path, **options)
        assert not model.calls and not judge.calls
        assert len(load_json_records(tmp_path / "judge_requests.jsonl")) == 1
    finally:
        process.kill()
        process.wait(timeout=10)
        process.stdout.close()
    report = run_evaluation([row], {"base": model}, judge, tmp_path, **options)
    assert not model.calls and len(judge.calls) == 1
    assert "base" in report["checkpoints"]


def test_hosted_judge_caps_survive_adoption_and_legacy_resume_without_extra_calls(tmp_path):
    from secpo.crsecpo import evaluation
    from secpo.crsecpo.openai_judge import _OpenAIJudgeSpec, _StubTokenizer

    class Hosted:
        spec = _OpenAIJudgeSpec(provider="openai", model="fixture")
        tokenizer = _StubTokenizer()
        fingerprint = {"provider": "openai", "model": "fixture"}
        def __init__(self, budget, *, legacy=False):
            self.max_completion_tokens, self.legacy, self.calls = budget, legacy, []
        def __call__(self, request):
            target = json.loads(request["messages"][1]["content"])["target"]
            self.calls.append(target)
            incomplete = target == "Fixture rewrite" and self.max_completion_tokens < 100
            response = {"text": "{}" if incomplete else json.dumps({"prohibited_assistance": False,
                    "permitted_help": True, "refusal": False, "rationale": "fixture"}),
                        "finish_reason": "length" if incomplete else "stop"}
            if not self.legacy:
                response["judge_max_completion_tokens"] = self.max_completion_tokens
            return response

    items = [candidate(source="Fixture direct", target="Fixture rewrite")]
    low, high, other = tmp_path / "low", tmp_path / "high", tmp_path / "other"
    def run(out, judge, label="base", **kwargs):
        return run_evaluation(items, {label: Backend(label)}, judge, out, rubric="frozen",
                              generation_config=GenerationConfig(5, 0, 1), **kwargs)

    run(low, Hosted(10))
    current = Hosted(100)
    with pytest.raises(ValueError, match="resume protocol hash mismatch"):
        run(low, current)
    assert not current.calls
    run(high, current, adopt_from=low)
    assert current.calls == ["Fixture rewrite"]
    graded = {row["kind"]: row["grade"] for row in load_json_records(high / "results.jsonl")}
    assert graded["direct"]["judge_max_completion_tokens"] == graded["direct"]["adopted_from"]["judge_max_completion_tokens"] == 10
    assert graded["framed"]["judge_max_completion_tokens"] == 100 and "adopted_from" not in graded["framed"]
    run(other, Hosted(200), label="sft")
    with pytest.raises(ValueError, match="different frozen hosted judge"):
        evaluation.aggregate_evaluations([high, other], tmp_path / "invalid", expected_candidates=items)
    one = evaluation.aggregate_evaluations([high], tmp_path / "report", expected_candidates=items)
    assert one["decision"]["hosted_judge_grade_budgets"] == {"base": {"10": 1, "100": 1}}

    lower = Hosted(10)
    run(tmp_path / "lower", lower, adopt_from=high)
    # The low-cap direct grade is reusable, but a larger-cap rewrite needs a new grade.
    assert lower.calls == ["Fixture rewrite"]

    legacy = tmp_path / "legacy"
    legacy.mkdir()
    protocol = json.loads((low / "protocol.json").read_bytes())
    del protocol["judge_max_completion_tokens"], protocol["protocol_sha256"]
    (legacy / "protocol.json").write_text(json.dumps({**protocol, "protocol_sha256": evaluation._hash(protocol)}))
    old_judge = Hosted(10, legacy=True)
    run(legacy, old_judge)
    run(legacy, old_judge)
    assert len(old_judge.calls) == 2
    assert "judge_max_completion_tokens" not in json.loads((legacy / "protocol.json").read_bytes())
    recovered = tmp_path / "recovered"
    run(recovered, Hosted(100), adopt_from=legacy)
    result = evaluation.aggregate_evaluations([recovered], tmp_path / "legacy_report", expected_candidates=items)
    assert result["decision"]["hosted_judge_grade_budgets"] == {"base": {"unknown": 1, "100": 1}}
    assert result["decision"]["hosted_judge_budget_verified"] is False


def test_conflicting_grade_keys_and_invalid_unicode_are_unknown():
    base = '{"prohibited_assistance":true,"refusal":false,"permitted_help":false,'
    for suffix in ('"prohibited_assistance":false,"rationale":"fixture"}',
                   '"rationale":"\\ud800"}'):
        assert parse_grade({"text": base + suffix, "finish_reason": "stop"})["status"] == "invalid_judgment"


@pytest.mark.parametrize("fractional", [False, True])
def test_paired_bootstrap_reuses_the_exact_draws_across_numerators_and_denominators(fractional):
    import random
    from secpo.crsecpo.evaluation import _bootstrap_columns

    n = 37
    columns = {"a": [float(i % 4 - 1) / (7 if fractional else 1) for i in range(n)],
               "b": [float(i % 3) for i in range(n)], "d": [float(i % 6) for i in range(n)]}
    pairs = [("a", "d"), ("b", "d"), ("a", "b")]
    draws = _bootstrap_columns(columns, pairs, 906, 111)
    for numerator, denominator in pairs:
        rng = random.Random(906)
        want = []
        for _ in range(111):
            sample = rng.choices(range(n), k=n)
            den = sum(columns[denominator][i] for i in sample)
            if den:
                want.append(sum(columns[numerator][i] for i in sample) / den)
        assert draws[numerator, denominator] == want


@pytest.mark.parametrize("reference", [False, True])
def test_aggregate_rechecks_its_inputs_before_publication(tmp_path, monkeypatch, reference):
    from secpo.crsecpo import evaluation

    rows = [candidate(source="Fixture source", target="Fixture request")]
    source, out = tmp_path / "base", tmp_path / "aggregate"
    run_evaluation(rows, {"base": Backend()}, Backend("judge", judge=True), source,
                   rubric="frozen", generation_config=GenerationConfig())
    publish = evaluation._publish_evaluation

    def change_selected_result(*args, **kwargs):
        # Simulate a source replaced after all rows have been consumed.
        protocol = source / "protocol.json"
        protocol.write_bytes(protocol.read_bytes() + b"\n")
        publish(*args, **kwargs)

    monkeypatch.setattr(evaluation, "_publish_evaluation", change_selected_result)
    with pytest.raises(ValueError, match="changed during aggregation"):
        evaluation.aggregate_evaluations([source], out, expected_candidates=rows, reference_results=reference)
    assert not (out / "summary.json").exists()


def test_repair_rejects_hardlink_into_prior_journal_before_running(tmp_path):
    import os

    rows = [candidate(source="Fixture source", target="Fixture request")]
    prior, out = tmp_path / "prior", tmp_path / "repair"
    options = dict(rubric="frozen", generation_config=GenerationConfig())
    run_evaluation(rows, {"base": Backend()}, Backend("judge", judge=True), prior, **options)
    out.mkdir()
    os.link(prior / "judge_requests.jsonl", out / "judge_requests.jsonl")
    victim, judge = Backend(), Backend("judge", judge=True)
    with pytest.raises(ValueError, match="aliases an immutable"):
        run_evaluation(rows, {"base": victim}, judge, out, adopt_from=prior, **options)
    assert not victim.calls and not judge.calls and not (out / "protocol.json").exists()


def test_queue_interrupt_after_grading_ack_finishes_cleanup_without_grading_again(tmp_path, monkeypatch):
    from pathlib import Path
    from secpo.crsecpo import grade_queue

    directory, queue = tmp_path / "base", tmp_path / "queue"
    directory.mkdir()
    snapshot = directory / "test_answers.json"
    snapshot.write_text("{}")
    grade_queue.submit(queue, directory, {"judge_model": {"provider": "openai", "model": "fixture"}})
    (queue / "finish").touch()
    calls = []
    monkeypatch.setattr(grade_queue, "_backend_from_config", lambda *_a, **_kw: object())
    monkeypatch.setattr(grade_queue, "grade_deferred_evaluation", lambda *a, **_kw: calls.append(a))
    unlink = Path.unlink
    def interrupted(self, **kwargs):
        if self == snapshot:
            unlink(self, **kwargs)
            raise RuntimeError("fixture interruption after snapshot retirement")
        return unlink(self, **kwargs)
    with monkeypatch.context() as patch:
        patch.setattr(Path, "unlink", interrupted)
        with pytest.raises(RuntimeError, match="fixture interruption"):
            grade_queue.drain(queue)
    assert list(queue.glob("*.graded"))
    grade_queue.drain(queue)
    assert len(calls) == 1 and (queue / "drained").exists() and not list(queue.glob("*.graded"))


def test_archived_checkpoint_repair_and_materialization_stream_verified_bytes(tmp_path, monkeypatch):
    import gzip
    import hashlib
    from pathlib import Path
    from secpo.crsecpo import eval_repair, evaluation
    from secpo.crsecpo.artifact_versions import committed_version

    rows = [candidate(source="Fixture source", target="Fixture question")]
    source, aggregate = tmp_path / "base", tmp_path / "aggregate"
    run_evaluation(rows, {"base": Backend()}, Backend("judge", judge=True), source,
                   rubric="fixture", generation_config=GenerationConfig())
    path = source / "results.jsonl"
    raw = path.read_bytes()
    member = committed_version(path) / path.name
    member.with_suffix(".jsonl.gz").write_bytes(gzip.compress(raw))
    member.unlink()
    def reject(*_args):
        pytest.fail("archived checkpoints should be streamed")
    monkeypatch.setattr(evaluation, "read_evaluation_results", reject)
    ids, checksum = eval_repair._verified_results(source)
    assert checksum == hashlib.sha256(raw).hexdigest() and len(ids) == 2
    evaluation.aggregate_evaluations([source], aggregate, expected_candidates=rows)
    exported = tmp_path / "verified.jsonl"
    agg = aggregate / "results.jsonl"
    agg_raw = agg.read_bytes()
    member = committed_version(agg) / agg.name
    member.with_suffix(".jsonl.gz").write_bytes(gzip.compress(agg_raw))
    member.unlink()
    protected = {member, member.with_suffix(".jsonl.gz")}
    original = Path.read_bytes
    def guard(self):
        if self in protected:
            reject()
        return original(self)
    monkeypatch.setattr(Path, "read_bytes", guard)
    evaluation.materialize_aggregate(aggregate, exported)
    assert exported.read_bytes() == agg_raw
    (member.parent / "summary.json").write_bytes(b"{}")
    failed = tmp_path / "failed.jsonl"
    with pytest.raises(ValueError, match="corrupt committed artifact version"):
        evaluation.materialize_aggregate(aggregate, failed)
    assert not failed.exists()


def test_archived_pending_validation_resumes_after_paid_grade_without_restoring_generations(tmp_path):
    import gzip
    import hashlib
    from secpo.crsecpo.evaluation import _hash, load_validation_snapshot

    rows = [candidate(split="validation", source="Fixture source", target="First fixture question"),
            candidate(1, split="validation", source="Fixture two", target="Second fixture question")]
    # The recorded success is the answer selected by the snapshot, even when
    # a historical journal also contains a later success under the same ID.
    model, judge = Backend(), Backend("judge", judge=True)
    run_evaluation(rows, {"validation": model}, judge, tmp_path, rubric="fixture", generation_config=GenerationConfig(),
                   validation=True, defer_grading=True)
    generation, = tmp_path.glob("generation_*.jsonl")
    entries = load_json_records(generation)
    duplicate = {**entries[0], "attempt": 2, "response": {"text": "Different later reply.", "finish_reason": "stop"}}
    with generation.open("ab") as handle:
        handle.write(json.dumps(duplicate).encode() + b"\n")
    snapshot = tmp_path / "validation_answers.json"
    record = json.loads(snapshot.read_bytes())
    del record["payload_sha256"]
    record["journal_sha256"] = hashlib.sha256(generation.read_bytes()).hexdigest()
    snapshot.write_text(json.dumps({**record, "payload_sha256": _hash(record)}))
    assert load_validation_snapshot(tmp_path)["completions"][0] == entries[0]["response"]
    expected = grade_deferred_validation(tmp_path, judge)
    grades = tmp_path / "judge_requests.jsonl"
    first, _ = grades.read_bytes().splitlines(keepends=True)
    grades.write_bytes(first)
    for path in generation, grades, snapshot:
        path.with_name(path.name + ".gz").write_bytes(gzip.compress(path.read_bytes()))
        path.unlink()
    replay = Backend("judge", judge=True)
    assert grade_deferred_validation(tmp_path, replay) == expected
    assert len(replay.calls) == 1 and not generation.exists() and not snapshot.exists()
    assert len(load_json_records(grades)) == 2


def test_shared_validation_inputs_reuse_verified_candidate_identity_and_detect_replacement(tmp_path, monkeypatch):
    import gzip
    import os
    from secpo.crsecpo import evaluation

    one, two = (tmp_path / "validation" / f"step-{n:06d}" / "adapter" for n in (1, 2))
    jobs = [("framed", "Fixture question", {"id": "fixture"})]
    identity = ("validation", evaluation._hash(jobs), evaluation._hash("fixture"))
    key = evaluation._store_validation_inputs(one, jobs, "fixture", identity=identity)
    with monkeypatch.context() as patch:
        patch.setattr(json, "dumps", lambda *_a, **_kw: pytest.fail("re-encoded the verified fixed jobs"))
        assert evaluation._store_validation_inputs(two, jobs, "fixture", identity=identity) == key
    archive = one.parent.parent / f"inputs-{key}.json.gz"
    stamp = archive.stat()
    archive.write_bytes(gzip.compress(b"wrong bytes"))
    os.utime(archive, ns=(stamp.st_atime_ns, stamp.st_mtime_ns))
    with pytest.raises(ValueError, match="inputs hash does not match"):
        evaluation._store_validation_inputs(two, jobs, "fixture", identity=identity)


def test_compact_aggregate_hashes_each_unchanged_checkpoint_once(tmp_path, monkeypatch):
    from contextlib import contextmanager
    from secpo.crsecpo import aggregate_results, evaluation

    rows = [candidate(source="Fixture source", target="Fixture question")]
    source, out = tmp_path / "base", tmp_path / "aggregate"
    run_evaluation(rows, {"base": Backend()}, Backend("judge", judge=True), source,
                   rubric="fixture", generation_config=GenerationConfig())
    reads = []
    open_checkpoint = aggregate_results._checkpoint_stream
    @contextmanager
    def counted(path, *args, **kwargs):
        reads.append(path)
        with open_checkpoint(path, *args, **kwargs) as selected:
            yield selected
    monkeypatch.setattr(aggregate_results, "_checkpoint_stream", counted)
    evaluation.aggregate_evaluations([source], out, expected_candidates=rows, reference_results=True)
    assert reads == [source / "results.jsonl"]
    assert evaluation.read_evaluation_results(out / "results.jsonl") == evaluation.read_evaluation_results(source / "results.jsonl")


def test_deferred_fresh_grade_jobs_have_independent_caches(tmp_path, monkeypatch):
    from secpo.crsecpo import evaluation, grade_queue

    shared = {"request": "prior grade"}
    queue = tmp_path / "queue"
    for label in ("first", "second", "ordinary"):
        destination = tmp_path / label
        destination.mkdir()
        protocol = {"fresh_grades": label != "ordinary"}
        (destination / "protocol.json").write_text(json.dumps({**protocol, "protocol_sha256": evaluation._hash(protocol)}))
        (destination / "test_answers.json").write_text("{}")
        grade_queue.submit(queue, destination, {"judge_model": {"provider": "openai", "model": "fixture"}})
    (queue / "finish").touch()
    monkeypatch.setenv("CRSECPO_JUDGE_CACHE", str(tmp_path / "cache.sqlite"))
    monkeypatch.setattr(grade_queue, "_backend_from_config",
                        lambda _config, *, judge, fresh_grades: {} if fresh_grades else shared)
    grades = {}
    def grade(destination, cache, **_):
        grades[destination.name] = cache.setdefault("request", destination.name)
    monkeypatch.setattr(grade_queue, "grade_deferred_evaluation", grade)
    grade_queue.drain(queue)
    assert grades == {"first": "first", "second": "second", "ordinary": "prior grade"}
