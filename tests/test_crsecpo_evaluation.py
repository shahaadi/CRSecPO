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


@pytest.mark.parametrize("checkpoint", ["sft", "dpo", "crsecpo", "rubric_only"])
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

    def rows(base_identity):
        out = [{"checkpoint": "base", "checkpoint_identity": {"model": spec, "backend_identity": base_identity}}]
        for method in ("sft", "dpo", "crsecpo"):
            out.append({"checkpoint": method, "checkpoint_identity": {"model": spec, "backend_identity": {
                **engine, "training_method": method, "training_complete": True,
                "trainer_state_sha256": "d" * 64, "training_comparison_sha256": "e" * 64}}})
        return out

    # HF base (no backend identity) and a bare vLLM engine identity both pass.
    assert _comparable_training_runs(rows(None))
    assert _comparable_training_runs(rows(engine))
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
