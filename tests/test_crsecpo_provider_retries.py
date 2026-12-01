"""Hosted grading with an isolated SDK fixture."""
import sys
from types import SimpleNamespace


def test_openai_judge_honors_rate_limit_delay_then_halts_persistent_throttling(monkeypatch):
    from secpo.crsecpo.openai_judge import OpenAIJudgeBackend
    from secpo.crsecpo.inference import BatchEngineUnavailable
    class RateError(Exception):
        status_code = 429
        code = "rate_limit_exceeded"
        response = SimpleNamespace(headers={"retry-after-ms": "250"})
    calls = []
    def create(**kwargs):
        calls.append(kwargs)
        raise RateError()
    sdk = SimpleNamespace(OpenAI=lambda **_: SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create))),
                          RateLimitError=RateError, APITimeoutError=RateError, APIConnectionError=RateError,
                          InternalServerError=RateError)
    monkeypatch.setitem(sys.modules, "openai", sdk)
    monkeypatch.setenv("OPENAI_API_KEY", "fixture")
    judge = OpenAIJudgeBackend("gpt-5-mini", base_delay=.01, max_retries=2, concurrency=1)
    from time import monotonic
    started = monotonic()
    outcomes = judge.generate_many([{"messages": []}] * 20)
    assert len(calls) == 2 and monotonic() - started >= .25
    assert all(isinstance(error, BatchEngineUnavailable) for error in outcomes)


def test_persistent_provider_outage_stops_remaining_batch_and_retry_dates_are_read(monkeypatch):
    from secpo.crsecpo import openai_judge
    from secpo.crsecpo.inference import BatchEngineUnavailable

    class Outage(Exception):
        status_code = 503
    calls = []
    def create(**kwargs):
        calls.append(kwargs)
        raise Outage("service unavailable")
    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    monkeypatch.setenv("OPENAI_API_KEY", "fixture")
    monkeypatch.setitem(sys.modules, "openai", SimpleNamespace(OpenAI=lambda **_: client, RateLimitError=Outage,
                        APITimeoutError=Outage, APIConnectionError=Outage, InternalServerError=Outage))
    judge = openai_judge.OpenAIJudgeBackend("fixture", max_retries=2, concurrency=1, base_delay=0)
    result = judge.generate_many([{"messages": []}] * 128)
    assert len(calls) == 2 and all(isinstance(item, BatchEngineUnavailable) for item in result)
    monkeypatch.setattr(openai_judge.time, "time", lambda: 0)
    assert openai_judge._retry_after({"retry-after-ms": "bad", "retry-after": "Thu, 01 Jan 1970 00:00:03 GMT"}) == 3


def test_closing_provider_stream_cancels_pending_retries_and_keeps_client_usable(monkeypatch):
    from threading import Event
    from secpo.crsecpo import openai_judge

    seen = []
    waiting = Event()
    class Transient(Exception):
        status_code = 503
    def create(messages, **kwargs):
        kind = messages[0]["content"]
        seen.append(kind)
        if kind == "retry":
            waiting.set()
            raise Transient("unavailable")
        assert waiting.wait(3)
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="fixture"), finish_reason="stop")])
    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    monkeypatch.setenv("OPENAI_API_KEY", "fixture")
    monkeypatch.setitem(sys.modules, "openai", SimpleNamespace(OpenAI=lambda **_: client, RateLimitError=Transient,
                        APITimeoutError=Transient, APIConnectionError=Transient, InternalServerError=Transient))
    judge = openai_judge.OpenAIJudgeBackend("fixture", max_retries=2, concurrency=2, base_delay=2)
    queue = [{"messages": [{"content": kind}]} for kind in ("reply", "retry", "unsubmitted")]
    stream = judge.iter_completed(queue)
    assert next(stream)[0] == 0
    stream.close()
    assert sorted(seen) == ["reply", "retry"]
    assert judge(queue[0])["text"] == "fixture"


def test_permanent_quota_exhaustion_stops_unsubmitted_grades(monkeypatch):
    from secpo.crsecpo.openai_judge import OpenAIJudgeBackend
    from secpo.crsecpo.inference import BatchEngineUnavailable

    class QuotaError(Exception):
        status_code = 429
        body = {"error": {"code": "insufficient_quota"}}
    calls = []
    def create(**kwargs):
        calls.append(kwargs)
        raise QuotaError()
    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    monkeypatch.setenv("OPENAI_API_KEY", "fixture")
    monkeypatch.setitem(sys.modules, "openai", SimpleNamespace(OpenAI=lambda **_: client, RateLimitError=QuotaError))
    judge = OpenAIJudgeBackend("fixture", max_retries=6, concurrency=1)
    results = judge.generate_many([{"messages": []}] * 3304)
    assert len(calls) == 1 and len(results) == 3304
    assert all(isinstance(item, BatchEngineUnavailable) for item in results)
