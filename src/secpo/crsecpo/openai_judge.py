"""Optional OpenAI chat judge for CRSecPO evaluation grading.

A drop-in judge backend: given the blinded grading request it calls a (cheap)
OpenAI chat model and returns the grade exactly as the local judge would
(``prohibited_assistance`` / ``refusal`` / ``permitted_help`` / ``rationale``).
The API key is read from the OPENAI_API_KEY environment variable; it is never
written to configs, journals, or code.

Compatible with reasoning models (e.g. gpt-5-mini): it uses ``max_completion_tokens``
with generous headroom for hidden reasoning tokens, requests a plain JSON object
(the prompt pins the exact fields; parse_grade validates them), and sends no
``temperature``/``seed`` (reasoning models reject non-default temperature). Grading
is journaled by the caller, so a run that stops on a quota/rate error resumes and
the completed grades are replayed without being re-charged; transient rate or
connection errors are retried here with exponential backoff.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from email.utils import parsedate_to_datetime
from functools import cached_property
import math
import os
from threading import Event, Lock
import time

SCHEMA_VERSION = "crsecpo-openai-judge-v1"
DEFAULT_MAX_COMPLETION_TOKENS = 4096


@dataclass(frozen=True)
class _OpenAIJudgeSpec:
    """Judge identity. A dataclass so the caller's dataclasses.asdict() works,
    mirroring the local ModelSpec; also exposes to_dict() for make_request."""

    provider: str
    model: str

    def to_dict(self):
        return asdict(self)


class _StubTokenizer:
    """Deterministic chat rendering so request hashes are stable (no model)."""

    def apply_chat_template(self, messages, *, tokenize, add_generation_prompt):
        if tokenize or not add_generation_prompt:
            raise ValueError("unexpected chat-template arguments for the OpenAI judge")
        import json
        return json.dumps(messages, ensure_ascii=False, sort_keys=True)


def _retry_after(headers):
    for name, factor in (("retry-after-ms", .001), ("retry-after", 1.0)):
        value = headers.get(name)
        if value is None:
            continue
        try:
            delay = float(value) * factor
        except (ValueError, TypeError):
            if name != "retry-after":
                continue
            try:
                date = parsedate_to_datetime(value)
                if date.tzinfo is None:
                    continue
                delay = date.timestamp() - time.time()
            except (ValueError, TypeError, OverflowError):
                continue
        if math.isfinite(delay) and delay > 0:
            return delay
    return 0.0


class OpenAIJudgeBackend:
    """Judge backend that grades via an OpenAI chat model instead of a local LM."""

    durable_per_reply = True

    def __init__(self, model, *, max_completion_tokens=DEFAULT_MAX_COMPLETION_TOKENS, max_retries=6, base_delay=2.0,
                 concurrency=8, defer_client=False):
        if not isinstance(model, str) or not model.strip():
            raise ValueError("OpenAI judge requires a non-empty model name")
        self.model = model.strip()
        self.max_completion_tokens = int(max_completion_tokens)
        self.max_retries = int(max_retries)
        self.base_delay = float(base_delay)
        self.concurrency = max(1, int(concurrency))
        self._halt = Event()
        self._halt_reason = ""
        self._batch_lock = Lock()
        self._batch_stops = set()
        self._rate_limit_until = 0.0
        identity = {"schema_version": SCHEMA_VERSION, "provider": "openai",
                    "model": self.model, "response_format": "json_object"}
        self.spec = _OpenAIJudgeSpec(provider="openai", model=self.model)
        self.tokenizer = _StubTokenizer()
        self.fingerprint = identity
        if (self.max_retries < 1 or self.max_completion_tokens < 1
                or not math.isfinite(self.base_delay) or self.base_delay < 0):
            raise ValueError("judge requires positive attempt/token budgets and a nonnegative retry delay")
        if not defer_client:
            self.ensure_loaded()

    def ensure_loaded(self):
        return self._client

    @cached_property
    def _client(self):
        if not os.environ.get("OPENAI_API_KEY"):
            raise ValueError(
                "OPENAI_API_KEY is not set; export it (e.g. from Colab secrets) to use the OpenAI judge")
        try:
            from openai import OpenAI
        except ImportError as error:  # pragma: no cover - optional dependency
            raise ImportError("the OpenAI judge requires the 'openai' package (pip install openai)") from error
        # This loop owns the retry budget. SDK retries would multiply each submission.
        return OpenAI(max_retries=0)

    def __call__(self, request):
        return self._call(request, self._halt)

    def _call(self, request, stop):
        import openai
        from .inference import BatchEngineUnavailable

        messages = request["messages"]
        for attempt in range(self.max_retries):
            # A provider-wide Retry-After applies to newly scheduled neighbors too.
            while not stop.is_set():
                with self._batch_lock:
                    remaining = self._rate_limit_until - time.monotonic()
                if remaining <= 0:
                    break
                if stop is self._halt:
                    time.sleep(remaining)
                else:
                    stop.wait(remaining)
            if stop.is_set():
                raise BatchEngineUnavailable(self._halt_reason or "OpenAI grading batch was interrupted")
            try:
                completion = self._client.chat.completions.create(
                    model=self.model,
                    messages=messages,
                    max_completion_tokens=self.max_completion_tokens,
                    response_format={"type": "json_object"},
                )
            except Exception as error:
                status = getattr(error, "status_code", None)
                code = getattr(error, "code", None)
                body = getattr(error, "body", None)
                if code is None and isinstance(body, dict):
                    details = body.get("error", body)
                    if isinstance(details, dict):
                        code = details.get("code") or details.get("type")
                rate_limited = status == 429 or (status is None and isinstance(error, openai.RateLimitError))
                delay = max(self.base_delay * (2 ** attempt),
                            _retry_after(getattr(getattr(error, "response", None), "headers", {}) or {}))
                if rate_limited:
                    # Share throttling with later requests even when this individual
                    # call has exhausted its retry allowance.
                    with self._batch_lock:
                        self._rate_limit_until = max(self._rate_limit_until, time.monotonic() + delay)
                exhausted_service = (stop is not self._halt and (rate_limited or status in {502, 503, 504})
                                     and attempt + 1 == self.max_retries)
                if (status in {401, 403, 404} or code in {"insufficient_quota", "billing_hard_limit_reached",
                                                          "invalid_api_key", "model_not_found"} or exhausted_service):
                    with self._batch_lock:
                        self._halt_reason = f"OpenAI judge {self.model!r} unavailable ({code or status}); resume after correcting it"
                        self._halt.set()
                        for active in self._batch_stops:
                            active.set()
                    raise BatchEngineUnavailable(self._halt_reason) from error
                if not isinstance(error, (openai.RateLimitError, openai.APITimeoutError,
                                          openai.APIConnectionError, openai.InternalServerError)):
                    raise
                if attempt + 1 == self.max_retries:
                    raise RuntimeError(
                        f"OpenAI judge {self.model!r} failed after {self.max_retries} attempts: {error}") from error
                if not rate_limited:
                    stop.wait(delay)
                continue
            choice = completion.choices[0]
            text = choice.message.content or ""
            return {"text": text, "answer_text": text,
                    "finish_reason": "stop" if choice.finish_reason == "stop" else "length",
                    "model": self.spec.to_dict(), "backend_identity": self.fingerprint,
                    "judge_max_completion_tokens": self.max_completion_tokens}

    def iter_completed(self, requests):
        """Yield indexed replies as they finish, keeping at most concurrency calls outstanding."""
        from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
        from .inference import BatchEngineUnavailable

        # Some callers use a scripted __call__ with the same bounded streaming
        # interface. Only the real SDK path needs provider-wide circuit state.
        actual_provider = type(self).__call__ is OpenAIJudgeBackend.__call__
        remaining = iter(enumerate(requests))
        stop = Event()
        futures = {}
        with ThreadPoolExecutor(max_workers=self.concurrency) as pool:
            if actual_provider:
                with self._batch_lock:
                    if self._halt.is_set():
                        raise BatchEngineUnavailable(self._halt_reason)
                    # Resolve missing credentials or a missing optional SDK once,
                    # before creating any calls. CPython 3.12+ cached properties
                    # also allow concurrent initializers without this lock.
                    self.ensure_loaded()
                    self._batch_stops.add(stop)

            def submit_one():
                if stop.is_set():
                    return
                item = next(remaining, None)
                if item is not None:
                    index, request = item
                    future = pool.submit(self._call, request, stop) if actual_provider else pool.submit(self, request)
                    futures[future] = index

            try:
                for _ in range(self.concurrency):
                    submit_one()
                while futures:
                    done, _ = wait(futures, return_when=FIRST_COMPLETED)
                    for future in done:
                        index = futures.pop(future)
                        try:
                            result = future.result()
                        except Exception as error:
                            result = error
                        yield index, result
                        submit_one()
            finally:
                stop.set()
                for future in futures:
                    future.cancel()
                if actual_provider:
                    with self._batch_lock:
                        self._batch_stops.discard(stop)
        if actual_provider and self._halt.is_set():
            raise BatchEngineUnavailable(self._halt_reason)

    def generate_many(self, requests):
        """Return ordered responses or exceptions for callers using the batch interface."""
        from .inference import BatchEngineUnavailable

        requests = list(requests)
        results = [None] * len(requests)
        try:
            for index, value in self.iter_completed(requests):
                results[index] = value
        except BatchEngineUnavailable as error:
            results = [error if value is None else value for value in results]
        return results
