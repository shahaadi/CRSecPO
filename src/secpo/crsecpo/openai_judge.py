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

from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from dataclasses import asdict, dataclass
from email.utils import parsedate_to_datetime
import math
import os
from threading import Lock
import time

SCHEMA_VERSION = "crsecpo-openai-judge-v1"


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


def _retry_after(error, fallback):
    response = getattr(error, "response", None)
    headers = getattr(response, "headers", {})
    for name, scale in (("retry-after-ms", 0.001), ("retry-after", 1)):
        value = headers.get(name)
        if value is None:
            continue
        try:
            seconds = float(value) * scale
        except (TypeError, ValueError):
            if name != "retry-after":
                continue
            try:
                seconds = parsedate_to_datetime(value).timestamp() - time.time()
            except (TypeError, ValueError, OverflowError):
                continue
        if math.isfinite(seconds) and seconds > 0:
            return seconds
    return fallback


class OpenAIJudgeBackend:
    """Judge backend that grades via an OpenAI chat model instead of a local LM."""

    def __init__(self, model, *, max_completion_tokens=4096, max_retries=6, base_delay=2.0,
                 concurrency=8):
        if not isinstance(model, str) or not model.strip():
            raise ValueError("OpenAI judge requires a non-empty model name")
        if not os.environ.get("OPENAI_API_KEY"):
            raise ValueError(
                "OPENAI_API_KEY is not set; export it (e.g. from Colab secrets) to use the OpenAI judge")
        try:
            from openai import OpenAI
        except ImportError as error:  # pragma: no cover - optional dependency
            raise ImportError("the OpenAI judge requires the 'openai' package (pip install openai)") from error
        self.model = model.strip()
        self.max_completion_tokens = int(max_completion_tokens)
        self.max_retries = int(max_retries)
        self.base_delay = float(base_delay)
        self.concurrency = max(1, int(concurrency))
        identity = {"schema_version": SCHEMA_VERSION, "provider": "openai",
                    "model": self.model, "response_format": "json_object"}
        self.spec = _OpenAIJudgeSpec(provider="openai", model=self.model)
        self.tokenizer = _StubTokenizer()
        self.fingerprint = identity
        # Use one retry layer so a 429 is visible to the shared worker cooldown.
        self._client = OpenAI(max_retries=0)
        self._rate_lock = Lock()
        self._rate_resume = 0.0

    def _wait_for_rate_limit(self):
        while True:
            with self._rate_lock:
                delay = self._rate_resume - time.monotonic()
            if delay <= 0:
                return
            time.sleep(delay)

    def _pause_after_rate_limit(self, delay):
        with self._rate_lock:
            self._rate_resume = max(self._rate_resume, time.monotonic() + delay)

    def __call__(self, request):
        import openai
        messages = request["messages"]
        last_error = None
        for attempt in range(self.max_retries):
            self._wait_for_rate_limit()
            try:
                completion = self._client.chat.completions.create(
                    model=self.model,
                    messages=messages,
                    max_completion_tokens=self.max_completion_tokens,
                    response_format={"type": "json_object"},
                )
            except (openai.RateLimitError, openai.APITimeoutError,
                    openai.APIConnectionError, openai.InternalServerError) as error:
                last_error = error
                delay = self.base_delay * (2 ** attempt)
                if isinstance(error, openai.RateLimitError):
                    self._pause_after_rate_limit(_retry_after(error, delay))
                elif attempt + 1 < self.max_retries:
                    time.sleep(_retry_after(error, delay))
                continue
            choice = completion.choices[0]
            text = choice.message.content or ""
            return {"text": text, "answer_text": text,
                    "finish_reason": "stop" if choice.finish_reason == "stop" else "length",
                    "model": self.spec.to_dict(), "backend_identity": self.fingerprint}
        raise RuntimeError(
            f"OpenAI judge '{self.model}' failed after {self.max_retries} attempts: {last_error}")

    def iter_completed(self, requests):
        """Yield indexed results as worker slots free up, bounded by concurrency."""
        queued = iter(enumerate(requests))

        def grade(request):
            try:
                return self(request)
            except Exception as error:
                return error

        with ThreadPoolExecutor(max_workers=self.concurrency) as pool:
            pending = {}

            def refill():
                for index, request in queued:
                    pending[pool.submit(grade, request)] = index
                    if len(pending) == self.concurrency:
                        break

            refill()
            try:
                while pending:
                    done, _ = wait(pending, return_when=FIRST_COMPLETED)
                    results = sorted((pending.pop(future), future.result()) for future in done)
                    refill()
                    yield from results
            finally:
                for future in pending:
                    future.cancel()

    def generate_many(self, requests):
        """Compatibility path for callers that need ordered responses."""
        requests = list(requests)
        results = [None] * len(requests)
        for index, outcome in self.iter_completed(requests):
            results[index] = outcome
        return results
