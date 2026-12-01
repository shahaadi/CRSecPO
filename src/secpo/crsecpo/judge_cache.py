"""Optional ephemeral cache of successful exact API judge requests."""
from __future__ import annotations

from functools import cached_property
from itertools import islice
import json
import sqlite3
import zlib

from .prompts import digest


class CachedJudge:
    shared_exact_cache = True

    def __init__(self, backend, path, *, cacheable):
        self.backend = backend
        self.cacheable = cacheable
        self.database = sqlite3.connect(path, timeout=30)
        self.database.execute("PRAGMA journal_mode=WAL")
        self.database.execute("PRAGMA synchronous=OFF")
        self.database.execute("CREATE TABLE IF NOT EXISTS grades (key TEXT PRIMARY KEY, response TEXT NOT NULL)")

    @cached_property
    def namespace(self):
        # A fully journaled resume can construct this wrapper without an API
        # credential. Resolve the actual service endpoint before querying the cache.
        backend = self.backend
        return (backend.fingerprint, backend.max_completion_tokens, str(getattr(backend._client, "base_url", "")))

    def __getattr__(self, name):
        return getattr(self.backend, name)

    def iter_completed(self, requests):
        missing, positions = {}, {}
        # Keep the SQLite bind list and decoded cache hits bounded even for a full split.
        indexed = enumerate(requests)
        while batch := list(islice(indexed, 256)):
            keys = [digest("crsecpo-shared-judge-v1", self.namespace, request)
                    for _, request in batch]
            lookup = list(dict.fromkeys(key for key in keys if key not in positions))
            cached = {}
            if lookup:
                placeholders = ",".join("?" for _ in lookup)
                rows = self.database.execute(
                    f"SELECT key, response FROM grades WHERE key IN ({placeholders})", lookup)
                for key, payload in rows:
                    if isinstance(payload, bytes):
                        payload = zlib.decompress(payload)
                    response = json.loads(payload)
                    if self.cacheable(response):
                        # A legacy hosted cache row was keyed by this exact cap
                        # even when its serialized response did not contain it.
                        if getattr(self.backend, "durable_per_reply", False) and "judge_max_completion_tokens" not in response:
                            response["judge_max_completion_tokens"] = self.backend.max_completion_tokens
                        cached[key] = response
            for (index, request), key in zip(batch, keys):
                if key in cached:
                    yield index, cached[key]
                elif key in positions:
                    positions[key].append(index)
                else:
                    missing[key] = request
                    positions[key] = [index]
        keys = list(missing)
        if not keys:
            return
        if callable(stream := getattr(self.backend, "iter_completed", None)):
            outcomes = stream(missing.values())
        else:
            fetched = list(self.backend.generate_many(list(missing.values())))
            outcomes = enumerate(fetched)
        seen = set()
        buffered = []

        def commit():
            if buffered:
                with self.database:
                    self.database.executemany("INSERT OR REPLACE INTO grades VALUES (?,?)", buffered)
                buffered.clear()

        try:
            for index, value in outcomes:
                if type(index) is not int or not 0 <= index < len(keys) or index in seen:
                    raise ValueError("judge backend returned an invalid or repeated result index")
                seen.add(index)
                key = keys[index]
                if not isinstance(value, Exception) and self.cacheable(value):
                    payload = json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
                    # SQLite retains the type of a bound blob. Old text rows and
                    # small grades remain readable without a schema migration.
                    if len(payload) >= 512:
                        encoded = payload.encode("utf-8")
                        compressed = zlib.compress(encoded, level=1)
                        if len(compressed) < len(encoded):
                            payload = compressed
                    buffered.append((key, payload))
                    if len(buffered) >= 16:
                        commit()
                for position in positions[key]:
                    yield position, value
            if len(seen) != len(keys):
                raise ValueError("judge backend returned fewer results than requested")
        finally:
            try:
                commit()
            finally:
                close = getattr(outcomes, "close", None)
                if close is not None:
                    close()

    def generate_many(self, requests):
        requests = list(requests)
        ordered = [None] * len(requests)
        for index, response in self.iter_completed(requests):
            ordered[index] = response
        return ordered

    def __call__(self, request):
        value = self.generate_many([request])[0]
        if isinstance(value, Exception):
            raise value
        return value
