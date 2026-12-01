"""Optional ephemeral cache of successful exact API judge requests."""
from __future__ import annotations

import json
import sqlite3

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
        self.namespace = (backend.fingerprint, backend.max_completion_tokens,
                          str(getattr(backend._client, "base_url", "")))

    def __getattr__(self, name):
        return getattr(self.backend, name)

    def iter_completed(self, requests):
        missing, positions = {}, {}
        for index, request in enumerate(requests):
            key = digest("crsecpo-shared-judge-v1", self.namespace, request)
            if key in positions:
                positions[key].append(index)
                continue
            row = self.database.execute("SELECT response FROM grades WHERE key=?", (key,)).fetchone()
            if row is not None and self.cacheable(cached := json.loads(row[0])):
                yield index, cached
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
                    buffered.append((key, json.dumps(value, ensure_ascii=False, allow_nan=False)))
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
