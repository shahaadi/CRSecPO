"""Ephemeral, tokenizer-identity-scoped token IDs shared by the comparison arms."""
from __future__ import annotations

from array import array
import hashlib
import sqlite3


class TokenCache:
    def __init__(self, tokenizer, path):
        self.connection = None
        backend = getattr(tokenizer, "backend_tokenizer", None)
        if not path or backend is None:
            return
        import tokenizers
        import transformers

        identity = f"{type(tokenizer).__module__}.{type(tokenizer).__qualname__}"
        namespace = (
            f"{identity}:{transformers.__version__}:{tokenizers.__version__}:add_special_tokens=False:"
            + backend.to_str()
        )
        self.namespace = hashlib.sha256(namespace.encode()).digest()
        self.connection = sqlite3.connect(path, timeout=30)
        # A missing ephemeral token cache is rebuilt, so per-token fsync is wasted.
        self.connection.execute("PRAGMA journal_mode=WAL")
        self.connection.execute("PRAGMA synchronous=OFF")
        self.connection.execute("CREATE TABLE IF NOT EXISTS tokens (key BLOB PRIMARY KEY, ids BLOB NOT NULL)")

    def _key(self, text):
        return hashlib.sha256(self.namespace + text.encode()).digest()

    def get(self, text):
        if self.connection is None:
            return None
        row = self.connection.execute("SELECT ids FROM tokens WHERE key = ?", (self._key(text),)).fetchone()
        if row is None:
            return None
        tokens = array("I")
        tokens.frombytes(row[0])
        return tuple(tokens)

    def put(self, text, tokens):
        if self.connection is not None:
            self.connection.execute("INSERT OR IGNORE INTO tokens VALUES (?, ?)",
                                    (self._key(text), array("I", tokens).tobytes()))
            self.connection.commit()
