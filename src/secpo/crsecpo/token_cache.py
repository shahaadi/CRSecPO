"""Ephemeral, tokenizer-identity-scoped token IDs shared by the comparison arms."""
from __future__ import annotations

from array import array
import hashlib
import sqlite3
import zlib


class TokenCache:
    def __init__(self, tokenizer, path):
        self.connection = None
        backend = getattr(tokenizer, "backend_tokenizer", None)
        if not path or backend is None:
            return
        import tokenizers
        import transformers

        identity = f"{type(tokenizer).__module__}.{type(tokenizer).__qualname__}"
        prefix = f"{identity}:{transformers.__version__}:{tokenizers.__version__}:add_special_tokens=False:"
        namespace = hashlib.sha256(prefix.encode())
        # The native tokenizer's pickle state is the same UTF-8 JSON as to_str().
        # Hash those bytes directly to avoid a second vocabulary-sized Unicode string.
        state = backend.__getstate__() if type(backend) is tokenizers.Tokenizer else None
        namespace.update(state if isinstance(state, bytes) else backend.to_str().encode())
        self.namespace = namespace.digest()
        self.connection = sqlite3.connect(path, timeout=30)
        # A missing ephemeral token cache is rebuilt, so per-token fsync is wasted.
        self.connection.execute("PRAGMA journal_mode=WAL")
        self.connection.execute("PRAGMA synchronous=OFF")
        self.connection.execute("CREATE TABLE IF NOT EXISTS tokens (key BLOB PRIMARY KEY, ids BLOB NOT NULL)")

    def encode(self, text, tokenize):
        """Keep token IDs packed in both the in-memory LRU and SQLite."""
        if self.connection is not None:
            key = hashlib.sha256(self.namespace + text.encode()).digest()
            # Raw entries keep the original SHA-256 key. The longer key identifies
            # zlib data without migrating the table or invalidating older caches.
            compressed_key = b"z" + key
            row = self.connection.execute(
                "SELECT ids, 1 FROM tokens WHERE key = ? UNION ALL "
                "SELECT ids, 0 FROM tokens WHERE key = ? LIMIT 1", (compressed_key, key)
            ).fetchone()
            if row is not None:
                tokens = array("I")
                payload, compressed = row
                tokens.frombytes(zlib.decompress(payload) if compressed else payload)
                return tokens

        ids = tokenize(text)
        try:
            tokens = array("I", ids)
        except OverflowError:
            # The collator also supports custom integer tokenizers. Preserve
            # their values if they do not fit the on-disk uint32 format.
            return ids
        if self.connection is not None:
            payload = tokens
            # Short strings already fit comfortably on a SQLite page. Compress
            # longer prompts and answers only when the encoded form is smaller.
            size = len(tokens) * tokens.itemsize
            if size >= 512:
                candidate = zlib.compress(tokens, level=1)
                if len(candidate) + 1 < size:
                    key, payload = compressed_key, candidate
            self.connection.execute("INSERT OR IGNORE INTO tokens VALUES (?, ?)",
                                    (key, payload))
            self.connection.commit()
        return tokens
