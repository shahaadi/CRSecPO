"""Stream objects from a JSON array, a single object, or JSON Lines."""
from __future__ import annotations

import json
import re
from collections.abc import Iterator
from typing import Any, TextIO


_CHUNK_SIZE = 64 * 1024
_SPACE = re.compile(r"[ \t\r\n]*")
_LONGEST_LITERAL = len("-Infinity")  # Longest literal accepted by the stdlib decoder.


class _Reader:
    def __init__(self, stream: TextIO):
        self.stream = stream
        self.decoder = json.JSONDecoder()
        self.buffer = ""
        self.pos = 0

    def peek(self):
        if self.pos == len(self.buffer):
            self.buffer = self.stream.read(_CHUNK_SIZE)
            self.pos = 0
        return self.buffer[self.pos:self.pos + 1]

    def skip_space(self):
        """Consume whitespace and report physical newlines."""
        breaks = 0
        while self.peek():
            end = _SPACE.match(self.buffer, self.pos).end()
            if end == self.pos:
                break
            breaks += self.buffer.count("\n", self.pos, end)
            self.pos = end
        return breaks

    def remaining_lines(self):
        """Finish the prefetched block, then use the text stream's line iterator."""
        if self.pos > len(self.buffer) // 2:
            self.buffer = self.buffer[self.pos:]
            self.pos = 0
        while self.pos < len(self.buffer):
            end = self.buffer.find("\n", self.pos)
            if end < 0:
                yield self.buffer[self.pos:] + self.stream.readline()
                break
            line = self.buffer[self.pos:end + 1]
            self.pos = end + 1
            yield line
        self.buffer = ""
        self.pos = 0
        yield from self.stream

    def value(self):
        self.peek()
        while True:
            try:
                record, end = self.decoder.raw_decode(self.buffer, self.pos)
            except json.JSONDecodeError as error:
                # An unfinished string can start arbitrarily far back. Other
                # valid prefixes fail at EOF or inside a short trailing token
                # (a literal, decimal/exponent marker, or Unicode escape).
                if (not error.msg.startswith("Unterminated string") and
                        len(self.buffer) - error.pos > _LONGEST_LITERAL):
                    raise ValueError(f"invalid JSON record: {error.msg}") from error
                # A single record may exceed a chunk. Grow geometrically so
                # retrying a large string takes linear total decoding work.
                partial = self.buffer[self.pos:]
                extra = self.stream.read(max(_CHUNK_SIZE, len(partial)))
                if not extra:
                    raise ValueError(f"invalid JSON record: {error.msg}") from error
                self.buffer = partial + extra
                self.pos = 0
            else:
                # A number can end at the read boundary or just before an
                # unfinished decimal/exponent. Read its delimiter before
                # accepting the value. Objects and strings are self-delimiting.
                if type(record) in (int, float) and (end == len(self.buffer) or (len(self.buffer) - end <= 2 and
                        self.buffer[end:] in (".", "e", "E", "e+", "e-", "E+", "E-"))):
                    partial = self.buffer[self.pos:]
                    extra = self.stream.read(max(_CHUNK_SIZE, len(partial)))
                    if extra:
                        self.buffer = partial + extra
                        self.pos = 0
                        continue
                multiline = self.buffer.find("\n", self.pos, end) >= 0
                self.pos = end
                return record, multiline


def iter_text_records(stream: TextIO) -> Iterator[Any]:
    """Stream a JSON array, a single JSON object, or one JSON value per line."""
    reader = _Reader(stream)
    leading = reader.skip_space()
    if reader.peek() == "[":
        reader.pos += 1
        reader.skip_space()
        if reader.peek() != "]":
            while True:
                record, _ = reader.value()
                yield record
                reader.skip_space()
                separator = reader.peek()
                if separator == "]":
                    break
                if separator != ",":
                    raise ValueError("invalid JSON array: expected ',' or ']'")
                reader.pos += 1
                reader.skip_space()
        reader.pos += 1
        reader.skip_space()
        if reader.peek():
            raise ValueError("invalid JSON: extra data after array")
        return
    if not reader.peek():
        raise ValueError("input file is empty")
    line = leading + 1
    try:
        record, multiline = reader.value()
    except ValueError as error:
        raise ValueError(f"invalid JSON on line {line}: {error}") from error
    breaks = reader.skip_space()
    more = bool(reader.peek())
    if not more and not isinstance(record, dict):
        raise ValueError("top-level JSON must be an object or an array of objects")
    if more and (multiline or not breaks):
        raise ValueError(f"invalid JSON on line {line}: JSONL requires one record per line")
    yield record
    del record
    if more:
        # The first value establishes the JSONL format. Decoding later
        # records by physical line avoids a Python-level scan after each one.
        for number, text in enumerate(reader.remaining_lines(), start=line + breaks):
            if text.isspace() and not text.strip(" \t\r\n"):
                continue
            try:
                yield json.loads(text)
            except ValueError as error:
                raise ValueError(f"invalid JSON on line {number}: {error}") from error
