"""Lossless, per-request retry history inside the ordinary generation journal."""

from .json_io import iter_jsonl
from .prompts import digest


_ENVELOPE = {"request", "request_id", "attempt", "retry_pending", "response_history"}


def _observation(row):
    return {key: value for key, value in row.items() if key not in _ENVELOPE}


def observations(row):
    """Yield attempt metadata and its original response (or error) in generation order."""
    current = _observation(row)
    history = row.get("response_history")
    if history is None:
        yield current
        return
    pool = [current.get("response"), *history["alternatives"]]
    for attempt in history["attempts"]:
        if attempt is None:
            yield current
        elif "response_index" in attempt:
            index = attempt["response_index"]
            if type(index) is not int or not 0 <= index < len(pool) or pool[index] is None:
                raise ValueError("invalid historical response index")
            yield {**{key: value for key, value in attempt.items() if key != "response_index"},
                   "response": pool[index]}
        else:
            yield attempt


def compact_attempts(selected, records):
    """Keep the selected response directly readable and store each alternative only once."""
    current = _observation(selected)
    alternatives, attempts = [], []
    indexes = {digest(current["response"]): 0} if "response" in current else {}
    for row in records:
        for item in observations(row):
            if item == current:
                attempts.append(None)
                continue
            if "response" in item:
                item = dict(item)
                response = item.pop("response")
                key = digest(response)
                if key not in indexes:
                    alternatives.append(response)
                    indexes[key] = len(alternatives)
                item["response_index"] = indexes[key]
            attempts.append(item)
    return {"request": selected["request"], "request_id": selected["request_id"], **current, "attempt": 1,
            "response_history": {"alternatives": alternatives, "attempts": attempts}}


def iter_response_attempts(journal):
    """Stream full attempts from a live, chunked or losslessly archived journal."""
    counts = {}
    for row in iter_jsonl(journal):
        key, request = row["request_id"], row["request"]
        if digest(request) != key:
            raise ValueError("journal request hash mismatch")
        for attempt in observations(row):
            counts[key] = counts.get(key, 0) + 1
            yield {"request_id": key, "request": request, "attempt": counts[key], **attempt}
