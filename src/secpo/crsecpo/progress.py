"""Content-free sweep diagnostics. Keep stdout available for machine-readable results."""
from __future__ import annotations

from collections.abc import Mapping
from contextlib import contextmanager
from contextvars import ContextVar
import os
from pathlib import Path
import sys
from threading import Event, Thread
import time


_HEARTBEAT_SECONDS = 60
# Each active operation owns its most recent event, even if workers share a process.
_activity = ContextVar("crsecpo_progress", default=None)


def enabled():
    return os.environ.get("CRSECPO_PROGRESS") == "1"


def _emit(label, message, *, persist=True):
    work = os.environ.get("WORK")
    if work:
        try:
            label = str(Path(label).relative_to(work))
        except ValueError:
            pass
    line = f"[{time.strftime('%Y-%m-%d %H:%M:%SZ', time.gmtime())} pid={os.getpid()}] {label}: {message}"
    try:
        print(line, file=sys.stderr, flush=True)
    except OSError:
        pass
    if persist and work:
        try:
            # One local append per line lets independent processes share the file.
            with (Path(work) / "progress.log").open("ab", buffering=0) as handle:
                handle.write((line + "\n").encode("utf-8"))
        except OSError:
            pass


def report(path, message):
    if enabled():
        activity = _activity.get()
        if activity is not None:
            activity[0] = (time.monotonic(), path, message)
        _emit(path, message)


@contextmanager
def watch(operation, *, persist=True):
    """Emit a heartbeat only after a minute without a progress event in this operation."""
    if not enabled():
        yield
        return
    started = time.monotonic()
    activity = [(started, operation, "started")]
    token = _activity.set(activity)
    done = Event()

    def heartbeat():
        pause = _HEARTBEAT_SECONDS
        while not done.wait(pause):
            last, label, message = activity[0]
            now = time.monotonic()
            idle = now - last
            if idle >= _HEARTBEAT_SECONDS:
                _emit(label, f"{operation} still waiting, {idle:.0f}s since last event "
                      f"({message}), {now - started:.0f}s elapsed", persist=persist)
                pause = _HEARTBEAT_SECONDS
            else:
                pause = _HEARTBEAT_SECONDS - idle

    worker = Thread(target=heartbeat, name="crsecpo-progress", daemon=True)
    worker.start()
    try:
        yield
    finally:
        done.set()
        worker.join()
        _activity.reset(token)


def outcome(result):
    if isinstance(result, Exception):
        return "error"
    reason = result.get("finish_reason") if isinstance(result, Mapping) else None
    return {"stop": "finished", "length": "token limit"}.get(reason, "other")


if __name__ == "__main__":
    # Keep the wrapped program's stdin, stdout and stderr intact. Setup and
    # restore can run before it is safe to write to the run directory.
    import subprocess

    if len(sys.argv) < 3:
        raise SystemExit("Usage: python -m secpo.crsecpo.progress OPERATION COMMAND [ARGS...]")
    with watch(sys.argv[1], persist=False):
        code = subprocess.call(sys.argv[2:])
    raise SystemExit(code if code >= 0 else 128 - code)
