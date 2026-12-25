"""Private workers for serial Stage 4 evaluation and repair commands."""
from __future__ import annotations

import errno
import json
import os
import socket
from socketserver import StreamRequestHandler, UnixStreamServer
import sys
import time
import traceback


def _run_command(args, main, pool, emit):
    """Forward the result and failures without replacing vLLM's process stdio."""
    try:
        if not isinstance(args, list) or any(not isinstance(arg, str) for arg in args):
            raise ValueError("invalid local evaluation arguments")
        return main(["safety", *args], engine_pool=pool, emit=lambda message: emit(message + "\n"))
    except SystemExit as error:
        return error.code or 0
    except Exception:
        emit(traceback.format_exc())
        return 1


def serve_repairs(requests, statuses):
    """Handle one standalone repair at a time, keeping framework imports warm."""
    from .evaluation import main

    for line in requests:
        try:
            args = json.loads(line)
        except ValueError:
            traceback.print_exc()
            status = 1
        else:
            status = _run_command(args, main, None, sys.stdout.write)
        # Frameworks and the evaluation CLI keep their ordinary stdout/stderr.
        # Only this private descriptor carries completion status back to bash.
        print(status, file=statuses, flush=True)


def _exit_with_parent(parent):
    """Release the interpreter even if its stage dies during a long judge call."""
    import signal

    while os.getppid() == parent:
        time.sleep(1)
    os.kill(os.getpid(), signal.SIGTERM)


def serve(path):
    from .evaluation import main
    from .inference import VLLMEvalAdapterPool

    pool = VLLMEvalAdapterPool()

    class Handler(StreamRequestHandler):
        def handle(self):
            def send(**record):
                self.wfile.write(json.dumps(record).encode() + b"\n")
                self.wfile.flush()

            try:
                args = json.loads(self.rfile.readline(65536))
            except (ValueError, TypeError):
                send(output=traceback.format_exc())
                send(status=1)
                return
            if args == ["--shutdown-worker"]:
                self.server.finished = True
                send(status=0)
                return
            status = _run_command(args, main, pool, lambda output: send(output=output))
            send(status=status)

    with UnixStreamServer(path, Handler) as server:
        server.finished = False
        while not server.finished:
            server.handle_request()


def submit(path, args, *, timeout=None):
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as connection:
        connection.settimeout(timeout)
        # The socket file appears just before the server starts listening.
        for attempt in range(20):
            try:
                connection.connect(path)
                break
            except ConnectionRefusedError:
                if attempt == 19:
                    raise
                time.sleep(.05)
        connection.sendall(json.dumps(args).encode() + b"\n")
        try:
            connection.shutdown(socket.SHUT_WR)
        except OSError as error:
            # A fast peer may already have closed after sending its final status.
            if error.errno != errno.ENOTCONN:
                raise
        with connection.makefile("rb") as incoming:
            for line in incoming:
                result = json.loads(line)
                if "status" in result:
                    return result["status"]
                print(result["output"], end="", flush=True)
    raise RuntimeError("local evaluation worker closed without a status")


if __name__ == "__main__":
    if sys.argv[1] == "repair-stdio":
        from threading import Thread
        Thread(target=_exit_with_parent, args=(int(sys.argv[2]),), daemon=True).start()
        with os.fdopen(3, "w") as statuses:
            try:
                serve_repairs(sys.stdin, statuses)
            except BrokenPipeError:
                pass  # The stage exited while its repair was running.
    elif sys.argv[1] == "serve":
        serve(sys.argv[2])
    elif sys.argv[1] == "submit":
        sys.exit(submit(sys.argv[2], sys.argv[3:]))
    elif sys.argv[1] == "stop":
        sys.exit(submit(sys.argv[2], ["--shutdown-worker"], timeout=3))
    else:
        sys.exit("Usage: python -m secpo.crsecpo.eval_worker (serve|submit|stop) SOCKET [ARGS]")
