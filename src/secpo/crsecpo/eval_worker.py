"""Private, local worker for serial stage-4 commands sharing one vLLM engine."""
from __future__ import annotations

import json
import socket
from socketserver import StreamRequestHandler, UnixStreamServer
import sys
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
        connection.connect(path)
        connection.sendall(json.dumps(args).encode() + b"\n")
        connection.shutdown(socket.SHUT_WR)
        with connection.makefile("rb") as incoming:
            for line in incoming:
                result = json.loads(line)
                if "status" in result:
                    return result["status"]
                print(result["output"], end="", flush=True)
    raise RuntimeError("local evaluation worker closed without a status")


if __name__ == "__main__":
    if sys.argv[1] == "serve":
        serve(sys.argv[2])
    elif sys.argv[1] == "submit":
        sys.exit(submit(sys.argv[2], sys.argv[3:]))
    elif sys.argv[1] == "stop":
        sys.exit(submit(sys.argv[2], ["--shutdown-worker"], timeout=3))
    else:
        sys.exit("Usage: python -m secpo.crsecpo.eval_worker (serve|submit|stop) SOCKET [ARGS]")
