"""A stand-in for llama.cpp's llama-server, for testing laptop_eval.py offline.

It takes llama-server's command line (-m FILE --alias NAME --port N, and whatever else), prints the line it was
given, and answers like mock_openai.py, with the two things laptop_eval.py also asks a llama-server: GET /health,
which says "loading" twice before it says ok, and GET /v1/models, which names the alias. --help and --version print
what laptop_eval.py reads from them.

Environment switches: FAKE_LLAMA_OLD=1 is a llama-server from before --jinja, --skip-chat-parsing and --cache-ram
(its help does not list them and it refuses them); FAKE_LLAMA_DIE=1 stops with code 3 instead of serving.
"""
import os
import sys
import threading
from http.server import ThreadingHTTPServer

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "tests"))
import mock_openai  # noqa: E402

OLD = os.environ.get("FAKE_LLAMA_OLD") == "1"
NEW_FLAGS = ("--jinja", "--skip-chat-parsing", "--cache-ram")
HELP = ("----- common params -----\n\n-h,    --help, --usage                  print usage and exit\n"
        "-m,    --model FNAME                    model path\n-c,    --ctx-size N\n-np,   --parallel N\n"
        "-t,    --threads N\n-ngl,  --gpu-layers N\n--alias STRING\n--host HOST\n--port PORT\n"
        + ("" if OLD else "--jinja, --no-jinja                      use the model's own chat template\n"
                          "--skip-chat-parsing, --no-skip-chat-parsing   force a pure content parser\n"
                          "-cram, --cache-ram N                     prompt cache in MiB (default: 8192)\n"))
STATE = {"health_calls": 0, "alias": "?"}


class Handler(mock_openai.Handler):
    def do_GET(self):
        path = self.path.rstrip("/")
        if path == "/health":
            STATE["health_calls"] += 1
            if STATE["health_calls"] <= 2:
                return self._send(503, {"error": {"message": "Loading model"}})
            return self._send(200, {"status": "ok"})
        if path.endswith("/models"):
            return self._send(200, {"data": [{"id": STATE["alias"]}]})
        return self._send(404, {"error": "no"})


def option(argv, flag, default=None):
    return argv[argv.index(flag) + 1] if flag in argv else default


def main(argv):
    if "--help" in argv:
        print(HELP)
        return 0
    if "--version" in argv:
        print("version: 4242 (fake1234)\nbuilt with nothing for testing", file=sys.stderr)
        return 0
    print("fake llama-server " + " ".join(argv), flush=True)
    if OLD and any(f in argv for f in NEW_FLAGS):
        print("error: invalid argument: " + next(f for f in NEW_FLAGS if f in argv), flush=True)
        return 1
    if os.environ.get("FAKE_LLAMA_DIE") == "1":
        print("error: failed to load model", flush=True)
        return 3
    model, port = option(argv, "-m"), int(option(argv, "--port", "8080"))
    if not model or not os.path.exists(model):
        print(f"error: no such model file: {model}", flush=True)
        return 1
    STATE["alias"] = option(argv, "--alias", os.path.basename(model))
    mock_openai.load_labels([os.path.join(HERE, "data", "injury_v1.jsonl")])
    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    threading.Event().wait()
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
