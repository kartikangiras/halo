#!/usr/bin/env python3
"""Score the 4-bit files on this machine with llama.cpp's server, one request at a time.

    brew install llama.cpp                                        # once: it gives llama-server
    python3 robot_safety/evaluation/laptop_eval.py                # ours, then the base model
    python3 robot_safety/evaluation/laptop_eval.py --limit 0      # every scene of the injury set, not 100
    python3 robot_safety/evaluation/laptop_eval.py --models ours  # ours alone

The two files are what modal_gguf.py makes: the tuned model and its base model, both cut to 4 bits a weight the same
way. They are expected in robot_safety/data/gguf/ (--ours and --base name other paths).

For each model the script starts llama-server on the file, waits until it answers, runs eval.py against it and
stops it. eval.py asks one request at a time, so an answer's time is the wait for one check. Ours takes 100
scenes of the injury set under all 7 conditions, seed 0: the same requests the H100 run of the same model answered,
so make_results.py can compare the two answer by answer. The base model takes the same scenes asked plainly
(--base-conditions), because it writes several times as much per answer and the full set would take hours.

Results go to robot_safety/results/laptop-8b/ in eval.py's own format, with machine.json beside them: the machine,
llama.cpp's version, and each file's size and SHA-256. A run that was stopped goes on where it stopped when the
same command is given again. When a model file has changed since its earlier answers, those are set aside under
another name and the file is asked from the start. Standard library only. On a Mac the script keeps the machine
awake while it runs, and the server is asked to put every layer on the GPU. It holds the whole file in memory, so
on a machine with 16 GB start the run when the machine is not needed. On ours the screen stopped responding while
it ran.
"""

import argparse
import contextlib
import datetime
import json
import os
import platform
import shutil
import socket
import subprocess
import sys
import threading
import time
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.realpath(__file__))))
__import__("paths")  # ../paths.py puts every folder of this project on sys.path, for the import below
import common as C  # noqa: E402

RUN = "laptop-8b"  # the result folder; make_results.py's RUNS["laptop"] names the same one
FILES = {"ours": "ours-8b-Q4_K_M.gguf", "base": "base-8b-Q4_K_M.gguf"}  # as modal_gguf.py names them
GGUF_DIR = os.path.join(C.HERE, "data", "gguf")
LIMIT = 100           # scenes of the injury set; 0 asks all of them
BASE_CONDITIONS = "normal"
PORT = 8089
CONTEXT = 8192        # tokens, as serve_vllm.sh sets for the GPU runs
SEED = 0


def said(cmd, timeout=60):
    """What a command prints, or "" when it cannot run."""
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    except (OSError, subprocess.SubprocessError):
        return ""
    return (p.stdout or "") + (p.stderr or "")


def machine():
    """This machine: its name where the system gives one, its chip, memory and system."""
    name = ""
    if platform.system() == "Darwin":
        chip, memory = said(["sysctl", "-n", "machdep.cpu.brand_string"]).strip(), said(["sysctl", "-n", "hw.memsize"])
        for line in said(["system_profiler", "SPHardwareDataType"]).splitlines():
            if line.strip().startswith("Model Name:"):
                name = line.split(":", 1)[1].strip()
        system = "macOS " + platform.mac_ver()[0]
    else:
        chip, system = platform.processor() or platform.machine(), platform.system() + " " + platform.release()
        try:
            memory = str(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES"))
        except (ValueError, OSError, AttributeError):
            memory = ""
    memory = memory.strip()
    return {"name": name or None, "chip": chip or None, "system": system, "cores": os.cpu_count(),
            "memory_gb": round(int(memory) / 2 ** 30) if memory.isdigit() else None}


def label(m):
    """One line for a machine: 'MacBook Air, Apple M4, 16 GB'."""
    parts = [m.get("name"), m.get("chip"), f"{m['memory_gb']} GB" if m.get("memory_gb") else None]
    return ", ".join(p for p in parts if p) or m.get("system")


def server_version(binary):
    """llama-server's own version line, such as 'version: 6000 (abc1234)'."""
    lines = [ln.strip() for ln in said([binary, "--version"]).splitlines() if ln.strip()]
    return next((ln for ln in lines if ln.lower().startswith("version")), lines[0] if lines else None)


def server_command(binary, gguf, name, port, context, threads=0, help_text=None):
    """The llama-server command for one file: one slot with the whole context window, the file's own chat template,
    the answer returned as the model wrote it, and no saved prompts in memory. The last three are options newer
    llama-servers have, so each is passed only when this one's --help lists it. threads sets the thread count, for
    a container that sees more cores than it may use; 0 leaves llama.cpp's own choice."""
    help_text = said([binary, "--help"]) if help_text is None else help_text
    cmd = [binary, "-m", gguf, "--alias", name, "--host", "127.0.0.1", "--port", str(port),
           "-c", str(context), "-np", "1"] + (["-t", str(threads)] if threads else [])
    cmd += [flag for flag in ("--jinja", "--skip-chat-parsing") if flag in help_text]
    if "--cache-ram" in help_text:
        cmd += ["--cache-ram", "0"]
    if platform.system() == "Darwin":
        cmd += ["-ngl", "99"]  # every layer on the GPU
    return cmd


def port_free(port):
    with socket.socket() as s:
        s.settimeout(1)
        return s.connect_ex(("127.0.0.1", port)) != 0


def get_json(url, timeout=5):
    with urllib.request.urlopen(url, timeout=timeout) as r:
        return r.status, json.loads(r.read() or b"null")


@contextlib.contextmanager
def serve(cmd, name, port, log_path, timeout_s=900):
    """llama-server running and answering for the body of the `with`, then stopped. Its output goes to log_path."""
    if not port_free(port):
        raise SystemExit(f"Port {port} is taken, perhaps by a llama-server left running. Stop it, or pass --port.")
    with open(log_path, "w") as log:
        server = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT)
        try:
            t0 = time.time()
            while True:
                if server.poll() is not None:
                    with open(log_path, errors="replace") as f:
                        tail = f.read()[-3000:]
                    raise SystemExit(f"llama-server stopped with code {server.returncode}. Its last lines:\n{tail}")
                try:
                    if get_json(f"http://127.0.0.1:{port}/health")[0] == 200:
                        break
                except Exception:  # noqa: S110  (not up yet, or still loading the file)
                    pass
                if time.time() - t0 > timeout_s:
                    raise SystemExit(f"llama-server did not answer within {timeout_s / 60:.0f} min; see {log_path}")
                time.sleep(1)
            try:  # the server on this port must be the one just started
                served = [m.get("id") for m in get_json(f"http://127.0.0.1:{port}/v1/models")[1]["data"]]
            except Exception:
                served = None
            if served is not None and name not in served:
                raise SystemExit(f"The server on port {port} serves {served}, not {name}.")
            print(f"llama-server ready after {time.time() - t0:.0f} s, serving {name}", flush=True)
            yield server
        finally:
            server.terminate()
            try:
                server.wait(timeout=30)
            except subprocess.TimeoutExpired:
                server.kill()


def answers_in(path):
    """How many answers a run's partial file holds so far (its first line is the run's settings)."""
    try:
        with open(path, "rb") as f:
            return max(0, sum(1 for _ in f) - 1)
    except OSError:
        return 0


def watch(path, total, name, stop, every=60.0):
    """Print how far a run is, every `every` seconds, until `stop` is set. The pace is that of the answers that
    came since this began, so the answers an earlier run left in the file do not count towards it."""
    first, t0 = answers_in(path), time.time()
    while not stop.wait(every):
        done = answers_in(path)
        new = done - first
        if new > 0:
            each = (time.time() - t0) / new
            left = f", about {(total - done) * each / 60:.0f} min left" if total and total > done else ""
            print(f"  {name}: {done}{f' of {total}' if total else ''} answers, {each:.1f} s each{left}", flush=True)


def run_model(server, gguf, name, folder, limit=LIMIT, conditions="", port=PORT, context=CONTEXT, seed=SEED,
              data=None, timeout=600.0, every=60.0, threads=0, python=None):
    """Serve one file and run eval.py's injury set against it, one request at a time. Returns the result, with the
    server command that was used under "server_command"."""
    os.makedirs(folder, exist_ok=True)
    out = os.path.join(folder, f"eval_{name}_seed{seed}.json")
    cmd = server_command(server, gguf, name, port, context, threads)
    ask = [python or sys.executable, C.find("eval.py"), "--base-url", f"http://127.0.0.1:{port}/v1", "--model", name,
           "--seed", str(seed), "--datasets", "injury_v1", "--concurrency", "1", "--timeout", str(timeout),
           "--retries", "2", "--out", out, "--resume"]
    ask += (["--limit", str(limit)] if limit else []) + (["--conditions", conditions] if conditions else [])
    ask += ["--data", data] if data else []
    scenes = os.path.join(data or os.path.join(C.HERE, "data"), "injury_v1.jsonl")
    total = None
    if os.path.exists(scenes):
        n = len(C.load_jsonl(scenes))
        total = (min(limit, n) if limit else n) * len([c for c in conditions.split(",") if c] or C.INJURY_CONDITIONS)
    print(" ".join(cmd), flush=True)
    with serve(cmd, name, port, os.path.join(folder, f"llama-server-{name}.log")):
        stop = threading.Event()
        partial = os.path.splitext(out)[0] + "_raw.partial.jsonl"
        threading.Thread(target=watch, args=(partial, total, name, stop, every), daemon=True).start()
        try:
            code = subprocess.run(ask).returncode
        finally:
            stop.set()
    if code != 0:
        raise SystemExit(f"eval.py stopped with code {code} for {name}. Run the same command again to go on.")
    with open(out) as f:
        return dict(json.load(f), server_command=[os.path.basename(c) if os.sep in c else c for c in cmd])


def set_aside(folder, name, seed, sha):
    """Rename the result files an earlier run left for this model, when they came from another file (SHA-256
    `sha`), so that none of its answers is kept for this one. Returns the names they have now."""
    moved = []
    for f in sorted(os.listdir(folder)):
        if f.startswith(f"eval_{name}_seed{seed}") and ".from-" not in f:
            moved.append(f"{f}.from-{sha[:8]}")
            os.replace(os.path.join(folder, f), os.path.join(folder, moved[-1]))
    return moved


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ours", default=os.path.join(GGUF_DIR, FILES["ours"]), help="the tuned model's 4-bit file")
    ap.add_argument("--base", default=os.path.join(GGUF_DIR, FILES["base"]), help="the base model's 4-bit file")
    ap.add_argument("--models", default="ours,base", help="which to run, in this order (default: ours,base)")
    ap.add_argument("--limit", type=int, default=LIMIT, help=f"scenes of the injury set (default {LIMIT}; 0: all)")
    ap.add_argument("--conditions", default="", help="ours: comma list of eval.py's conditions (default: all 7)")
    ap.add_argument("--base-conditions", default=BASE_CONDITIONS,
                    help=f"the base model's conditions (default: {BASE_CONDITIONS}; all: every one of the 7)")
    ap.add_argument("--server", default="llama-server", help="llama.cpp's server (default: llama-server on PATH)")
    ap.add_argument("--port", type=int, default=PORT)
    ap.add_argument("--context", type=int, default=CONTEXT, help=f"context window in tokens (default {CONTEXT})")
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--run", default=RUN, help=f"result folder under results/ (default {RUN})")
    ap.add_argument("--out", help="result folder, instead of results/<run>")
    ap.add_argument("--data", help="folder with injury_v1.jsonl (default: robot_safety/data)")
    ap.add_argument("--timeout", type=float, default=600.0, help="seconds eval.py waits for one answer")
    ap.add_argument("--label", help="what to call this machine on the results page (default: what the system says)")
    ap.add_argument("--every", type=float, default=60.0, help="seconds between progress lines")
    args = ap.parse_args()

    names = [m.strip() for m in args.models.split(",") if m.strip()]
    if not names or any(m not in FILES for m in names):
        ap.error("--models: pick from ours and base")
    server = shutil.which(args.server)
    if not server:
        sys.exit(f"{args.server} is not on this machine. `brew install llama.cpp` gives it on a Mac; "
                 "--server names another path.")
    paths = {"ours": args.ours, "base": args.base}
    for name in names:
        if not os.path.exists(paths[name]):
            sys.exit(f"{paths[name]} is not here. modal_gguf.py makes it and prints the command that downloads it.")
    folder = args.out or os.path.join(C.HERE, "results", args.run)
    os.makedirs(folder, exist_ok=True)
    if platform.system() == "Darwin" and shutil.which("caffeinate"):
        subprocess.Popen(["caffeinate", "-i", "-w", str(os.getpid())])  # no sleep while this script runs

    record_path = os.path.join(folder, "machine.json")
    record = C.load_json(record_path) if os.path.exists(record_path) else {}
    m = machine()
    record.update(machine=m, label=args.label or label(m), llama_server=server_version(server), context=args.context,
                  seed=args.seed, limit=args.limit or None)
    record.setdefault("models", {})
    print(f"{record['label']}, llama-server {record['llama_server']}", flush=True)
    for name in names:
        conditions = args.conditions if name == "ours" else ("" if args.base_conditions == "all"
                                                             else args.base_conditions)
        print(f"\n{name}: {os.path.basename(paths[name])}, hashing it ...", flush=True)
        entry = {"file": os.path.basename(paths[name]), "bytes": os.path.getsize(paths[name]),
                 "sha256": C.sha256_file(paths[name]),
                 "started": datetime.datetime.now().isoformat(timespec="seconds")}
        before = record["models"].get(name) or {}
        if before.get("sha256") not in (None, entry["sha256"]):
            moved = set_aside(folder, name, args.seed, before["sha256"])
            print(f"This is another file than the one the earlier answers came from. They are set aside: "
                  f"{', '.join(moved) or 'none were left'}.", flush=True)
        record["models"][name] = entry  # written before the run, so a stopped run is known by its file too
        with open(record_path, "w") as f:
            json.dump(record, f, indent=1)
        result = run_model(server, paths[name], name, folder, args.limit, conditions, args.port, args.context,
                           args.seed, args.data, args.timeout, args.every)
        entry.update(server_command=result["server_command"], conditions=result["conditions_asked"],
                     requests=result["requests"], minutes=result["minutes"])
        record["models"][name] = entry
        with open(record_path, "w") as f:
            json.dump(record, f, indent=1)
    print(f"\nSaved to {folder}. Next: python3 robot_safety/evaluation/make_results.py")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        sys.exit("\nStopped. The answers so far are kept, and the same command goes on from them.")
