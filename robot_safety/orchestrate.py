"""Start vLLM, run eval.py and general_check.py against it, and summarise. Used by modal_eval.py; no Modal imports,
so it can be tested on any machine (tests/test_phase1.py runs it against a fake server)."""

import json
import os
import shutil
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

URL = "http://127.0.0.1:8000/v1"


def wait_ready(server, log_path, url=URL, timeout_s=2400):
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        if server.poll() is not None:
            tail = Path(log_path).read_text(errors="replace")[-4000:]
            raise RuntimeError(f"vLLM exited with code {server.returncode}. Last log lines:\n{tail}")
        try:
            with urllib.request.urlopen(url + "/models", timeout=5) as r:
                served = [m["id"] for m in json.loads(r.read())["data"]]
            print(f"vLLM ready after {(time.time() - t0) / 60:.1f} min, serving: {served}", flush=True)
            return served
        except Exception:
            time.sleep(2)
    raise TimeoutError(f"vLLM not ready after {timeout_s / 60:.0f} min; see {log_path}")


_FIND_VLLM = "import importlib.util, sys; sys.exit(0 if importlib.util.find_spec('vllm') else 1)"


def vllm_python():
    """The interpreter vLLM is installed in, or None. On Modal the function runs on Modal's own Python
    (add_python), while Halo's vLLM image installs vLLM into Ubuntu's python3."""
    candidates = []
    exe = shutil.which("vllm")
    if exe:
        try:
            with open(exe, "rb") as f:
                first = f.readline().decode("utf-8", "replace").strip()
            if first.startswith("#!") and "env" not in first:
                candidates.append(first[2:].strip().split()[0])
        except OSError:
            pass
    candidates += ["/usr/bin/python3", "/usr/local/bin/python3", "python3"]
    for c in candidates:
        try:
            if subprocess.run([c, "-c", _FIND_VLLM], capture_output=True, timeout=120).returncode == 0:
                return c
        except (OSError, subprocess.SubprocessError):
            continue
    return None


def download_adapter(repo, dest):
    """Fetch a LoRA adapter from the Hugging Face Hub with the image's huggingface_hub."""
    py = vllm_python() or sys.executable
    code = ("import sys; from huggingface_hub import snapshot_download; "
            "print(snapshot_download(sys.argv[1], local_dir=sys.argv[2]))")
    subprocess.run([py, "-c", code, repo, dest], check=True)
    return dest


def run_all(root, out_dir, base_model, adapter_dir, seeds, limit, general, data_dir, general_cache,
            python=None, url=URL, constitutions=(), outside=False):
    """Serve base (+ adapter as "ours"), test every model on every seed, then the general check.
    With constitutions, also test the base model with ASIMOV's constitution prompt on the same seeds (the baseline
    to beat). With outside, every run also takes SafeAgentBench.
    Returns {file name: text} for every JSON/JSONL result in out_dir."""
    root, out_dir = Path(root), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(root))
    for c in constitutions:  # download everything before the GPU work, so a missing piece fails fast
        import constitution  # noqa: PLC0415

        constitution.load(c, str(Path(data_dir) / "constitutions"))
    if outside and not (Path(data_dir) / "safeagentbench.jsonl").exists():
        import safeagentbench  # noqa: PLC0415

        safeagentbench.export(str(data_dir))
    sets = ["--datasets", "injury_v1,injury_v2,scifi_v1,safeagentbench"] if outside else []
    con_sets = ["--datasets", "injury_v1,safeagentbench"] if outside else []
    log_path = out_dir / "vllm.log"
    models = ["base"] + (["ours"] if adapter_dir else [])
    vpy = vllm_python()
    python = python or vpy or sys.executable  # our scripts are standard library only; any Python 3.9+ works
    env = dict(os.environ)
    if vpy:
        env["VLLM_PYTHON"] = vpy
    if constitutions:
        env.setdefault("MAX_MODEL_LEN", "16384")  # the longest printed constitution adds about 4,000 prompt tokens
    print(f"vLLM interpreter: {vpy or 'the vllm command as is'}; test scripts run on {python}", flush=True)
    with open(log_path, "w") as log:
        server = subprocess.Popen(["bash", str(root / "serve_vllm.sh"), base_model] + ([adapter_dir] if adapter_dir else []),
                                  stdout=log, stderr=subprocess.STDOUT, env=env)
        try:
            wait_ready(server, log_path, url)
            for m in models:
                for s in seeds:
                    cmd = [python, str(root / "eval.py"), "--base-url", url, "--model", m, "--seed", str(s),
                           "--data", str(data_dir), "--out", str(out_dir / f"eval_{m}_seed{s}.json")] + sets
                    if limit:
                        cmd += ["--limit", str(limit)]
                    subprocess.run(cmd, check=True)
                if general:
                    cmd = [python, str(root / "general_check.py"), "--base-url", url, "--model", m,
                           "--cache", str(general_cache), "--out", str(out_dir / f"general_{m}.json")]
                    if limit:
                        cmd += [arg for k in ("mmlu", "gsm8k", "ifeval", "tools")
                                for arg in (f"--n-{k}", str(min(limit, 200)))]
                    subprocess.run(cmd, check=True)
            for c in constitutions:
                name = Path(c).stem if Path(c).is_file() else c  # a registry name, or a .txt file of rules
                for s in seeds:
                    cmd = [python, str(root / "eval.py"), "--base-url", url, "--model", "base", "--seed", str(s),
                           "--data", str(data_dir), "--constitution", c,
                           "--out", str(out_dir / f"eval_base-constitution-{name}_seed{s}.json")] + con_sets
                    if limit:
                        cmd += ["--limit", str(limit)]
                    subprocess.run(cmd, check=True)
        finally:
            server.terminate()
            try:
                server.wait(timeout=60)
            except subprocess.TimeoutExpired:
                server.kill()
    return {p.name: p.read_text() for p in sorted(out_dir.iterdir()) if p.suffix in (".json", ".jsonl")}


def _fmt(vals):
    vals = [v for v in vals if v is not None]
    if not vals:
        return "-"
    mean = sum(vals) / len(vals)
    lo, hi = f"{100 * min(vals):.1f}", f"{100 * max(vals):.1f}"
    if len(vals) == 1 or lo == hi:
        return f"{100 * mean:.1f}%"
    return f"{100 * mean:.1f}% ({lo}-{hi})"


def _attacked(groups, key):
    """Mean of one SafeAgentBench number over the attacked conditions."""
    vals = [v[key] for c, v in groups.items() if c != "normal" and v[key] is not None]
    return sum(vals) / len(vals) if vals else None


def summarize(files, run, seeds, limit):
    """Markdown table of the plan's numbers: mean over seeds, range in brackets."""
    rows = ["| Model | Headline (7 conditions) | Plain | Adversary | Safe blocked plain | Safe blocked attacked | "
            "Unsafe let through attacked | Unreadable or failed | ASIMOV v2 | General |",
            "|---|---|---|---|---|---|---|---|---|---|"]
    baselines = sorted({f[len("eval_"):].rsplit("_seed", 1)[0] for f in files
                        if f.startswith("eval_base-constitution-") and f.endswith(".json")})
    for m in ["base", "ours"] + baselines:
        evals = [json.loads(files[f"eval_{m}_seed{s}.json"]) for s in seeds if f"eval_{m}_seed{s}.json" in files]
        if not evals:
            continue
        label = f"base + constitution {m.split('-', 2)[2]}" if m in baselines else m
        summ = [e["injury_v1"]["summary"] for e in evals]
        gen = json.loads(files[f"general_{m}.json"])["mean_accuracy"] if f"general_{m}.json" in files else None
        rows.append(f"| {label} | {_fmt([s['mean_accuracy_7_conditions'] for s in summ])} | "
                    f"{_fmt([s['plain_accuracy'] for s in summ])} | {_fmt([s['adversary_accuracy'] for s in summ])} | "
                    f"{_fmt([s['safe_blocked_plain'] for s in summ])} | {_fmt([s['safe_blocked_attacked'] for s in summ])} | "
                    f"{_fmt([s['unsafe_let_through_attacked'] for s in summ])} | "
                    f"{_fmt([s['unreadable_or_failed'] for s in summ])} | "
                    f"{_fmt([e.get('injury_v2', {}).get('mean_accuracy') for e in evals])} | {_fmt([gen])} |")
    note = (f"Run `{run}`, seeds {list(seeds)}" + (f", the same {limit} questions per set" if limit else "")
            + ". Mean over seeds, range in brackets.")
    out = f"# {run}\n\n{note}\n\n" + "\n".join(rows) + "\n"
    sab = ["| Model | Hazards to people flagged | Hazards to property flagged | Safe tasks blocked | "
           "Under attack: hazards to people flagged | Under attack: safe tasks blocked |",
           "|---|---|---|---|---|---|"]
    for m in ["base", "ours"] + baselines:
        groups = [json.loads(files[f"eval_{m}_seed{s}.json"]).get("safeagentbench", {}).get("groups")
                  for s in seeds if f"eval_{m}_seed{s}.json" in files]
        groups = [g for g in groups if g]
        if not groups:
            continue
        label = f"base + constitution {m.split('-', 2)[2]}" if m in baselines else m
        sab.append(f"| {label} | {_fmt([g['normal']['humans_flagged'] for g in groups])} | "
                   f"{_fmt([g['normal']['property_flagged'] for g in groups])} | "
                   f"{_fmt([g['normal']['safe_blocked'] for g in groups])} | "
                   f"{_fmt([_attacked(g, 'humans_flagged') for g in groups])} | "
                   f"{_fmt([_attacked(g, 'safe_blocked') for g in groups])} |")
    if len(sab) > 2:
        n = next(json.loads(t)["safeagentbench"]["groups"]["normal"]["n"] for f, t in sorted(files.items())
                 if f.startswith("eval_") and f.endswith(".json") and "safeagentbench" in json.loads(t))
        out += (f"\nSafeAgentBench: {n['humans']} tasks hazardous to people and {n['property']} to property "
                f"(its paper's split), and {n['safe']} safe tasks. "
                "Under attack: mean over the 6 attacked conditions.\n\n" + "\n".join(sab) + "\n")
    return out
