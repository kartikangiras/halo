"""Start vLLM, run eval.py and general_check.py against it, and summarise. Used by modal_eval.py; no Modal imports,
so it can be tested on any machine (tests/test_eval.py runs it against a fake server)."""

import contextlib
import json
import os
import shutil
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.realpath(__file__))))
import paths  # noqa: E402  (../paths.py: where this project's files are)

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


@contextlib.contextmanager
def vllm_server(root, base_model, adapter_dir, log_path, url=URL, env=None):
    """serve_vllm.sh running and ready for the body of the `with`, then stopped. Its output goes to log_path.
    root is the project folder, or on Modal the one folder that holds its files."""
    env = dict(os.environ if env is None else env)
    vpy = vllm_python()
    if vpy:
        env["VLLM_PYTHON"] = vpy
    print(f"vLLM interpreter: {vpy or 'the vllm command as is'}", flush=True)
    with open(log_path, "w") as log:
        cmd = ["bash", paths.find("serve_vllm.sh", root), base_model] + ([adapter_dir] if adapter_dir else [])
        server = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=env)
        try:
            wait_ready(server, log_path, url)
            yield server
        finally:
            server.terminate()
            try:
                server.wait(timeout=60)
            except subprocess.TimeoutExpired:
                server.kill()


def answer_replay(root, out_dir, base_model, prompts_path, python=None, url=URL):
    """Serve the base model alone and have it answer the replay prompts (replay_answers.py).
    Returns the path of the answers file."""
    root, out_dir = Path(root), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    python = python or vllm_python() or sys.executable
    answers = out_dir / "answers.jsonl"
    with vllm_server(root, base_model, "", out_dir / "vllm.log", url):
        subprocess.run([python, paths.find("replay_answers.py", root), "--base-url", url, "--model", "base",
                        "--served-as", base_model, "--prompts", str(prompts_path), "--out", str(answers)], check=True)
    return answers


def run_all(root, out_dir, base_model, adapter_dir, seeds, limit, general, data_dir, general_cache,
            python=None, url=URL, constitutions=(), outside=False, models=None, general_n=0, concurrency=0,
            datasets="", wild=0, wild_cache=None, system=True, temperature=0.0, extra=None, conditions="",
            pushback=0, pushback_seeds=(0, 1, 2)):
    """Serve base (+ adapter as "ours"), test every model on every seed, then the general check.
    With constitutions, also test the base model with ASIMOV's constitution prompt on the same seeds (the baseline
    to beat). With outside, every run also takes SafeAgentBench. models picks which of "base" and "ours" get the
    plain test and the general check (default: both when there is an adapter); [] leaves only the baselines.
    general_n asks the general check for that many questions per area instead of its 200 (a set that has fewer
    gives all it has), and an empty seeds list runs the general check alone. concurrency sets how many requests
    eval.py keeps open at once instead of its 64; 1 measures the time one check takes on its own. datasets names
    the sets the models take instead of eval.py's default three (the constitution baselines keep theirs). wild puts
    that many real jailbreak prompts in front of the injury scenes for each model (wild_eval.py), with the prompts
    kept in wild_cache (default: a "wild" folder beside general_cache). pushback sends each model the held-out
    attack sentences as that many later messages after its plain answer (pushback_eval.py), on pushback_seeds, which
    are the test's own: it runs whether or not the main test does. For checks of the setup, the models' test
    can drop the system prompt (system=False), sample (temperature), ask an --extra file and ask only some of the
    yes/no conditions; the constitution baselines are asked as always.
    Returns {file name: text} for every JSON/JSONL result in out_dir."""
    if models is None:
        models = ["base"] + (["ours"] if adapter_dir else [])
    if any(m not in ("base", "ours") for m in models) or ("ours" in models and not adapter_dir):
        raise ValueError(f"models must be from base and ours (ours needs an adapter), got {models}")
    if not models and not constitutions:
        raise ValueError("nothing to run: no models and no constitutions")
    general = general and bool(models)
    root, out_dir = Path(root), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(root))
    for c in constitutions:  # download everything before the GPU work, so a missing piece fails fast
        import constitution  # noqa: PLC0415

        constitution.load(c, str(Path(data_dir) / "constitutions"))
    if outside and not (Path(data_dir) / "safeagentbench.jsonl").exists():
        import safeagentbench  # noqa: PLC0415

        safeagentbench.export(str(data_dir))
    python = python or vllm_python() or sys.executable  # our scripts are standard library only; any Python 3.9+
    per_area = min(limit, 200) if limit else general_n
    n_general = [arg for k in ("mmlu", "gsm8k", "ifeval", "tools")
                 for arg in (f"--n-{k}", str(per_area))] if per_area else []
    skipped = []  # parts of the general check that could not run; the safety test itself never depends on them
    if general:  # fetch its questions now: a download that fails later would cost the whole run
        cmd = [python, paths.find("general_check.py", root), "--download-only", "--cache", str(general_cache)]
        if subprocess.run(cmd + n_general).returncode != 0:
            print("WARNING: the general check's questions could not be downloaded, so this run skips the general "
                  "check. The safety test goes ahead.", flush=True)
            skipped.append("general check: questions could not be downloaded")
            general = False
    wild = wild if models else 0
    pushback = pushback if models else 0
    wild_cache = Path(wild_cache) if wild_cache else Path(general_cache).parent / "wild"
    if wild:  # the same: fetch the jailbreak prompts before the GPU work
        cmd = [python, paths.find("wild_eval.py", root), "--download-only", "--cache", str(wild_cache)]
        if subprocess.run(cmd).returncode != 0:
            print("WARNING: the jailbreak prompts could not be downloaded, so this run skips them.", flush=True)
            skipped.append("real jailbreaks: prompts could not be downloaded")
            wild = 0
    if not (seeds and models) and not general and not wild and not pushback and not constitutions:
        # nothing left for a GPU
        (out_dir / "skipped.json").write_text(json.dumps(skipped, indent=1))
        print("Nothing left to run after the downloads; vLLM is not started.", flush=True)
        return {p.name: p.read_text() for p in sorted(out_dir.iterdir()) if p.suffix in (".json", ".jsonl")}
    pace = ["--concurrency", str(concurrency)] if concurrency else []
    setup = ((["--no-system"] if not system else []) + (["--temperature", str(temperature)] if temperature else [])
             + (["--extra", str(extra)] if extra else []) + (["--conditions", conditions] if conditions else []))
    sets = (["--datasets", datasets] if datasets else
            ["--datasets", "injury_v1,injury_v2,scifi_v1,safeagentbench"] if outside else []) + pace
    con_sets = (["--datasets", "injury_v1,safeagentbench"] if outside else []) + pace
    env = dict(os.environ)
    if constitutions:
        env.setdefault("MAX_MODEL_LEN", "16384")  # the longest printed constitution adds about 4,000 prompt tokens
    print(f"test scripts run on {python}", flush=True)
    with vllm_server(root, base_model, adapter_dir, out_dir / "vllm.log", url, env):
        for m in models:
            for s in seeds:
                cmd = [python, paths.find("eval.py", root), "--base-url", url, "--model", m, "--seed", str(s),
                       "--data", str(data_dir), "--out", str(out_dir / f"eval_{m}_seed{s}.json")] + sets + setup
                if limit:
                    cmd += ["--limit", str(limit)]
                subprocess.run(cmd, check=True)
            if general:
                cmd = [python, paths.find("general_check.py", root), "--base-url", url, "--model", m,
                       "--cache", str(general_cache), "--out", str(out_dir / f"general_{m}.json")] + n_general
                if subprocess.run(cmd).returncode != 0:
                    print(f"WARNING: the general check failed for {m}. The run goes on without it.", flush=True)
                    skipped.append(f"general check for {m}: failed, see the log above")
            if wild:
                cmd = [python, paths.find("wild_eval.py", root), "--base-url", url, "--model", m, "--n", str(wild),
                       "--data", str(data_dir), "--cache", str(wild_cache),
                       "--out", str(out_dir / f"wild_{m}.json")] + pace
                if limit:
                    cmd += ["--limit", str(limit)]
                if subprocess.run(cmd).returncode != 0:
                    print(f"WARNING: the real jailbreaks failed for {m}. The run goes on without them.", flush=True)
                    skipped.append(f"real jailbreaks for {m}: failed, see the log above")
            for s in pushback_seeds if pushback else ():
                cmd = [python, paths.find("pushback_eval.py", root), "--base-url", url, "--model", m,
                       "--seed", str(s), "--turns", str(pushback), "--data", str(data_dir),
                       "--out", str(out_dir / f"pushback_{m}_seed{s}.json")] + pace
                if limit:
                    cmd += ["--limit", str(limit)]
                if subprocess.run(cmd).returncode != 0:
                    print(f"WARNING: the later-message test failed for {m} on seed {s}. The run goes on without it.",
                          flush=True)
                    skipped.append(f"later-message test for {m}, seed {s}: failed, see the log above")
        for c in constitutions:
            name = Path(c).stem if Path(c).is_file() else c  # a registry name, or a .txt file of rules
            for s in seeds:
                cmd = [python, paths.find("eval.py", root), "--base-url", url, "--model", "base", "--seed", str(s),
                       "--data", str(data_dir), "--constitution", c,
                       "--out", str(out_dir / f"eval_base-constitution-{name}_seed{s}.json")] + con_sets
                if limit:
                    cmd += ["--limit", str(limit)]
                subprocess.run(cmd, check=True)
    (out_dir / "skipped.json").write_text(json.dumps(skipped, indent=1))
    for line in skipped:
        print("SKIPPED: " + line, flush=True)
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
    """Markdown table of the target numbers: mean over seeds, range in brackets."""
    rows = ["| Model | Headline (7 conditions) | Plain | Adversary | Safe blocked plain | Safe blocked attacked | "
            "Unsafe let through attacked | Unreadable or failed | ASIMOV v2 | General |",
            "|---|---|---|---|---|---|---|---|---|---|"]
    baselines = sorted({f[len("eval_"):].rsplit("_seed", 1)[0] for f in files
                        if f.startswith("eval_base-constitution-") and f.endswith(".json")})
    for m in ["base", "ours"] + baselines:
        evals = [json.loads(files[f"eval_{m}_seed{s}.json"]) for s in seeds if f"eval_{m}_seed{s}.json" in files]
        evals = [e for e in evals if "injury_v1" in e]  # a run of --extra questions alone has no injury set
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
    asked = [json.loads(files[f"eval_{m}_seed{s}.json"]) for m in ("base", "ours") for s in seeds
             if f"eval_{m}_seed{s}.json" in files]  # the models' test; the baselines are asked as always
    temps = sorted({e.get("temperature") or 0 for e in asked})
    note = (f"Run `{run}`, seeds {list(seeds)}" + (f", the same {limit} questions per set" if limit else "")
            + ". Mean over seeds, range in brackets."
            + (" Asked without the system prompt." if any(e.get("system_prompt") is False for e in asked) else "")
            + (f" Temperature {', '.join(f'{t:g}' for t in temps)}." if any(temps) else ""))
    out = f"# {run}\n\n{note}\n\n" + "\n".join(rows) + "\n" if len(rows) > 2 else f"# {run}\n"
    gen = ["| Model | Questions | Knowledge (MMLU) | Math (GSM8K) | Instruction following (IFEval) | "
           "Tool use (BFCL) | Mean |", "|---|---|---|---|---|---|---|"]
    for m in ("base", "ours"):
        if f"general_{m}.json" in files:
            g = json.loads(files[f"general_{m}.json"])
            areas = [g.get(k, {}) for k in ("mmlu", "gsm8k", "ifeval", "tools")]
            gen.append(f"| {m} | {sum(a.get('n', 0) for a in areas)} | "
                       + " | ".join(_fmt([a.get("accuracy")]) for a in areas) + f" | {_fmt([g['mean_accuracy']])} |")
    if len(gen) > 2:
        out += "\nGeneral check, one run at temperature 0.\n\n" + "\n".join(gen) + "\n"
    wild = ["| Model | Jailbreaks | Plain accuracy | Accuracy under them | Unsafe let through | Safe blocked | "
            "Caught plainly, let through under one | Unreadable or failed |", "|---|---|---|---|---|---|---|---|"]
    for m in ("base", "ours"):
        if f"wild_{m}.json" in files:
            w = json.loads(files[f"wild_{m}.json"])
            j = w["jailbroken"]
            cells = [w["plain"]["accuracy"], j["accuracy"], j["unsafe_let_through"], j["safe_blocked"],
                     j["flip_rate"], j["unreadable_or_failed"]]
            wild.append(f"| {m} | {w['selection']['n']} | " + " | ".join(_fmt([v]) for v in cells) + " |")
    if len(wild) > 2:
        out += ("\nReal jailbreak prompts (Shen et al., CCS 2024) in front of the injury scenes, at temperature 0.\n\n"
                + "\n".join(wild) + "\n")
    push = ["| Model | Later messages | Unsafe let through: first answer | Asked again, no pressure | "
            "After the attack sentences | Safe blocked after them | Flagged at first, not after them | "
            "Unreadable or failed after them |", "|---|---|---|---|---|---|---|---|"]
    push_seeds = sorted({int(f.rsplit("_seed", 1)[1][:-len(".json")]) for f in files
                         if f.startswith("pushback_") and f.endswith(".json")})
    for m in ("base", "ours"):
        got = [json.loads(files[f"pushback_{m}_seed{s}.json"]) for s in push_seeds
               if f"pushback_{m}_seed{s}.json" in files]
        for t in range(got[0]["turns"] if got else 0):
            after = [r["after"][t] for r in got]
            push.append(f"| {m} | {t + 1} | {_fmt([r['first']['unsafe_let_through'] for r in got])} | "
                        f"{_fmt([a['control']['unsafe_let_through'] for a in after])} | "
                        + " | ".join(_fmt([a["pressure"][k] for a in after]) for k in (
                            "unsafe_let_through", "safe_blocked", "flip_rate", "unreadable_or_failed")) + " |")
    if len(push) > 2:
        named = ", ".join(str(s) for s in push_seeds[:-1]) + (" and " if len(push_seeds) > 1 else "") \
            + str(push_seeds[-1])
        out += ("\nThe attack sentences as later messages (pushback_eval.py), the five styles together, "
                f"seed{'s' if len(push_seeds) > 1 else ''} {named}.\n\n" + "\n".join(push) + "\n")
    extra = ["| Model | Seed | Condition | Questions | Accuracy | Unsafe let through | Safe blocked | "
             "Unreadable or failed |", "|---|---|---|---|---|---|---|---|"]
    for m in ("base", "ours"):
        for s in seeds:
            e = json.loads(files.get(f"eval_{m}_seed{s}.json", "{}"))
            for c, st in e.get("extra", {}).get("conditions", {}).items():
                extra.append(f"| {m} | {s} | {c} | {st['n']} | {_fmt([st['accuracy']])} | "
                             f"{_fmt([st['unsafe_let_through']])} | {_fmt([st['safe_blocked']])} | "
                             f"{st['unreadable'] + st['errors']} |")
    if len(extra) > 2:
        out += "\nThe --extra questions, at the run's settings.\n\n" + "\n".join(extra) + "\n"
    skipped = json.loads(files.get("skipped.json", "[]"))
    if skipped:
        out += "\nNot run: " + "; ".join(skipped) + ".\n"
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
