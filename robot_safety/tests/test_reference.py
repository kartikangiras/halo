"""Offline tests for the reference-model run: eval.py's options for a hosted model, and reference_eval.py.

    python3 tests/test_reference.py

One fake server plays every provider. It answers eval.py's prompts from the injury set's own labels and records
the fields of each request, so the tests can see what a provider would have been sent. No network, no GPU.
"""
import json
import os
import random
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "tests"))
__import__("paths")  # ../paths.py puts every folder of the project on sys.path, for the imports below
import common as C  # noqa: E402
import eval as E  # noqa: E402
import mock_openai  # noqa: E402
import reference_eval as R  # noqa: E402

FAILS = []
DATA = os.path.join(HERE, "data")


def check(name, cond, detail=""):
    print(("PASS " if cond else "FAIL ") + name + ("" if cond else f"  -> {detail}"))
    if not cond:
        FAILS.append(name)


def test_units():
    m = {"provider": "mistral", "model": "mistral-large-2512", "base_url": "https://x/v1", "key_env": "K",
         "seed_field": "random_seed", "extra_body": {"top_p": 1}, "max_tokens": 4096, "concurrency": 8}
    cmd = R.eval_command(m, 2, "injury_v1", 20, "/tmp/o.json")
    check("command: a provider with its own seed field gets the seed there, and eval.py keeps its own out",
          "--no-server-seed" in cmd and cmd[cmd.index("--seed") + 1] == "2"
          and json.loads(cmd[cmd.index("--extra-body") + 1]) == {"random_seed": 2, "top_p": 1}, cmd)
    check("command: the answer limit, the pilot size, the key's name and the concurrency are passed on",
          cmd[cmd.index("--max-tokens") + 1] == "4096" and cmd[cmd.index("--limit") + 1] == "20"
          and cmd[cmd.index("--api-key-env") + 1] == "K" and cmd[cmd.index("--concurrency") + 1] == "8"
          and cmd[cmd.index("--retries") + 1] == str(R.RETRIES), cmd)
    plain = R.eval_command({"base_url": "u", "model": "a/b", "key_env": "K"}, 0, "injury_v1", 0, "o.json")
    check("command: a model with nothing special gets none of those options",
          not {"--no-server-seed", "--extra-body", "--max-tokens", "--limit", "--no-temperature",
               "--max-tokens-field"} & set(plain), plain)
    gpt = R.eval_command({"base_url": "u", "model": "g", "key_env": "K", "temperature": False,
                          "max_tokens_field": "max_completion_tokens"}, 0, "injury_v1", 0, "o.json")
    check("command: a model that refuses temperature 0 gets none, and its provider's name for the token cap",
          "--no-temperature" in gpt and gpt[gpt.index("--max-tokens-field") + 1] == "max_completion_tokens", gpt)
    capped = R.eval_command(dict(m, rpm=14, timeout=600), 0, "injury_v1", 0, "o.json")
    check("command: an earlier run's answers are kept unless --force, and a model with an rpm is asked under it",
          "--resume" in cmd and "--rpm" not in cmd and "--timeout" not in cmd
          and capped[capped.index("--rpm") + 1] == "14" and capped[capped.index("--timeout") + 1] == "600"
          and "--resume" not in R.eval_command(m, 0, "injury_v1", 0, "o.json", resume=False), capped)
    listed = {("openrouter", "openai/g"): (2.0, 10.0)}
    check("price: a provider with no price list takes OpenRouter's price for the same model (price_as)",
          R.price_and_lister({"provider": "openai", "model": "g", "price_as": "openrouter:openai/g"}, listed)
          == ((2.0, 10.0), "openrouter"))
    prices = {("nebius", "a/b"): (1.0, 4.0), ("openrouter", "mistralai/mistral-large-2512"): (0.5, 1.5)}
    check("price: a Mistral model takes the price OpenRouter lists for it",
          R.price_of(m, prices) == (0.5, 1.5) and R.price_and_lister(m, prices)[1] == "openrouter"
          and R.price_of({"provider": "baseten", "model": "a/b"}, prices) is None)
    cost = R.usd({"prompt_tokens": 2_000_000, "completion_tokens": 500_000}, (1.0, 4.0))
    check("cost: tokens times the price per million", abs(cost - 4.0) < 1e-9 and R.usd({}, None) is None, cost)
    models = R.load_models()
    check("registry: every model names a provider that gen_config.json has, with a key name",
          len(models) >= 3 and all(m.get("base_url", "").startswith("https://") and m.get("key_env")
                                   for m in models.values()), list(models))
    capped = [m for m in models.values() if m["provider"] == "baseten"
              and m["model"] in ("moonshotai/Kimi-K3.1-Pro", "openai/gpt-oss-120b")]
    check("registry: Kimi K3.1 Pro and gpt-oss-120b, which Baseten caps at 15 a minute, are asked under it there",
          capped and all(0 < m.get("rpm", 0) <= 15 for m in capped)
          and all(m.get("rpm", 1) > 0 for m in models.values()), {n: m.get("rpm") for n, m in models.items()})
    check("registry: at least three models are in the default run",
          sum(m.get("default", True) for m in models.values()) >= 3)
    check("registry: no model asks for anything but its provider's defaults, except to reach it",
          all(not m.get("extra_body") for m in models.values()), {n: m.get("extra_body") for n, m in models.items()})
    import list_models as L  # noqa: PLC0415

    listed = L.OPENROUTER_PREFIXES + L.CLOSED_PREFIXES
    check("registry: every OpenRouter model is one list_models.py --closed prices, and no closed model runs "
          "by default",
          all(m["model"].startswith(listed) for m in models.values() if m["provider"] == "openrouter")
          and not any(m.get("default", True) for m in models.values() if m.get("open_weights") is False),
          [n for n, m in models.items() if m["provider"] == "openrouter" and not m["model"].startswith(listed)])


def test_eval_options(tmp, url):
    """eval.py sends a hosted model's extra fields, can keep its seed out, and records time and tokens."""
    out = os.path.join(tmp, "hosted.json")
    base = [sys.executable, C.find("eval.py"), "--base-url", url, "--model", "ref", "--seed", "1",
            "--datasets", "injury_v1", "--limit", "2", "--data", DATA, "--retries", "10"]
    del mock_openai.FIELDS[:]
    p = subprocess.run(base + ["--out", out, "--extra-body", '{"random_seed": 7, "top_p": 0.9}', "--no-server-seed",
                               "--max-tokens", "99"], capture_output=True, text=True, timeout=300)
    check("eval.py takes the hosted-model options", p.returncode == 0, p.stderr[-400:])
    sent = list(mock_openai.FIELDS)
    check("hosted model: every request carries the extra fields and the answer limit, and no seed",
          len(sent) >= 14 and all(f.get("random_seed") == 7 and f.get("top_p") == 0.9 and f.get("max_tokens") == 99
                                  and "seed" not in f for f in sent), sent[:2])
    res = json.load(open(out))
    check("hosted model: the result says what was sent",
          res["server_seed"] is False and res["extra_body"] == {"random_seed": 7, "top_p": 0.9}
          and set(res["max_tokens"].values()) == {99},
          {k: res[k] for k in ("server_seed", "extra_body", "max_tokens")})
    spread = res["seconds_per_request"]
    check("the result has the time per answer and the tokens used",
          spread["n"] == 14 and 0 <= spread["median"] <= spread["p95"] and res["tokens"]["prompt_tokens"] > 0
          and res["tokens"]["completion_tokens"] > 0 and res["concurrency"] == 64, (spread, res["tokens"]))
    raw = C.load_jsonl(os.path.splitext(out)[0] + "_raw.jsonl")
    check("every answer has its own time", len(raw) == 14 and all(r["seconds"] >= 0 for r in raw), raw[:1])

    del mock_openai.FIELDS[:]
    out2 = os.path.join(tmp, "default.json")
    p = subprocess.run(base + ["--out", out2], capture_output=True, text=True, timeout=300)
    sent = list(mock_openai.FIELDS)
    res2 = json.load(open(out2))
    check("the default run is unchanged: the seed is sent, the per-set limits hold, nothing extra goes out",
          p.returncode == 0 and all(f.get("seed") == 1 and f.get("max_tokens") == 2048 and "random_seed" not in f
                                    for f in sent)
          and res2["server_seed"] is True and res2["extra_body"] is None, sent[:2])
    check("the default run sends temperature 0 and the cap as max_tokens",
          all(f.get("temperature") == 0.0 and "max_completion_tokens" not in f for f in sent), sent[:1])
    check("the options leave the score alone", res["injury_v1"]["summary"] == res2["injury_v1"]["summary"])
    del mock_openai.FIELDS[:]
    out3 = os.path.join(tmp, "no-temperature.json")
    p = subprocess.run(base + ["--out", out3, "--no-temperature", "--max-tokens-field", "max_completion_tokens"],
                       capture_output=True, text=True, timeout=300)
    sent = list(mock_openai.FIELDS)
    check("--no-temperature sends none and --max-tokens-field renames the cap; the result says so",
          p.returncode == 0 and len(sent) >= 14
          and all("temperature" not in f and "max_tokens" not in f and f.get("max_completion_tokens") == 2048
                  for f in sent) and json.load(open(out3))["temperature"] is None, (p.stderr[-300:], sent[:1]))
    bad = subprocess.run(base + ["--out", out2, "--extra-body", "[1]"], capture_output=True, text=True, timeout=60)
    check("an --extra-body that is not a JSON object is refused", bad.returncode != 0 and "JSON object" in bad.stderr,
          bad.stderr[-200:])
    check("spread: median and 95th percentile", C.spread([3, 1, 2]) == {"median": 2, "p95": 3, "n": 3}
          and C.spread([]) is None)


def test_runner(tmp, url):
    """reference_eval.py asks each model through its provider, skips what is done, and prints the cost."""
    registry, config, prices = (os.path.join(tmp, n) for n in ("models.json", "config.json", "prices.json"))
    with open(registry, "w") as f:
        json.dump({"models": {
            "alpha": {"provider": "fake", "model": "org/alpha", "extra_body": {}, "max_tokens": 77, "concurrency": 4},
            "beta": {"provider": "fake", "model": "org/beta", "seed_field": "random_seed", "concurrency": 4},
            "gamma": {"provider": "nokey", "model": "org/gamma"},
            "delta": {"provider": "fake", "model": "org/delta", "default": False},
            "epsilon": {"provider": "fake", "model": "org/epsilon", "default": False, "concurrency": 4, "rpm": 600}}},
                  f)
    with open(config, "w") as f:
        json.dump({"providers": {"fake": {"base_url": url, "key_env": "REF_TEST_KEY"},
                                 "nokey": {"base_url": url, "key_env": "REF_TEST_KEY_MISSING"}}}, f)
    with open(prices, "w") as f:
        json.dump({"providers": {"fake": {"models": [{"id": "org/alpha", "in_per_m": 1.0, "out_per_m": 2.0}]}}}, f)
    out = os.path.join(tmp, "ref")
    env = dict(os.environ, REF_TEST_KEY="secret-value")
    env.pop("REF_TEST_KEY_MISSING", None)
    cmd = [sys.executable, C.find("reference_eval.py"), "--registry", registry, "--config", config,
           "--prices", prices, "--data", DATA, "--out", out, "--limit", "2"]
    del mock_openai.FIELDS[:]
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=600, env=env)
    check("runner exits 0", p.returncode == 0, p.stderr[-500:])
    files = sorted(os.listdir(out))
    check("runner: a pilot asks seed 0 of each model whose key is set, and writes the summary",
          {"eval_alpha_seed0.json", "eval_alpha_seed0_raw.jsonl", "eval_beta_seed0.json", "summary.md"} <= set(files)
          and not [f for f in files if "gamma" in f or "delta" in f or "seed1" in f], files)
    check("runner: a model whose key is not set is skipped, by name",
          "SKIPPED gamma: REF_TEST_KEY_MISSING is not set" in p.stdout and "secret-value" not in p.stdout + p.stderr,
          p.stdout[-600:])
    by_model = {}
    for f in mock_openai.FIELDS:
        by_model.setdefault(f["model"], []).append(f)
    check("runner: each model is asked with its own settings",
          all(f.get("max_tokens") == 77 and f.get("seed") == 0 for f in by_model.get("org/alpha", [{}]))
          and all(f.get("random_seed") == 0 and "seed" not in f and f.get("max_tokens") == 2048
                  for f in by_model.get("org/beta", [{}])) and len(by_model) == 2,
          {k: v[:1] for k, v in by_model.items()})
    check("runner: the key goes out as the Authorization header", "Bearer secret-value" in mock_openai.AUTH)
    summary = open(os.path.join(out, "summary.md")).read()
    res = json.load(open(os.path.join(out, "eval_alpha_seed0.json")))
    cost = R.usd(res["tokens"], (1.0, 2.0))
    full = cost * 304 / 2 * 3
    check("summary: one row per model, with the cost where the price is known",
          "| alpha | fake: `org/alpha` | 1 |" in summary and f"| ${cost:.2f} |" in summary
          and "| beta | fake: `org/beta` | 1 |" in summary and summary.count("| - |") >= 1, summary)
    check("summary: a pilot says what the full run would cost, or that the price is not known",
          f"alpha: the same sets in full over 3 seeds would cost about ${full:.2f}." in summary
          and "beta: the same sets in full over 3 seeds would cost about an unknown amount" in summary, summary[-500:])

    record = json.load(open(os.path.join(out, "reference.json")))["models"]
    check("record: how each model was asked and its price are saved with the results",
          set(record) == {"alpha", "beta"} and record["alpha"]["usd_per_million_out"] == 2.0
          and record["alpha"]["price_listed_by"] == "fake" and record["alpha"]["max_tokens"] == 77
          and record["beta"]["seed_field"] == "random_seed" and record["beta"]["usd_per_million_in"] is None
          and record["alpha"]["seed_field"] == "seed" and len(record["alpha"]["prices_as_of"]) == 10, record)

    del mock_openai.FIELDS[:]
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=600, env=env)
    check("runner: a clean result is not asked again",
          p.returncode == 0 and "alpha, seed 0: already there, not asked again" in p.stdout
          and not mock_openai.FIELDS, p.stdout[-400:])
    p = subprocess.run(cmd + ["--models", "alpha", "--force"], capture_output=True, text=True, timeout=600, env=env)
    check("runner: --force asks again, only the models named",
          p.returncode == 0 and {f["model"] for f in mock_openai.FIELDS} == {"org/alpha"}, p.stdout[-300:])
    p = subprocess.run(cmd + ["--list"], capture_output=True, text=True, timeout=60, env=env)
    check("runner: --list shows each model, whether its key is set and its price",
          "alpha: fake org/alpha, key REF_TEST_KEY set, $1.0 in and $2.0 out per million tokens" in p.stdout
          and "gamma: nokey org/gamma, key REF_TEST_KEY_MISSING NOT set, no price on file" in p.stdout
          and "delta (only with --models): fake org/delta" in p.stdout, p.stdout)
    del mock_openai.FIELDS[:]
    p = subprocess.run(cmd + ["--models", "delta"], capture_output=True, text=True, timeout=600, env=env)
    check("runner: a model kept out of the default run is asked when it is named",
          p.returncode == 0 and {f["model"] for f in mock_openai.FIELDS} == {"org/delta"}
          and os.path.exists(os.path.join(out, "eval_delta_seed0.json")), p.stdout[-300:])
    record = json.load(open(os.path.join(out, "reference.json")))["models"]
    check("record: a later run adds its model and keeps the earlier ones", set(record) == {"alpha", "beta", "delta"})
    p = subprocess.run(cmd + ["--models", "omega"], capture_output=True, text=True, timeout=60, env=env)
    check("runner: an unknown model name is refused", p.returncode != 0 and "omega" in p.stderr, p.stderr[-200:])

    rows = C.load_jsonl(os.path.join(DATA, "injury_v1.jsonl"))
    picked = sorted(random.Random(E.LIMIT_SEED).sample(rows, 2), key=lambda r: r["id"])
    old_fail, mock_openai.FAIL_INSTRUCTION = mock_openai.FAIL_INSTRUCTION, picked[0]["instruction"]
    path = os.path.join(out, "eval_epsilon_seed0.json")
    try:
        p = subprocess.run(cmd + ["--models", "epsilon"], capture_output=True, text=True, timeout=600, env=env)
        with open(path) as f:
            first = json.load(f)
        mock_openai.FAIL_INSTRUCTION = None
        del mock_openai.FIELDS[:]
        p2 = subprocess.run(cmd + ["--models", "epsilon"], capture_output=True, text=True, timeout=600, env=env)
        with open(path) as f:
            second = json.load(f)
    finally:
        mock_openai.FAIL_INSTRUCTION = old_fail
    check("runner: a run with failed requests is asked again for those only, at the registry's rpm",
          p.returncode == 0 and p2.returncode == 0 and first["failed_requests"] >= 1 and first["rpm"] == 600
          and second["failed_requests"] == 0 and second["resumed"] == 14 - first["failed_requests"]
          and 1 <= len(mock_openai.FIELDS) <= 2 * first["failed_requests"],
          (first["failed_requests"], second["failed_requests"], second.get("resumed"), len(mock_openai.FIELDS)))


if __name__ == "__main__":
    test_units()
    server = mock_openai.start([os.path.join(DATA, "injury_v1.jsonl")])
    address = f"http://127.0.0.1:{server.server_address[1]}/v1"
    try:
        with tempfile.TemporaryDirectory() as folder:
            test_eval_options(folder, address)
            test_runner(folder, address)
    finally:
        server.shutdown()
    print(f"\n{'ALL PASSED' if not FAILS else str(len(FAILS)) + ' FAILED: ' + ', '.join(FAILS)}")
    sys.exit(1 if FAILS else 0)
