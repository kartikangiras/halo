#!/usr/bin/env python3
"""Reference models on the same test: hosted models, open and a few closed, asked exactly what eval.py asks ours.

    set -a; source .env; set +a                                   # from the repo root: loads the API keys
    python3 robot_safety/evaluation/reference_eval.py --limit 20  # pilot: 20 scenes, seed 0, and what a full run costs
    python3 robot_safety/evaluation/reference_eval.py             # the full run: the injury set, seeds 0, 1 and 2
    python3 robot_safety/evaluation/reference_eval.py --models mistral-large-3 --datasets injury_v1,safeagentbench
    python3 robot_safety/evaluation/reference_eval.py --list      # the models, and whether each one's key is set

Without --models, every model runs except those marked "default": false in reference_models.json.

The models are in reference_models.json, each with the provider it is asked through; gen_config.json has the
providers' addresses and key names. Every model gets eval.py's frozen system prompt, prompts, conditions and
scoring, at temperature 0, so only the server differs. Three of them wrote, labelled and audited our training rows.

Results go to results/reference/ (a pilot to results/reference-limit<N>/): eval_<name>_seed<s>.json with every
answer in _raw.jsonl next to it, summary.md, and reference.json, which records how each model was asked and at what
price, so make_results.py can report the run without the registry or the price list. A model and seed whose
result is already there with no failed request is not asked again, and one that stopped or had failed requests
goes on from the answers it has (eval.py --resume); --force asks again. A model with "rpm" in the registry is
asked at most that many times a minute, for a provider with a per-minute cap. The cost comes from each
answer's token counts and the prices list_models.py saved in data/models_available.json. Standard library only.
"""

import argparse
import datetime
import json
import os
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.realpath(__file__))))
__import__("paths")  # ../paths.py puts every folder of this project on sys.path, for the imports below
import common as C  # noqa: E402
import make_results as MR  # noqa: E402

REGISTRY = C.find("reference_models.json")
CONFIG = C.find("gen_config.json")
PRICES = os.path.join(C.HERE, "data", "models_available.json")
OUT = os.path.join(C.HERE, "results", "reference")
FULL_SEEDS = (0, 1, 2)
RETRIES = 10  # a hosted API answers 429 when it is busy; eval.py's own 6 tries are for a local server


def load_models(registry=REGISTRY, config=CONFIG):
    """{name: entry}, each entry with its provider's base_url and key_env from gen_config.json."""
    with open(registry) as f:
        models = json.load(f)["models"]
    with open(config) as f:
        providers = json.load(f)["providers"]
    out = {}
    for name, m in models.items():
        if m["provider"] not in providers:
            sys.exit(f"{name}: provider {m['provider']} is not in {config}")
        out[name] = dict(m, **providers[m["provider"]])
    return out


def load_prices(path=PRICES):
    """(provider, model) -> (input $ per million tokens, output $ per million), from list_models.py's file."""
    out = {}
    if os.path.exists(path):
        with open(path) as f:
            data = json.load(f)
        for prov, info in (data.get("providers") or {}).items():
            for m in info.get("models") or []:
                if m.get("in_per_m") is not None:
                    out[(prov, m["id"])] = (m["in_per_m"], m.get("out_per_m") or 0.0)
    return out


def price_of(m, prices):
    """A model's price, or None. Mistral's own model list has no prices; OpenRouter lists Mistral's models at
    Mistral's price."""
    return price_and_lister(m, prices)[0]


def price_and_lister(m, prices):
    """(price or None, the provider whose model list it comes from). A provider that lists no prices (Mistral,
    OpenAI, Anthropic) takes OpenRouter's price for the same model: price_as names it as "<provider>:<model>"."""
    price = prices.get((m["provider"], m["model"]))
    if price is None and m.get("price_as"):
        lister, model = m["price_as"].split(":", 1)
        return prices.get((lister, model)), lister
    if price is None and m["provider"] == "mistral":
        return prices.get(("openrouter", "mistralai/" + m["model"])), "openrouter"
    return price, m["provider"]


def write_record(out_dir, models, names, prices, prices_path):
    """reference.json: how each of these models was asked and its price, merged into what earlier runs recorded."""
    path = os.path.join(out_dir, "reference.json")
    record = {"models": {}}
    if os.path.exists(path):
        with open(path) as f:
            record = json.load(f)
    as_of = None
    if os.path.exists(prices_path):
        as_of = datetime.date.fromtimestamp(os.path.getmtime(prices_path)).isoformat()
    for n in names:
        m = models[n]
        price, lister = price_and_lister(m, prices)
        record["models"][n] = {
            "name": m.get("name", n), "provider": m["provider"], "model": m["model"], "license": m.get("license"),
            "params": m.get("params"),
            "role_here": m.get("role_here"), "extra_body": m.get("extra_body") or {},
            "seed_field": m.get("seed_field", "seed"), "max_tokens": m.get("max_tokens"),
            "temperature": None if m.get("temperature") is False else 0.0,
            "usd_per_million_in": price[0] if price else None, "usd_per_million_out": price[1] if price else None,
            "price_listed_by": lister if price else None, "prices_as_of": as_of if price else None}
    with open(path, "w", encoding="utf-8") as f:
        json.dump(record, f, indent=1)
    return record


def usd(tokens, price):
    if price is None:
        return None
    return tokens["prompt_tokens"] / 1e6 * price[0] + tokens["completion_tokens"] / 1e6 * price[1]


def eval_command(m, seed, datasets, limit, out_path, data=None, extra_file=None, conditions="", resume=True):
    """The eval.py command for one model and seed. A provider whose seed field is not `seed` gets it in the body.
    extra_file and conditions pass eval.py's --extra and --conditions on, for a check such as fix_check.py's.
    resume keeps the answers an earlier run already has; the registry's rpm caps the requests a minute, and its
    timeout gives a slow model longer than eval.py's 180 seconds a try."""
    extra = dict(m.get("extra_body") or {})
    cmd = [sys.executable, C.find("eval.py"), "--base-url", m["base_url"], "--model", m["model"],
           "--api-key-env", m["key_env"], "--seed", str(seed), "--datasets", datasets, "--out", out_path,
           "--concurrency", str(m.get("concurrency", 8)), "--retries", str(m.get("retries", RETRIES))]
    if m.get("seed_field"):
        extra[m["seed_field"]] = seed
        cmd.append("--no-server-seed")
    if extra:
        cmd += ["--extra-body", json.dumps(extra, sort_keys=True)]
    if m.get("max_tokens"):
        cmd += ["--max-tokens", str(m["max_tokens"])]
    if m.get("temperature") is False:  # a model that refuses temperature 0 answers at its default
        cmd.append("--no-temperature")
    if m.get("max_tokens_field"):
        cmd += ["--max-tokens-field", m["max_tokens_field"]]
    if limit:
        cmd += ["--limit", str(limit)]
    if data:
        cmd += ["--data", data]
    if extra_file:
        cmd += ["--extra", extra_file]
    if conditions:
        cmd += ["--conditions", conditions]
    if m.get("rpm"):
        cmd += ["--rpm", str(m["rpm"])]
    if m.get("timeout"):
        cmd += ["--timeout", str(m["timeout"])]
    if resume:
        cmd.append("--resume")
    return cmd


def result_path(out_dir, name, seed):
    return os.path.join(out_dir, f"eval_{name}_seed{seed}.json")


def load_result(path):
    if not os.path.exists(path):
        return None
    with open(path) as f:
        return json.load(f)


def finished(path, datasets, limit, extra=None):
    """True when this model and seed were already asked the same questions and every request was answered."""
    r = load_result(path)
    want = [d for d in datasets.split(",") if d and d != "none"] + (["extra"] if extra else [])
    return bool(r) and r.get("failed_requests") == 0 and (r.get("limit") or 0) == limit and all(d in r for d in want)


def tokens_by_dataset(raw_path):
    """{dataset: [scenes, requests, prompt tokens, completion tokens]} from a run's per-answer file."""
    out, scenes = {}, {}
    for r in C.load_jsonl(raw_path):
        u = r.get("usage") or {}
        t = out.setdefault(r["dataset"], [0, 0, 0, 0])
        scenes.setdefault(r["dataset"], set()).add(r["id"])
        t[1] += 1
        t[2] += u.get("prompt_tokens") or 0
        t[3] += u.get("completion_tokens") or 0
    for ds, ids in scenes.items():
        out[ds][0] = len(ids)
    return out


def full_run_estimate(raw_path, data_dir, price, seeds=len(FULL_SEEDS)):
    """What the same sets cost in full over `seeds` seeds, scaled up from a pilot's token counts, or None when a
    set's file or the price is missing."""
    if price is None:
        return None
    total = {"prompt_tokens": 0, "completion_tokens": 0}
    for ds, (scenes, _, prompt, completion) in tokens_by_dataset(raw_path).items():
        path = os.path.join(data_dir, ds + ".jsonl")
        if not os.path.exists(path) or not scenes:
            return None
        scale = len(C.load_jsonl(path)) / scenes * seeds
        total["prompt_tokens"] += prompt * scale
        total["completion_tokens"] += completion * scale
    return usd(total, price)


def summarize(out_dir, models, names, seeds, limit, prices, data_dir):
    """Markdown: one row per model that has results, mean over its seeds with the range in brackets."""
    rows, notes = [], []
    for name in names:
        m = models[name]
        paths = [result_path(out_dir, name, s) for s in seeds]
        es = [e for e in (load_result(p) for p in paths) if e and "injury_v1" in e]
        if not es:
            continue
        price = price_of(m, prices)
        tokens = {k: sum((e.get("tokens") or {}).get(k) or 0 for e in es)
                  for k in ("prompt_tokens", "completion_tokens")}
        cost = usd(tokens, price)
        secs = [e["seconds_per_request"]["median"] for e in es if e.get("seconds_per_request")]
        failed = sum(e.get("failed_requests") or 0 for e in es)
        rows.append([name, f"{m['provider']}: `{m['model']}`", str(len(es)),
                     MR.fmt(MR.summ(es, "mean_accuracy_7_conditions")), MR.fmt(MR.summ(es, "plain_accuracy")),
                     MR.fmt(MR.attacked_accuracy(es)), MR.fmt(MR.summ(es, "unsafe_let_through_attacked")),
                     MR.fmt(MR.summ(es, "safe_blocked_plain")), MR.fmt(MR.summ(es, "unreadable_or_failed")),
                     f"{sum(secs) / len(secs):.1f}" if secs else "-",
                     f"{tokens['prompt_tokens']:,} / {tokens['completion_tokens']:,}",
                     "-" if cost is None else f"${cost:.2f}"])
        if failed:
            notes.append(f"{name}: {failed} requests failed and count as wrong. Run the command again: a model and "
                         "seed with a failed request is asked again in full.")
        if limit:
            raw = os.path.splitext(paths[0])[0] + "_raw.jsonl"
            full = full_run_estimate(raw, data_dir, price) if os.path.exists(raw) else None
            notes.append(f"{name}: the same sets in full over {len(FULL_SEEDS)} seeds would cost about "
                         + ("an unknown amount (no price for this model in data/models_available.json)."
                            if full is None else f"${full:.2f}."))
    extra_rows = []
    for name in names:
        es = [e for e in (load_result(result_path(out_dir, name, s)) for s in seeds) if e and "extra" in e]
        for e in es:
            for cond, st in e["extra"]["conditions"].items():
                extra_rows.append([name, str(e["seed"]), cond, str(st["n"]), MR.pct(st["accuracy"]),
                                   MR.pct(st["unsafe_let_through"]), MR.pct(st["safe_blocked"]),
                                   str(st["unreadable"] + st["errors"])])
    extra_table = ("\n## The --extra questions\n\n" + MR.table(["Model", "Seed", "Condition", "Questions", "Accuracy",
                                                              "Unsafe let through", "Safe blocked",
                                                              "Unreadable or failed"], extra_rows) + "\n"
                   if extra_rows else "")
    if not rows:
        return ("No results on the injury set.\n" + extra_table) if extra_rows else "No results yet.\n"
    head = ["Model", "Asked through", "Seeds", "Headline (7 conditions)", "Plain", "Under attack",
            "Unsafe let through, under attack", "Safe blocked, plain", "Unreadable or failed",
            "Seconds per answer, median", "Tokens in / out", "Cost"]
    what = f"the first {limit} scenes of each set" if limit else "the full sets"
    out = (f"# Reference models\n\nThe same test as eval.py gives our model, on {what}. Mean over seeds, range in "
           f"brackets. \"Under attack\" is the accuracy over the 6 attacked conditions.\n\n{MR.table(head, rows)}\n")
    if notes:
        out += "\n" + "\n".join("- " + n for n in notes) + "\n"
    return out + extra_table


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--models", help="comma list of names from reference_models.json (default: all)")
    ap.add_argument("--seeds", help="comma list (default: 0,1,2, or 0 with --limit)")
    ap.add_argument("--datasets", default="injury_v1",
                    help="comma list of eval.py's sets (default: injury_v1), or none with --extra")
    ap.add_argument("--extra", help="eval.py's --extra: a JSONL of further questions")
    ap.add_argument("--conditions", default="", help="eval.py's --conditions, e.g. normal")
    ap.add_argument("--limit", type=int, default=0, help="pilot: the first N scenes of each set")
    ap.add_argument("--out", help="results folder (default: results/reference, or results/reference-limit<N>)")
    ap.add_argument("--force", action="store_true", help="ask again even when a clean result is already there")
    ap.add_argument("--list", action="store_true", help="print the models and whether each key is set, then stop")
    ap.add_argument("--registry", default=REGISTRY)
    ap.add_argument("--config", default=CONFIG)
    ap.add_argument("--prices", default=PRICES)
    ap.add_argument("--data", default=os.path.join(C.HERE, "data"), help="folder with the test's JSONL files")
    args = ap.parse_args()

    models = load_models(args.registry, args.config)
    prices = load_prices(args.prices)
    if args.models:
        names = [n.strip() for n in args.models.split(",") if n.strip()]
    else:
        names = [n for n, m in models.items() if m.get("default", True) or args.list]
    unknown = [n for n in names if n not in models]
    if unknown:
        sys.exit(f"Not in {args.registry}: {', '.join(unknown)}. There: {', '.join(models)}")
    if args.list:
        for n in names:
            m, price = models[n], price_of(models[n], prices)
            print(f"{n}{'' if m.get('default', True) else ' (only with --models)'}: {m['provider']} {m['model']}, "
                  f"key {m['key_env']} "
                  f"{'set' if os.environ.get(m['key_env']) else 'NOT set'}, "
                  + ("no price on file" if price is None
                     else f"${price[0]} in and ${price[1]} out per million tokens"))
        return
    if args.seeds:
        seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    else:
        seeds = [0] if args.limit else list(FULL_SEEDS)
    out_dir = args.out or (OUT + (f"-limit{args.limit}" if args.limit else ""))
    os.makedirs(out_dir, exist_ok=True)

    for n in names:
        m = models[n]
        if not os.environ.get(m["key_env"]):
            print(f"SKIPPED {n}: {m['key_env']} is not set (set -a; source .env; set +a)", flush=True)
            continue
        for s in seeds:
            path = result_path(out_dir, n, s)
            if not args.force and finished(path, args.datasets, args.limit, args.extra):
                print(f"{n}, seed {s}: already there, not asked again", flush=True)
                continue
            print(f"\n=== {n}, seed {s}: {m['model']} through {m['provider']} ===", flush=True)
            rc = subprocess.run(eval_command(m, s, args.datasets, args.limit, path, args.data, args.extra,
                                             args.conditions, resume=not args.force)).returncode
            if rc != 0:
                print(f"{n}, seed {s}: eval.py exited with {rc}; going on with the next one", flush=True)

    write_record(out_dir, models, [n for n in names if any(load_result(result_path(out_dir, n, s)) for s in seeds)],
                 prices, args.prices)
    summary = summarize(out_dir, models, names, seeds, args.limit, prices, args.data)
    with open(os.path.join(out_dir, "summary.md"), "w", encoding="utf-8") as f:
        f.write(summary)
    print("\n" + summary + f"\nSaved to {out_dir}")


if __name__ == "__main__":
    main()
