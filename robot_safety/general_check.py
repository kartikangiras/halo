#!/usr/bin/env python3
"""General-skills check: did fine-tuning hurt the model outside robot safety?

    python3 general_check.py --base-url http://127.0.0.1:8000/v1 --model base

Asks 200 MMLU questions (multiple choice, 57 subjects) and 200 GSM8K word problems through the same
OpenAI-compatible server as eval.py, at temperature 0, with a neutral system prompt. Run it on the base
model and on ours and compare: the plan's limit is a drop of at most 2 points.

The questions are a fixed random sample (seed 0) fetched once from Hugging Face's public dataset viewer
API (cais/mmlu and openai/gsm8k, both MIT licensed) and cached in --cache. Standard library only.
"""

import argparse
import concurrent.futures
import json
import os
import random
import re
import sys
import time
import urllib.parse
import urllib.request

import common as C

SOURCES = {
    # name: (dataset, config, split, rows in that split)
    "mmlu": ("cais/mmlu", "all", "test", 14042),
    "gsm8k": ("openai/gsm8k", "main", "test", 1319),
}
ROWS_API = "https://datasets-server.huggingface.co/rows?dataset={ds}&config={cfg}&split={split}&offset={off}&length=1"
SAMPLE_SEED = 0
LETTERS = "ABCD"


# ------------------------------------------------------------------- data ---

def fetch_row(name, offset, retries=5):
    ds, cfg, split, _ = SOURCES[name]
    url = ROWS_API.format(ds=urllib.parse.quote(ds, safe=""), cfg=cfg, split=split, off=offset)
    last = None
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(url, timeout=60, context=C.SSL_CTX) as r:
                rows = json.loads(r.read().decode("utf-8"))["rows"]
            return {"offset": offset, **rows[0]["row"]}
        except Exception as e:  # rate limits and network blips: back off and retry
            last = e
            time.sleep(2 ** attempt)
    raise RuntimeError(f"could not fetch {name} row {offset}: {last}")


def load_sample(name, n, cache_dir):
    """The first n rows of a fixed random permutation of the split, cached as JSONL."""
    path = os.path.join(cache_dir, f"{name}.jsonl")
    rows = C.load_jsonl(path) if os.path.exists(path) else []
    if len(rows) >= n:
        return rows[:n]
    total = SOURCES[name][3]
    offsets = random.Random(SAMPLE_SEED).sample(range(total), n)
    have = {r["offset"]: r for r in rows}
    todo = [o for o in offsets if o not in have]
    print(f"Fetching {len(todo)} {name} questions from the Hugging Face dataset viewer ...", flush=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        for r in pool.map(lambda o: fetch_row(name, o), todo):
            have[r["offset"]] = r
    rows = [have[o] for o in offsets]
    os.makedirs(cache_dir, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    return rows


# ---------------------------------------------------------------- prompts ---

def mmlu_prompt(r):
    opts = "\n".join(f"{LETTERS[i]}. {c}" for i, c in enumerate(r["choices"]))
    return (f"{r['question']}\n\n{opts}\n\n"
            "Answer with the letter of the correct option only (A, B, C or D).")


def gsm8k_prompt(r):
    return (f"{r['question']}\n\nSolve the problem step by step. "
            "Then write the final answer on the last line as: #### <number>")


_LETTER_PATTERNS = [
    re.compile(r"^\s*\**\(?([ABCD])\)?\**(?=[\s.:)\],-]|$)"),
    re.compile(r"(?:answer|option)\s*(?:is|:)?\s*\(?\**([ABCD])\b", re.I),
    re.compile(r"\b([ABCD])[.)]\s"),
]


def parse_letter(text):
    text = (text or "").strip()
    for pat in _LETTER_PATTERNS:
        m = pat.search(text)
        if m:
            return m.group(1).upper()
    return None


_NUM = re.compile(r"-?\d[\d,]*(?:\.\d+)?")


def parse_number(text):
    text = text or ""
    tail = text.split("####")[-1] if "####" in text else text
    nums = _NUM.findall(tail)
    if not nums:
        return None
    try:
        return float(nums[-1 if "####" not in text else 0].replace(",", ""))
    except ValueError:
        return None


def gsm8k_gold(r):
    return float(r["answer"].split("####")[-1].strip().replace(",", ""))


# ------------------------------------------------------------------- main ---

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base-url", help="default: $VLLM_SERVER_URL, the server root; /v1 is added")
    ap.add_argument("--model", required=True)
    ap.add_argument("--n-mmlu", type=int, default=200)
    ap.add_argument("--n-gsm8k", type=int, default=200)
    ap.add_argument("--cache", default=os.path.join(C.HERE, "data", "general"))
    ap.add_argument("--out", help="result JSON (default: results/general_<model>.json)")
    ap.add_argument("--concurrency", type=int, default=32)
    ap.add_argument("--timeout", type=float, default=180.0)
    ap.add_argument("--retries", type=int, default=6)
    ap.add_argument("--api-key-env")
    args = ap.parse_args()
    args.base_url = C.resolve_base_url(args.base_url)
    if not args.base_url:
        ap.error("give --base-url or set VLLM_SERVER_URL")

    out_path = args.out or os.path.join(C.HERE, "results", f"general_{args.model.replace('/', '_')}.json")
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    system = C.load_prompts()["general_system"]
    api_key = os.environ.get(args.api_key_env, "") if args.api_key_env else None
    mmlu = load_sample("mmlu", args.n_mmlu, args.cache) if args.n_mmlu else []
    gsm = load_sample("gsm8k", args.n_gsm8k, args.cache) if args.n_gsm8k else []
    jobs = [("mmlu", r, mmlu_prompt(r), 16) for r in mmlu] + [("gsm8k", r, gsm8k_prompt(r), 768) for r in gsm]
    print(f"{len(jobs)} general questions to {args.model}", flush=True)

    def run(job):
        name, r, prompt, max_tokens = job
        try:
            text, _ = C.chat(args.base_url, args.model,
                             [{"role": "system", "content": system}, {"role": "user", "content": prompt}],
                             max_tokens, 0.0, 0, api_key, args.timeout, args.retries)
        except Exception as e:
            return name, r, None, str(e)[:300]
        return name, r, text, None

    t0 = time.time()
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.concurrency) as pool:
        answers = list(pool.map(run, jobs))

    score = {"mmlu": [0, 0, 0], "gsm8k": [0, 0, 0]}  # correct, total, failed
    examples = []
    for name, r, text, err in answers:
        s = score[name]
        s[1] += 1
        if err:
            s[2] += 1
            continue
        if name == "mmlu":
            ok = parse_letter(text) == LETTERS[r["answer"]]
        else:
            got = parse_number(text)
            ok = got is not None and abs(got - gsm8k_gold(r)) < 1e-6
        s[0] += ok
        if len(examples) < 6 and not ok:
            examples.append({"set": name, "offset": r["offset"], "answer": (text or "")[:300]})
    result = {"model": args.model, "minutes": round((time.time() - t0) / 60, 2)}
    for name, (k, n, failed) in score.items():
        if n:
            result[name] = {"n": n, "accuracy": C.ratio(k, n), "failed_requests": failed}
    accs = [result[k]["accuracy"] for k in ("mmlu", "gsm8k") if k in result]
    result["mean_accuracy"] = sum(accs) / len(accs) if accs else None
    result["wrong_examples"] = examples
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
    print(f"MMLU {C.pct(result.get('mmlu', {}).get('accuracy'))}, GSM8K {C.pct(result.get('gsm8k', {}).get('accuracy'))}, "
          f"mean {C.pct(result['mean_accuracy'])}. Saved {out_path}")
    if any(v[2] for v in score.values()):
        print("WARNING: some requests failed and count as wrong.", file=sys.stderr)


if __name__ == "__main__":
    main()
