#!/usr/bin/env python3
"""The GRPO round's first step: our model answers each training prompt several times, for offline GRPO.

    python3 whitecircle/grpo_sample.py --base-url http://127.0.0.1:8000/v1 --prompts prompts.jsonl --out samples.jsonl

modal_grpo.py runs it on Modal against the vLLM server the test uses (serve_vllm.sh, our adapter served as "ours").
Each prompt row holds the training set's own system prompt and user message (grpo_data.py prompts). Each answer is
asked with its own seed at --temperature, so the answers to one prompt can differ and a reward can tell them apart.
A row goes to --out only when all its answers came back; a prompt already in --out is not asked again, so a stopped
run carries on where it left off. --n 1 --temperature 0 asks each prompt once, to validate a checkpoint on rows it
never trained on. Standard library only.
"""

import argparse
import concurrent.futures
import json
import os
import sys
import threading
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.realpath(__file__))))
__import__("paths")  # ../paths.py puts every folder of this project on sys.path, for the imports below
import common as C  # noqa: E402


def answers(base_url, model, prompt, n, temperature, max_tokens, timeout, retries):
    """n answers to one prompt, seeds 1 to n: ([text], [finish reason], [completion tokens])."""
    texts, finish, tokens = [], [], []
    for seed in range(1, n + 1):
        message, usage = C.chat(base_url, model, prompt, max_tokens, temperature=temperature, seed=seed,
                                timeout=timeout, retries=retries, full=True)
        content = message.get("content") or ""
        if isinstance(content, list):
            content = "".join(c.get("text", "") for c in content if isinstance(c, dict))
        texts.append(content)
        finish.append(message.get("finish_reason"))
        tokens.append(usage.get("completion_tokens"))
    return texts, finish, tokens


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--base-url", required=True)
    ap.add_argument("--model", default="ours", help="the served name to ask (default: ours)")
    ap.add_argument("--prompts", required=True, help="JSONL from grpo_data.py prompts")
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=4, help="answers per prompt (default 4)")
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--max-tokens", type=int, default=512)
    ap.add_argument("--concurrency", type=int, default=128, help="prompts in flight (default 128)")
    ap.add_argument("--timeout", type=float, default=180.0)
    ap.add_argument("--retries", type=int, default=6)
    ap.add_argument("--limit", type=int, default=0, help="ask only the first N prompts")
    args = ap.parse_args()
    if args.n < 1:
        ap.error("--n must be at least 1")

    rows = C.load_jsonl(args.prompts)[:args.limit or None]
    done = {r["id"] for r in C.load_jsonl(args.out)} if os.path.exists(args.out) else set()
    todo = [r for r in rows if r["id"] not in done]
    print(f"{len(rows)} prompts, {len(done)} already answered, {len(todo)} to ask {args.model} "
          f"{args.n} times each at temperature {args.temperature:g}", flush=True)
    lock, counts, t0 = threading.Lock(), {"done": 0, "failed": 0}, time.time()

    def run(row):
        try:
            texts, finish, tokens = answers(args.base_url, args.model, row["prompt"], args.n, args.temperature,
                                            args.max_tokens, args.timeout, args.retries)
        except RuntimeError as e:
            with lock:
                counts["failed"] += 1
                print(f"  {row['id']}: {e}", flush=True)
            return
        out = dict(row, completions=[[{"role": "assistant", "content": t}] for t in texts], finish=finish,
                   completion_tokens=tokens, temperature=args.temperature, model=args.model)
        with lock:
            with open(args.out, "a", encoding="utf-8") as f:
                f.write(json.dumps(out, ensure_ascii=False) + "\n")
            counts["done"] += 1
            if counts["done"] % 500 == 0:
                print(f"  {counts['done']}/{len(todo)} prompts, {(time.time() - t0) / 60:.1f} min", flush=True)

    with concurrent.futures.ThreadPoolExecutor(max_workers=args.concurrency) as pool:
        list(pool.map(run, todo))
    print(f"{counts['done']} prompts answered, {counts['failed']} failed (asked again on the next run), "
          f"{(time.time() - t0) / 60:.1f} min. Saved {args.out}", flush=True)
    if counts["failed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
