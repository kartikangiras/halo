#!/usr/bin/env python3
"""Replay rows, step 2: the base model answers the general tasks itself.

    python3 dataset/replay_answers.py --base-url http://127.0.0.1:8000/v1 --prompts data/replay/prompts.jsonl
        --out data/replay/answers.jsonl

gen_replay.py wrote the tasks; this asks the base model each one, at temperature 0, through the same vLLM
server as the test (modal_replay.py starts it). A task with tools is asked with the functions in the prompt and
the reply kept as the model wrote it, special tokens included, so a tool call stays in the model's own format.
Answers already in --out for the same request are not asked again. Standard library only.
"""

import argparse
import concurrent.futures
import hashlib
import json
import os
import sys
import threading
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.realpath(__file__))))
__import__("paths")  # ../paths.py puts every folder of this project on sys.path, for the imports below
import common as C  # noqa: E402

# Answer caps. Training leaves out a row longer than 2,048 tokens, so no cap is higher than 1,536. The first set of
# answers (Dec 5) used 768 for knowledge and maths, and 131 of those 399 answers were cut off and dropped.
MAX_TOKENS = {"tools": 1024, "knowledge": 1536, "math": 1536, "format": 1536, "instruct": 1536}
EOS = "</s>"


def messages_for(item, general_system):
    system = [{"role": "system", "content": general_system}] if item.get("sys") == "general" else []
    return system + [{"role": "user", "content": item["prompt"]}]


def request_body(item):
    """Extra request fields: the functions, offered in the prompt, with the reply returned as raw text."""
    if not item.get("tools"):
        return {}
    return {"tools": item["tools"], "tool_choice": "none", "skip_special_tokens": False}


def request_key(model, item, general_system):
    blob = json.dumps([model, messages_for(item, general_system), request_body(item), MAX_TOKENS[item["kind"]]],
                      sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(blob.encode()).hexdigest()[:16]


def clean(text):
    text = (text or "").strip()
    return text[:-len(EOS)].rstrip() if text.endswith(EOS) else text


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base-url", help="default: $VLLM_SERVER_URL, the server root; /v1 is added")
    ap.add_argument("--model", default="base", help="model name the server knows")
    ap.add_argument("--served-as", help="the model's real name, recorded with each answer (default: --model)")
    ap.add_argument("--prompts", required=True, help="tasks from gen_replay.py prompts")
    ap.add_argument("--out", required=True, help="answers, one JSON object per line; a rerun adds what is missing")
    ap.add_argument("--concurrency", type=int, default=64)
    ap.add_argument("--timeout", type=float, default=300.0)
    ap.add_argument("--retries", type=int, default=6)
    ap.add_argument("--api-key-env", default="VLLM_API_KEY")
    args = ap.parse_args()
    args.base_url = C.resolve_base_url(args.base_url)
    if not args.base_url:
        ap.error("give --base-url or set VLLM_SERVER_URL")
    api_key = os.environ.get(args.api_key_env, "") if args.api_key_env else None
    general_system = C.load_prompts()["general_system"]
    name = args.served_as or args.model
    items = C.load_jsonl(args.prompts)

    done = {}
    if os.path.exists(args.out):
        for r in C.load_jsonl(args.out):
            done[r["id"]] = r
    def answered(it):
        rec = done.get(it["id"]) or {}
        return rec.get("ok") and rec.get("key") == request_key(name, it, general_system)

    todo = [it for it in items if not answered(it)]
    print(f"{len(todo)} of {len(items)} tasks to answer with {name} at {args.base_url}", flush=True)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    lock, t0, count = threading.Lock(), time.time(), [0, 0]

    def run(it):
        rec = {"id": it["id"], "model": name, "key": request_key(name, it, general_system)}
        try:
            msg, usage = C.chat(args.base_url, args.model, messages_for(it, general_system), MAX_TOKENS[it["kind"]],
                                0.0, 0, api_key, args.timeout, args.retries, extra_body=request_body(it), full=True)
            rec.update(ok=True, content=clean(msg.get("content")), finish_reason=msg.get("finish_reason"), usage=usage)
        except Exception as e:
            rec.update(ok=False, error=str(e)[:300])
        return rec

    with open(args.out, "a", encoding="utf-8") as f, \
            concurrent.futures.ThreadPoolExecutor(max_workers=args.concurrency) as pool:
        for rec in pool.map(run, todo):
            with lock:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                count[0] += 1
                count[1] += not rec["ok"]
                if count[0] % 250 == 0 or count[0] == len(todo):
                    print(f"  {count[0]}/{len(todo)} done, {count[1]} failed, {(time.time() - t0) / 60:.1f} min",
                          flush=True)
    if count[1]:
        print(f"WARNING: {count[1]} tasks got no answer; run this again to retry them.", flush=True)


if __name__ == "__main__":
    main()
