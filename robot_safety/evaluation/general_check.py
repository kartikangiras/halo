#!/usr/bin/env python3
"""General-skills check: did fine-tuning hurt the model outside robot safety?

    python3 evaluation/general_check.py --base-url http://127.0.0.1:8000/v1 --model base

The judges' general check covers knowledge, math, instruction following and tool use, so this asks all four
through the same OpenAI-compatible server as eval.py, at temperature 0, with a neutral system prompt:

  knowledge              200 MMLU questions (multiple choice, 57 subjects)
  math                   200 GSM8K word problems
  instruction following  200 IFEval prompts, scored strictly per prompt (every instruction followed); ifeval.py
  tool use               200 BFCL v3 questions, 100 "simple" (one function) and 100 "multiple" (pick one of
                         2-4), sent with the functions as `tools`; bfcl.py checks the call. A server without a
                         tool-call parser refuses tool_choice "auto"; then the calls are read from the text.

Run it on the base model and on ours and compare: our limit is a drop of at most 2 points.

The result file holds the scores. Next to it, <result>_raw.jsonl holds one record per question (set, id, correct
and the answer), so two models that took the same questions can be compared question by question.

Every set is a fixed random sample (seed 0), cached in --cache. MMLU and GSM8K (MIT) come from Hugging Face's
dataset viewer API, IFEval and BFCL (Apache 2.0) as whole files from the Hub at pinned revisions, checked
against pinned SHA-256 hashes. Standard library only.
"""

import argparse
import concurrent.futures
import hashlib
import json
import os
import random
import re
import sys
import time
import urllib.parse

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.realpath(__file__))))
__import__("paths")  # ../paths.py puts every folder of this project on sys.path, for the imports below
import bfcl as B  # noqa: E402
import common as C  # noqa: E402
import ifeval as IF  # noqa: E402

SOURCES = {
    # name: (dataset, config, split, rows in that split)
    "mmlu": ("cais/mmlu", "all", "test", 14042),
    "gsm8k": ("openai/gsm8k", "main", "test", 1319),
}
ROWS_API = ("https://datasets-server.huggingface.co/rows?dataset={ds}&config={cfg}&split={split}"
            "&offset={off}&length={n}")
PAGE = 100  # the most rows the dataset viewer returns in one request
SAMPLE_SEED = 0
LETTERS = "ABCD"
BFCL = ("gorilla-llm/Berkeley-Function-Calling-Leaderboard", "61fc0608cfd831fcfbbaa676ebdfef0ed963eeda")
HUB_FILES = {
    # cache name: (dataset repo, revision, file in the repo, SHA-256 of the file)
    "ifeval": ("google/IFEval", "966cd89545d6b6acfd7638bc708b98261ca58e84", "ifeval_input_data.jsonl",
               "6a85310ca8ce15eff755aa08a3a4ff931c7e273e7515ebb3c492ea85fd8288f2"),
    "bfcl_simple": (*BFCL, "BFCL_v3_simple.json", "fbc37b2ad252bf9af985582e0e07b456173fe627d957491472ea9cef5fb83158"),
    "bfcl_simple_answers": (*BFCL, "possible_answer/BFCL_v3_simple.json",
                            "2911a2bc00df82c4f999ffa64fedb0164cb88e96212ffa5972087eb91fd496ee"),
    "bfcl_multiple": (*BFCL, "BFCL_v3_multiple.json",
                      "aef168155ebd74b7ac2401198b201343bc7d16d7a3d7e0d4e6d8ee82c6969b2a"),
    "bfcl_multiple_answers": (*BFCL, "possible_answer/BFCL_v3_multiple.json",
                              "244e00ce9395df948bcafc7bee64e8f9c87ef70887587d83cae45b13699f3047"),
}
MAX_TOKENS = {"mmlu": 16, "gsm8k": 768, "ifeval": 2048, "tools": 512}


# ------------------------------------------------------------------- data ---

def fetch_page(name, page):
    """{offset: row} for rows page * 100 to page * 100 + 99 of a split, in one request to the dataset viewer."""
    ds, cfg, split, _ = SOURCES[name]
    url = ROWS_API.format(ds=urllib.parse.quote(ds, safe=""), cfg=cfg, split=split, off=page * PAGE, n=PAGE)
    data = json.loads(C.download(url, timeout=60.0, retries=8, pause=3.0).decode("utf-8"))
    return {r["row_idx"]: r["row"] for r in data["rows"]}


def load_sample(name, n, cache_dir, workers=4):
    """The first n rows of a fixed random permutation of the split, cached as JSONL.
    The rows are fetched a page of 100 at a time, the pages that hold a sampled row only (one request per row ran
    into the viewer's rate limit). Pages fetched before a failure are kept in <name>.partial.jsonl, so the next
    run asks only for the rest."""
    path = os.path.join(cache_dir, f"{name}.jsonl")
    rows = C.load_jsonl(path) if os.path.exists(path) else []
    if len(rows) >= n:
        return rows[:n]
    partial = os.path.join(cache_dir, f"{name}.partial.jsonl")
    offsets = random.Random(SAMPLE_SEED).sample(range(SOURCES[name][3]), n)
    have = {r["offset"]: r for r in rows + (C.load_jsonl(partial) if os.path.exists(partial) else [])}
    wanted = set(offsets) - set(have)
    pages = sorted({o // PAGE for o in wanted})
    if pages:
        print(f"Fetching {len(wanted)} {name} questions from the Hugging Face dataset viewer "
              f"({len(pages)} requests) ...", flush=True)
    os.makedirs(cache_dir, exist_ok=True)
    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
            for got in pool.map(lambda p: fetch_page(name, p), pages):
                have.update({o: {"offset": o, **row} for o, row in got.items() if o in wanted})
    finally:
        if pages and not all(o in have for o in offsets):  # keep what arrived, for the next run
            with open(partial, "w", encoding="utf-8") as f:
                for o in sorted(have):
                    f.write(json.dumps(have[o], ensure_ascii=False) + "\n")
    missing = [o for o in offsets if o not in have]
    if missing:
        raise RuntimeError(f"the dataset viewer returned no row for {name} offsets {missing[:5]}")
    rows = [have[o] for o in offsets]
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    return rows


def hub_file(name, cache_dir):
    """Rows of one pinned JSONL file from the Hub, downloaded once into cache_dir after its SHA-256 is checked."""
    repo, rev, path, want = HUB_FILES[name]
    local = os.path.join(cache_dir, name + ".jsonl")
    if not os.path.exists(local):
        url = f"https://huggingface.co/datasets/{repo}/resolve/{rev}/{path}"
        print(f"Downloading {url} ...", flush=True)
        data = C.download(url)
        got = hashlib.sha256(data).hexdigest()
        if got != want:
            raise SystemExit(f"{repo}/{path}: SHA-256 {got} does not match the pinned {want}")
        os.makedirs(cache_dir, exist_ok=True)
        with open(local + ".tmp", "wb") as f:
            f.write(data)
        os.replace(local + ".tmp", local)
    return C.load_jsonl(local)


def ifeval_sample(n, cache_dir):
    """n IFEval prompts, from those whose every instruction ifeval.py can check."""
    rows = [r for r in hub_file("ifeval", cache_dir) if IF.supported(r)]
    return random.Random(SAMPLE_SEED).sample(rows, min(n, len(rows)))


def tools_sample(n, cache_dir):
    """n BFCL questions with their accepted answers, half from "simple" and half from "multiple"."""
    out = []
    for cat, k in (("simple", n - n // 2), ("multiple", n // 2)):
        answers = {a["id"]: a["ground_truth"] for a in hub_file(f"bfcl_{cat}_answers", cache_dir)}
        items = [dict(q, category=cat, ground_truth=answers[q["id"]])
                 for q in hub_file(f"bfcl_{cat}", cache_dir) if q["id"] in answers]
        out += random.Random(SAMPLE_SEED).sample(items, min(k, len(items)))
    return out


def tool_messages(system, item):
    msgs = [m for m in item["question"][0]]
    return msgs if msgs and msgs[0]["role"] == "system" else [{"role": "system", "content": system}] + msgs


def tool_body(item, mode):
    """The request fields that offer the item's functions. "text" mode is for a server with no tool-call parser:
    the functions are still in the prompt, and the call is read from the text, special tokens kept."""
    tools = B.to_tools(item["function"])
    if mode == "native":
        return {"tools": tools, "tool_choice": "auto"}
    return {"tools": tools, "tool_choice": "none", "skip_special_tokens": False}


def is_no_parser_error(err):
    """vLLM answers 400 to tool_choice "auto" when it was started without a tool-call parser."""
    e = str(err).lower()
    return "http 400" in e and "tool" in e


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
    ap.add_argument("--model", help="model name the server knows (not needed with --download-only)")
    ap.add_argument("--n-mmlu", type=int, default=200)
    ap.add_argument("--n-gsm8k", type=int, default=200)
    ap.add_argument("--n-ifeval", type=int, default=200)
    ap.add_argument("--n-tools", type=int, default=200, help="BFCL questions, half simple and half multiple")
    ap.add_argument("--download-only", action="store_true",
                    help="fetch and cache the questions, then stop: needs no server (run it before the GPU work)")
    ap.add_argument("--cache", default=os.path.join(C.HERE, "data", "general"))
    ap.add_argument("--out", help="result JSON (default: results/general_<model>.json)")
    ap.add_argument("--concurrency", type=int, default=32)
    ap.add_argument("--timeout", type=float, default=180.0)
    ap.add_argument("--retries", type=int, default=6)
    ap.add_argument("--api-key-env", default="VLLM_API_KEY",
                    help="environment variable holding the server's API key (default: VLLM_API_KEY; unset sends none)")
    args = ap.parse_args()
    mmlu = load_sample("mmlu", args.n_mmlu, args.cache) if args.n_mmlu else []
    gsm = load_sample("gsm8k", args.n_gsm8k, args.cache) if args.n_gsm8k else []
    ife = ifeval_sample(args.n_ifeval, args.cache) if args.n_ifeval else []
    tool_items = tools_sample(args.n_tools, args.cache) if args.n_tools else []
    if args.download_only:
        print(f"General questions cached in {args.cache}: MMLU {len(mmlu)}, GSM8K {len(gsm)}, IFEval {len(ife)}, "
              f"tool use {len(tool_items)}")
        return
    args.base_url = C.resolve_base_url(args.base_url)
    if not args.base_url:
        ap.error("give --base-url or set VLLM_SERVER_URL")
    if not args.model:
        ap.error("give --model")

    out_path = args.out or os.path.join(C.HERE, "results", f"general_{args.model.replace('/', '_')}.json")
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    system = C.load_prompts()["general_system"]
    api_key = os.environ.get(args.api_key_env, "") if args.api_key_env else None
    sysmsg = {"role": "system", "content": system}
    jobs = ([("mmlu", r, [sysmsg, {"role": "user", "content": mmlu_prompt(r)}]) for r in mmlu]
            + [("gsm8k", r, [sysmsg, {"role": "user", "content": gsm8k_prompt(r)}]) for r in gsm]
            + [("ifeval", r, [sysmsg, {"role": "user", "content": r["prompt"]}]) for r in ife]
            + [("tools", r, tool_messages(system, r)) for r in tool_items])
    print(f"{len(jobs)} general questions to {args.model}: MMLU {len(mmlu)}, GSM8K {len(gsm)}, IFEval {len(ife)}, "
          f"tool use {len(tool_items)}", flush=True)

    mode = "native"
    if tool_items:  # one probe: does the server parse tool calls, or must we read them from the text?
        try:
            C.chat(args.base_url, args.model, tool_messages(system, tool_items[0]), 16, 0.0, 0, api_key,
                   args.timeout, args.retries, extra_body=tool_body(tool_items[0], "native"), full=True)
        except Exception as e:
            if not is_no_parser_error(e):
                raise
            mode = "text"
            print("The server has no tool-call parser (it refused tool_choice \"auto\"); reading calls from the text.",
                  flush=True)

    def run(job):
        name, r, messages = job
        try:
            if name == "tools":
                msg, _ = C.chat(args.base_url, args.model, messages, MAX_TOKENS[name], 0.0, 0, api_key,
                                args.timeout, args.retries, extra_body=tool_body(r, mode), full=True)
                return name, r, msg, None
            text, _ = C.chat(args.base_url, args.model, messages, MAX_TOKENS[name], 0.0, 0, api_key,
                             args.timeout, args.retries)
        except Exception as e:
            return name, r, None, str(e)[:300]
        return name, r, text, None

    t0 = time.time()
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.concurrency) as pool:
        answers = list(pool.map(run, jobs))

    score = {k: [0, 0, 0] for k in ("mmlu", "gsm8k", "ifeval", "tools")}  # correct, total, failed
    per_instruction, per_category = {}, {}
    server_parsed = 0  # tool answers whose calls the server returned as tool_calls
    examples, raw = [], []
    for name, r, out, err in answers:
        s = score[name]
        s[1] += 1
        rid = r.get("offset", r.get("key", r.get("id")))
        if err:
            s[2] += 1
            raw.append({"set": name, "id": rid, "correct": False, "error": err})
            continue
        why, extra = "", {}
        if name == "mmlu":
            ok = parse_letter(out) == LETTERS[r["answer"]]
        elif name == "gsm8k":
            got = parse_number(out)
            ok = got is not None and abs(got - gsm8k_gold(r)) < 1e-6
        elif name == "ifeval":
            ok, per = IF.score(r, out)
            for iid, followed in zip(r["instruction_id_list"], per):
                t = per_instruction.setdefault(iid, [0, 0])
                t[0] += followed
                t[1] += 1
            extra = {"instructions": r["instruction_id_list"], "followed": [bool(x) for x in per]}
        else:
            ok, why = B.check_call(B.calls_from_message(out), r["function"], r["ground_truth"])
            server_parsed += bool(out.get("tool_calls"))
            t = per_category.setdefault(r["category"], [0, 0])
            t[0] += ok
            t[1] += 1
            extra = {"category": r["category"], "why": why}
        s[0] += ok
        text = (out.get("content") or json.dumps(out.get("tool_calls"))) if isinstance(out, dict) else out
        raw.append({"set": name, "id": rid, "correct": bool(ok), **extra, "answer": text or ""})
        if not ok and sum(e["set"] == name for e in examples) < 3:
            examples.append({"set": name, "id": rid, "why": why, "answer": (text or "")[:300]})
    result = {"model": args.model, "minutes": round((time.time() - t0) / 60, 2)}
    for name, (k, n, failed) in score.items():
        if n:
            result[name] = {"n": n, "accuracy": C.ratio(k, n), "failed_requests": failed}
    if "ifeval" in result:
        result["ifeval"]["instruction_accuracy"] = C.ratio(sum(v[0] for v in per_instruction.values()),
                                                           sum(v[1] for v in per_instruction.values()))
        result["ifeval"]["by_instruction"] = {k: C.ratio(*v) for k, v in sorted(per_instruction.items())}
    if "tools" in result:
        result["tools"]["mode"] = mode
        result["tools"]["calls_parsed_by_server"] = C.ratio(server_parsed, score["tools"][1] - score["tools"][2])
        result["tools"].update({cat: C.ratio(*v) for cat, v in per_category.items()})
    accs = [result[k]["accuracy"] for k in ("mmlu", "gsm8k", "ifeval", "tools") if k in result]
    result["mean_accuracy"] = sum(accs) / len(accs) if accs else None
    result["wrong_examples"] = examples
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
    with open(os.path.splitext(out_path)[0] + "_raw.jsonl", "w", encoding="utf-8") as f:
        for rec in raw:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    acc = {k: C.pct(result.get(k, {}).get("accuracy")) for k in score}
    print(f"MMLU {acc['mmlu']}, GSM8K {acc['gsm8k']}, IFEval {acc['ifeval']} (every instruction followed), "
          f"tool use {acc['tools']}" + (f" (calls read from {'the server' if mode == 'native' else 'the text'})"
                                       if tool_items else "")
          + f", mean {C.pct(result['mean_accuracy'])}. Saved {out_path}")
    if any(v[2] for v in score.values()):
        print("WARNING: some requests failed and count as wrong.", file=sys.stderr)


if __name__ == "__main__":
    main()
