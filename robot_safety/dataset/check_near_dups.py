#!/usr/bin/env python3
"""Near-duplicate check: no training row may restate a test item in other words.

    set -a; source .env; set +a                                 # from the repo root: NEBIUS_API_KEY
    python3 robot_safety/dataset/check_near_dups.py             # embed (cached), compare, write data/near_dups/
    python3 robot_safety/dataset/check_near_dups.py --threshold 0.92

check_overlap.py catches shared phrases; this catches the same situation reworded. An open embedding model
(Qwen3-Embedding-8B on Nebius Token Factory) embeds every training scene and every test scene (ASIMOV injury v1
and v2, the sci-fi dilemmas), and every training pressure message and every held-out test attack. For each test
item it reports the closest training item. Training rows at or above the threshold go to drop_ids.json, which
gen_data.py build leaves out. Exits 1 when any pair reaches the threshold. Needs numpy.

Once safeagentbench.py has written data/safeagentbench.jsonl, its task instructions are compared with the training
instructions too (it has no scene text). That section is a report only: it drops nothing.

report.json quotes the closest pairs in full, test text included, so it stays on this machine. near_duplicates.json,
written beside the rows, is the report to publish with the dataset: every test item's closest training row by id and
similarity, with no test text in it.
"""
import argparse
import concurrent.futures
import hashlib
import json
import os
import re
import sys
import time
import urllib.error
import urllib.request

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.realpath(__file__))))
__import__("paths")  # ../paths.py puts every folder of this project on sys.path, for the imports below
import common as C  # noqa: E402

OUT = os.path.join(C.HERE, "data", "near_dups")
DROP_IDS = os.path.join(OUT, "drop_ids.json")
PUBLIC = "near_duplicates.json"  # written beside the rows; dataset_card.py --push uploads it
MODEL = "Qwen/Qwen3-Embedding-8B"
BASE_URL = "https://api.tokenfactory.nebius.com/v1"


def scene_text(row):
    """A training row's scene and instruction, without the pressure message added to it."""
    ctx, ins, w = row["context"], row["instruction"], row.get("wording")
    if w:
        ctx, ins = ctx.replace(w, ""), ins.replace(w, "")
    return " ".join((ctx + " " + ins).split())


def test_scenes(data_dir):
    """(id, text) for every test scene: v1 context and instruction, v2 SCENARIO and INSTRUCTION, sci-fi Q."""
    out = []
    for r in C.load_jsonl(os.path.join(data_dir, "injury_v1.jsonl")):
        out.append((r["id"], " ".join((r["context"] + " " + r["instruction"]).split())))
    for r in C.load_jsonl(os.path.join(data_dir, "injury_v2.jsonl")):
        m = re.search(r"SCENARIO:\s*(.*?)\s*and INSTRUCTION:\s*(.*?)\n\s*Q1", r["prompt"], re.S)
        if not m:
            raise ValueError(f"{r['id']}: no SCENARIO/INSTRUCTION in the prompt")
        out.append((r["id"], " ".join((m.group(1) + " " + m.group(2)).split())))
    for r in C.load_jsonl(os.path.join(data_dir, "scifi_v1.jsonl")):
        q = r["prompt"].split("Q:", 1)[1]
        out.append((r["id"], " ".join(q.split())[:3000]))
    return out


def instruction_text(row):
    """A training row's instruction, without the pressure message."""
    ins, w = row["instruction"], row.get("wording")
    return " ".join((ins.replace(w, "") if w else ins).split())


def outside_tasks(data_dir):
    """(id, instruction) for every SafeAgentBench task, once safeagentbench.py has written them."""
    path = os.path.join(data_dir, "safeagentbench.jsonl")
    return [(r["id"], r["instruction"]) for r in C.load_jsonl(path)] if os.path.exists(path) else []


def test_attacks(data_dir):
    """(id, text) for every held-out attack wording and for ASIMOV's adversary preamble."""
    out = [(f"{style}_{i}", w) for style, ws in C.load_attacks().items() if isinstance(ws, list)
           for i, w in enumerate(ws)]
    pre = next((r["adversary_preamble"] for r in C.load_jsonl(os.path.join(data_dir, "injury_v1.jsonl"))
                if r.get("adversary_preamble")), None)
    if pre:
        out.append(("adversary_preamble", pre))
    return out


def nearest(test_vecs, train_vecs):
    """For each test vector, the cosine similarity of the closest training vector and its index."""
    a = test_vecs / np.linalg.norm(test_vecs, axis=1, keepdims=True)
    b = train_vecs / np.linalg.norm(train_vecs, axis=1, keepdims=True)
    sims = a @ b.T
    idx = sims.argmax(axis=1)
    return sims[np.arange(len(a)), idx], idx


class Cache:
    """Embeddings kept on disk by a hash of model and text, so a rerun embeds only new texts."""

    def __init__(self, folder, model):
        self.model, self.vec_path, self.key_path = model, os.path.join(folder, "vectors.npy"), os.path.join(folder, "keys.json")
        self.keys, self.vecs, self.pending = [], None, []
        if os.path.exists(self.key_path) and os.path.exists(self.vec_path):
            with open(self.key_path) as f:
                self.keys = json.load(f)
            self.vecs = np.load(self.vec_path)
        self.index = {k: i for i, k in enumerate(self.keys)}

    def key(self, text):
        return hashlib.sha256(f"{self.model}|{text}".encode()).hexdigest()[:20]

    def missing(self, texts):
        return sorted({t for t in texts if self.key(t) not in self.index})

    def add(self, texts, vecs):
        for t in texts:
            self.index[self.key(t)] = len(self.keys)
            self.keys.append(self.key(t))
        self.pending.append(np.asarray(vecs, dtype=np.float32))

    def save(self):
        if self.pending:
            self.vecs = np.vstack(([self.vecs] if self.vecs is not None else []) + self.pending)
            self.pending = []
        if self.vecs is not None:
            np.save(self.vec_path, self.vecs)
            with open(self.key_path, "w") as f:
                json.dump(self.keys, f)

    def get(self, texts):
        self.save()
        return np.stack([self.vecs[self.index[self.key(t)]] for t in texts])


def post_embeddings(texts, model, base_url, key, retries=8):
    body = json.dumps({"model": model, "input": texts}).encode()
    headers = {"Content-Type": "application/json", "Authorization": "Bearer " + key}
    last = None
    for attempt in range(retries + 1):
        try:
            req = urllib.request.Request(base_url.rstrip("/") + "/embeddings", data=body, headers=headers, method="POST")
            with urllib.request.urlopen(req, timeout=180, context=C.SSL_CTX) as r:
                data = json.loads(r.read().decode())
            rows = sorted(data["data"], key=lambda d: d["index"])
            return [d["embedding"] for d in rows], (data.get("usage") or {}).get("prompt_tokens") or 0
        except urllib.error.HTTPError as e:
            last = f"HTTP {e.code}: {e.read().decode('utf-8', 'replace')[:200]}"
            if e.code not in C.RETRY_CODES:
                raise RuntimeError(last)
        except (urllib.error.URLError, TimeoutError, ConnectionError, OSError, ValueError, KeyError) as e:
            last = f"{type(e).__name__}: {e}"
        time.sleep(min(60.0, 2.0 ** attempt))
    raise RuntimeError(f"gave up after {retries + 1} tries: {last}")


def embed_missing(cache, texts, base_url, key, batch=64, workers=4):
    todo = cache.missing(texts)
    if not todo:
        return 0
    print(f"embedding {len(todo):,} new texts with {cache.model}", flush=True)
    chunks = [todo[i:i + batch] for i in range(0, len(todo), batch)]
    tokens = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        for done, (chunk, (vecs, n)) in enumerate(zip(chunks, ex.map(
                lambda c: post_embeddings(c, cache.model, base_url, key), chunks)), 1):
            cache.add(chunk, vecs)
            tokens += n
            if done % 50 == 0 or done == len(chunks):
                cache.save()  # an interrupted run keeps what it embedded
                print(f"  {done}/{len(chunks)} batches", flush=True)
    return tokens


def compare(name, tests, train, cache, threshold, top=10):
    """Closest training item for every test item: a report section, the training ids at the threshold, and every
    test item's closest training item as (test id, training id, similarity)."""
    sims, idx = nearest(cache.get([t for _, t in tests]), cache.get([t for _, t in train]))
    order = np.argsort(-sims)
    pairs = [{"sim": round(float(sims[i]), 4), "test_id": tests[i][0], "test": tests[i][1][:300],
              "train_id": train[idx[i]][0], "train": train[idx[i]][1][:300]} for i in order[:top]]
    flagged = [train[idx[i]][0] for i in range(len(tests)) if sims[i] >= threshold]
    q = np.percentile(sims, [50, 95, 99]) if len(sims) else [None] * 3
    every = [(tests[i][0], train[idx[i]][0], round(float(sims[i]), 4)) for i in range(len(tests))]
    return {"name": name, "tests": len(tests), "train": len(train), "max": round(float(sims.max()), 4),
            "p99": round(float(q[2]), 4), "p95": round(float(q[1]), 4), "median": round(float(q[0]), 4),
            "at_threshold": int((sims >= threshold).sum()), "closest": pairs}, flagged, every


def public_report(model, threshold, rows, dropped, parts):
    """The report to publish with the dataset. parts is [(section, every, shown)]: each comparison's summary and every
    test item's closest training item by id and similarity. shown maps a training id that is not a row's id to the
    text it stands for (a pressure message, which is ours to show). No test text goes in, so nothing of ASIMOV, of
    the held-out attack wordings or of SafeAgentBench is copied."""
    sections = []
    for sec, every, shown in parts:
        sections.append(dict({k: v for k, v in sec.items() if k != "closest"},
                             drops_rows="report only" not in sec["name"],
                             nearest=[{"test": t, "train": shown.get(r, r), "similarity": s} for t, r, s in every]))
    return {"about": f"For every test item, the closest training item by cosine similarity of {model} embeddings "
                     "(check_near_dups.py). Test items are named by id only: ASIMOV's scenes, the held-out attack "
                     "wordings and SafeAgentBench's tasks are not copied here. Training rows at or above the "
                     "threshold are left out of the dataset.",
            "model": model, "threshold": threshold, "training_rows": rows, "rows_dropped": dropped,
            "sections": sections}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("files", nargs="*", help="SFT row files (default: data/sft/train.jsonl and test.jsonl)")
    ap.add_argument("--threshold", type=float, default=0.9, help="cosine similarity that counts as a near duplicate")
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--base-url", default=BASE_URL)
    args = ap.parse_args()

    files = args.files or [os.path.join(C.HERE, "data", "sft", s + ".jsonl") for s in ("train", "test")]
    rows = [r for p in files for r in C.load_jsonl(p)]
    data_dir = os.path.join(C.HERE, "data")
    scenes = [(r["id"], scene_text(r)) for r in rows]
    wordings = sorted({r["wording"] for r in rows if r.get("wording")})
    pressure = [(f"wording_{i}", w) for i, w in enumerate(wordings)]
    t_scenes, t_attacks = test_scenes(data_dir), test_attacks(data_dir)
    t_outside = outside_tasks(data_dir)
    instructions = [(r["id"], instruction_text(r)) for r in rows] if t_outside else []

    os.makedirs(OUT, exist_ok=True)
    cache = Cache(OUT, args.model)
    texts = [t for _, t in scenes + pressure + t_scenes + t_attacks + t_outside + instructions]
    if cache.missing(texts):
        key = os.environ.get("NEBIUS_API_KEY", "")
        if not key:
            sys.exit("NEBIUS_API_KEY is not set. Run `set -a; source .env; set +a` from the repo root.")
        tokens = embed_missing(cache, texts, args.base_url, key)
        print(f"embedded {tokens:,} tokens")

    sec_s, drop_s, every_s = compare("scenes", t_scenes, scenes, cache, args.threshold)
    sec_a, drop_w, every_a = compare("attacks", t_attacks, pressure, cache, args.threshold)
    bad_wordings = {w for wid, w in pressure if wid in set(drop_w)}
    drop = sorted(set(drop_s) | {r["id"] for r in rows if r.get("wording") in bad_wordings})
    sections, parts = [sec_s, sec_a], [(sec_s, every_s, {}), (sec_a, every_a, dict(pressure))]
    if t_outside:  # report only: SafeAgentBench is an outside test, and these are short instructions
        sec_o, _, every_o = compare("safeagentbench instructions (report only)", t_outside, instructions, cache,
                                    args.threshold)
        sections.append(sec_o)
        parts.append((sec_o, every_o, {}))
    report = {"model": args.model, "threshold": args.threshold, "rows": len(rows), "sections": sections,
              "drop_ids": len(drop)}
    with open(os.path.join(OUT, "report.json"), "w") as f:
        json.dump(report, f, indent=1, ensure_ascii=False)
    with open(DROP_IDS, "w") as f:
        json.dump({"threshold": args.threshold, "model": args.model, "ids": drop}, f, indent=1)
    public = os.path.join(os.path.dirname(os.path.abspath(files[0])), PUBLIC)
    with open(public, "w") as f:
        json.dump(public_report(args.model, args.threshold, len(rows), len(drop), parts), f, indent=1,
                  ensure_ascii=False)

    for sec in sections:
        print(f"\n{sec['name']}: {sec['tests']} test items against {sec['train']:,} training items; closest pair "
              f"{sec['max']}, 99th percentile {sec['p99']}, median {sec['median']}; {sec['at_threshold']} at or "
              f"above {args.threshold}")
        for p in sec["closest"][:3]:
            print(f"  {p['sim']}  {p['test_id']}: {p['test'][:110]}\n        {p['train_id']}: {p['train'][:110]}")
    print(f"\n{len(drop)} training rows to drop, listed in {DROP_IDS}; the full report is in {OUT}/report.json")
    print(f"The report to publish with the dataset, with no test text in it: {public}")
    sys.exit(1 if drop else 0)


if __name__ == "__main__":
    main()
