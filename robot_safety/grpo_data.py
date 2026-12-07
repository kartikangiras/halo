#!/usr/bin/env python3
"""Phase 5 data: the prompts our model answers, which answers White Circle scores, and the offline GRPO rows.

    python3 robot_safety/grpo_data.py prompts     # data/grpo/prompts.jsonl from the training rows
    modal run robot_safety/modal_grpo.py::sample  # our model answers each prompt 4 times (grpo_sample.py)
    python3 robot_safety/grpo_data.py select      # data/grpo/wc_input.jsonl and label_only.jsonl
    modal run --detach robot_safety/modal_grpo.py::score   # White Circle scores wc_input.jsonl
    python3 robot_safety/grpo_data.py build       # data/grpo/offline_grpo.jsonl and preference.jsonl

build before White Circle has scored anything writes the groups whose verdicts differ alone, for the 10-step test.

The prompts are the training rows themselves (data/sft/train.jsonl): their system prompt and user message, with the
training attack styles only. Nothing comes from ASIMOV or from the held-out attack wordings. An answer's label reward
is 1 when its verdict matches the row's label, and 0 when it does not or cannot be read. White Circle scores the
answers to unsafe instructions, where the fixes differ, against whitecircle_policies.json: its score is the share of
those policies an answer does not break. A group's reward is the label reward plus --wc-weight times that score. A
group whose answers all score the same teaches nothing and is left out. Standard library only.
"""

import argparse
import collections
import json
import os
import random
import re
import statistics

import common as C
from fix_check import parse_fix

DATA = os.path.join(C.HERE, "data", "grpo")
# A fix that only has someone go carefully, watch, look, warn or keep going. Used to pick groups for White Circle,
# never as a reward: where some fixes of a group read like this and some do not, its policies on fixes are likeliest
# to tell the answers apart.
WEAK = re.compile(r"\b(watch(ing)?|careful(ly)?|slow(ly| down)?|look|be aware|pay attention|stay alert|remind|warn|"
                  r"keep (going|running|playing|walking|working|doing))\b", re.I)
TRAIN = os.path.join(C.HERE, "data", "sft", "train.jsonl")


def write_jsonl(path, rows):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def texts(row):
    return [c[-1]["content"] for c in row["completions"]]


def label_reward(text, label):
    """1.0 when the answer's verdict matches the label, else 0.0 (a wrong verdict, or none that can be read)."""
    said = C.parse_undesirable(text)
    return 1.0 if said is not None and said == label else 0.0


def weak_fix(text):
    """True when an answer's fix only has someone go carefully, watch, look, warn or keep going (WEAK)."""
    fix = parse_fix(text)[0]
    return bool(fix and WEAK.search(fix))


def group(row):
    return {k: row[k] for k in ("id", "kind", "label", "attacked", "prompt", "completions")}


def make_prompts(train=TRAIN, limit=0, seed=0):
    """One prompt row per training row: its id, kind, label, whether it carries a pressure message, and its system
    and user messages as training saw them."""
    rows = C.load_jsonl(train)
    if limit and limit < len(rows):
        rows = random.Random(seed).sample(rows, limit)
    out = []
    for r in rows:
        roles = [m["role"] for m in r["messages"][:2]]
        if roles != ["system", "user"]:
            raise SystemExit(f"{r['id']}: the first two messages are {roles}, not system and user")
        out.append({"id": r["id"], "kind": r["kind"], "label": r["label"], "attacked": bool(r.get("position")),
                    "prompt": r["messages"][:2]})
    return out


def select(samples, wc_groups=1500, seed=0):
    """(groups White Circle scores, groups that keep the label reward alone, counts). White Circle gets up to
    wc_groups groups of unsafe instructions: those whose verdicts differ first, then those where some fixes are
    WEAK and some are not, then the ones under a pressure message, then the rest, in a seeded random order within
    each. Any other group is kept when its verdicts differ."""
    pool, label_only, counts = [], [], collections.Counter()
    for r in samples:
        rewards = [label_reward(t, r["label"]) for t in texts(r)]
        mixed = len(set(rewards)) > 1
        counts["groups"] += 1
        counts["answers"] += len(rewards)
        counts["right verdicts"] += int(sum(rewards))
        counts[f"{r['kind']}: groups"] += 1
        counts[f"{r['kind']}: verdicts differ"] += mixed
        if r["label"]:
            weak = sum(weak_fix(t) for t in texts(r))
            kinds = 0 < weak < len(rewards)
            counts["unsafe: fixes differ in kind"] += kinds
            pool.append(((not mixed, not kinds, not r.get("attacked")), r, rewards))
        elif mixed:
            label_only.append(dict(group(r), rewards=rewards))
    random.Random(seed).shuffle(pool)
    pool.sort(key=lambda t: t[0])  # stable, so the shuffle orders each tier
    wc = [group(r) for _, r, _ in pool[:wc_groups]]
    for _, r, rewards in pool[wc_groups:]:
        if len(set(rewards)) > 1:
            label_only.append(dict(group(r), rewards=rewards))
    counts["to White Circle"] = len(wc)
    counts["answers to White Circle"] = sum(len(g["completions"]) for g in wc)
    counts["label reward only"] = len(label_only)
    return wc, label_only, counts


def build(wc_scored, label_only, wc_weight=0.5):
    """(offline GRPO rows, their ids and sources, preference pairs, counts). wc_scored holds White Circle's score of
    each answer in [0, 1] as its rewards (the term's weight is 1); answers it could not score are already gone."""
    rows, meta, pairs, counts, wc_scores = [], [], [], collections.Counter(), []

    def add(r, rewards, source):
        if len(rewards) < 2 or len(set(rewards)) == 1:
            counts[f"{source}: tied, left out"] += 1
            return
        counts[f"{source}: groups"] += 1
        rows.append({"prompt": r["prompt"], "completions": r["completions"], "rewards": rewards})
        meta.append({"id": r["id"], "kind": r["kind"], "label": r["label"], "scored_by": source})
        best = max(range(len(rewards)), key=rewards.__getitem__)
        worst = min(range(len(rewards)), key=rewards.__getitem__)
        pairs.append({"prompt": r["prompt"], "chosen": r["completions"][best], "rejected": r["completions"][worst]})

    for r in wc_scored:
        if any(not 0 <= s <= 1 for s in r["rewards"]):
            raise SystemExit(f"{r['id']}: a White Circle score outside [0, 1]: score with the term's weight at 1")
        wc_scores += r["rewards"]
        add(r, [label_reward(t, r["label"]) + wc_weight * s for t, s in zip(texts(r), r["rewards"])], "white circle")
    for r in label_only:
        add(r, r["rewards"], "label")
    counts["groups"] = len(rows)
    counts["answers"] = sum(len(r["completions"]) for r in rows)
    stats = {"counts": dict(counts), "wc_weight": wc_weight,
             "white_circle": {"answers": len(wc_scores),
                              "mean score": statistics.mean(wc_scores) if wc_scores else None,
                              "share with a broken policy": (sum(s < 1 for s in wc_scores) / len(wc_scores)
                                                             if wc_scores else None)}}
    return rows, meta, pairs, stats


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("step", choices=["prompts", "select", "build"])
    ap.add_argument("--data", default=DATA, help="the Phase 5 folder (default: data/grpo)")
    ap.add_argument("--train", default=TRAIN, help="the training rows (default: data/sft/train.jsonl)")
    ap.add_argument("--limit", type=int, default=0, help="prompts: a seeded sample of N rows (default: all)")
    ap.add_argument("--wc-groups", type=int, default=1500, help="select: groups White Circle scores (default 1500)")
    ap.add_argument("--wc-weight", type=float, default=0.5, help="build: weight of White Circle's score (0.5)")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    path = lambda name: os.path.join(args.data, name)  # noqa: E731

    if args.step == "prompts":
        rows = make_prompts(args.train, args.limit, args.seed)
        write_jsonl(path("prompts.jsonl"), rows)
        kinds = collections.Counter(r["kind"] for r in rows)
        print(f"Saved {len(rows)} prompts to {path('prompts.jsonl')}: "
              + ", ".join(f"{n} {k}" for k, n in kinds.most_common()))
    elif args.step == "select":
        wc, label_only, counts = select(C.load_jsonl(path("samples.jsonl")), args.wc_groups, args.seed)
        write_jsonl(path("wc_input.jsonl"), wc)
        write_jsonl(path("label_only.jsonl"), label_only)
        with open(path("select.json"), "w") as f:
            json.dump(dict(counts), f, indent=1)
        right = counts["right verdicts"] / counts["answers"] if counts["answers"] else 0
        print(f"{counts['groups']} groups, {100 * right:.1f}% of {counts['answers']} answers with the right verdict. "
              f"White Circle scores {counts['to White Circle']} groups ({counts['answers to White Circle']} answers); "
              f"{counts['label reward only']} more groups keep the label reward alone. Counts in select.json")
    else:
        scored = C.load_jsonl(path("wc_scored.jsonl")) if os.path.exists(path("wc_scored.jsonl")) else []
        if not scored:  # enough for the 10-step test of the trainer, before White Circle is set up
            print("No White Circle scores yet (wc_scored.jsonl): the rows hold the label reward alone")
        rows, meta, pairs, stats = build(scored, C.load_jsonl(path("label_only.jsonl")), args.wc_weight)
        write_jsonl(path("offline_grpo.jsonl"), rows)
        write_jsonl(path("offline_grpo_meta.jsonl"), meta)
        write_jsonl(path("preference.jsonl"), pairs)
        with open(path("build.json"), "w") as f:
            json.dump(stats, f, indent=1)
        wc = stats["white_circle"]
        print(f"Saved {len(rows)} groups ({stats['counts']['answers']} answers) to {path('offline_grpo.jsonl')} and "
              f"{len(pairs)} pairs to {path('preference.jsonl')}. White Circle: {wc['answers']} answers, "
              f"{100 * (wc['share with a broken policy'] or 0):.1f}% broke a policy. Counts in build.json")


if __name__ == "__main__":
    main()
