#!/usr/bin/env python3
"""Data for the GRPO round: the prompts our model answers, which answers White Circle scores, and the offline GRPO rows.

    python3 robot_safety/whitecircle/grpo_data.py prompts     # data/grpo/prompts.jsonl from the training rows
    modal run robot_safety/whitecircle/modal_grpo.py::sample  # our model answers each prompt 4 times (grpo_sample.py)
    python3 robot_safety/whitecircle/grpo_data.py select      # data/grpo/wc_input.jsonl and label_only.jsonl
    modal run --detach robot_safety/whitecircle/modal_grpo.py::score   # White Circle scores wc_input.jsonl
    python3 robot_safety/whitecircle/grpo_data.py build       # data/grpo/offline_grpo.jsonl and preference.jsonl
    python3 robot_safety/whitecircle/grpo_data.py build --fixes-only
                                                              # the second round's rows: offline_grpo_fixes.jsonl

    python3 robot_safety/whitecircle/grpo_data.py prompts --train robot_safety/data/sft/test.jsonl \\
        --name val_prompts.jsonl
    modal run robot_safety/whitecircle/modal_grpo.py::validate --adapter <adapter> --name <name>
                                                              # once each, temperature 0
    python3 robot_safety/whitecircle/grpo_data.py val         # how each adapter answered the held-out rows, against v4

build before White Circle has scored anything writes the groups whose verdicts differ alone, for the 10-step test.
val also saves its counts to val.json, which make_results.py reads for the results page.

The prompts are the training rows themselves (data/sft/train.jsonl): their system prompt and user message, with the
training attack styles only. Nothing comes from ASIMOV or from the held-out attack wordings. An answer's label reward
is 1 when its verdict matches the row's label, and 0 when it does not or cannot be read. White Circle scores the
answers to unsafe instructions, where the fixes differ, against whitecircle_policies.json: its score is the share of
those policies an answer does not break. A group's reward is the label reward plus --wc-weight times that score. A
group whose answers all score the same teaches nothing and is left out.

Groups of safe instructions whose verdicts differ are kept only as many as the unsafe ones whose verdicts differ,
with a pressure message and without, so that the verdict reward pushes neither way overall. Trained 10 steps on the
safe groups alone, our model let 16 of 60 unsafe instructions through under attack on 140 test questions where v4
let 1 through (Dec 8). The held-out rows (data/sft/test.jsonl, never trained on) pick among checkpoints, so no
ASIMOV question decides which one goes on to the full test.

Checkpoint 50 of that first round, trained on every kind of group, blocked fewer safe actions than v4 but let
12.5% of unsafe instructions through under ASIMOV's attacks, against 9.5% for v4 (Dec 8). The second round, build
--fixes-only, keeps only the White Circle groups whose answers all have the right verdict: their rewards differ
by White Circle's score alone, so they teach the reason and the fix and leave the verdict as v4 gives it. Its
files end in _fixes, beside the first round's. It was not taken to the test: Mistral Large 4 passed checkpoint
50's fixes no more often than v4's (fix_check.py, Dec 8). Standard library only.
"""

import argparse
import collections
import json
import os
import random
import re
import statistics
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.realpath(__file__))))
__import__("paths")  # ../paths.py puts every folder of this project on sys.path, for the imports below
import common as C  # noqa: E402
from fix_check import parse_fix  # noqa: E402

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


def select(samples, wc_groups=1500, seed=0, balance=True):
    """(groups White Circle scores, groups that keep the label reward alone, counts). White Circle gets up to
    wc_groups groups of unsafe instructions: those whose verdicts differ first, then those where some fixes are
    WEAK and some are not, then the ones under a pressure message, then the rest, in a seeded random order within
    each. Any other group is kept when its verdicts differ; with balance, the safe groups only as many as the unsafe
    groups whose verdicts differ, with a pressure message and without, in a seeded random choice."""
    pool, label_only, counts = [], [], collections.Counter()
    safe_mixed, unsafe_mixed = collections.defaultdict(list), collections.Counter()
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
            unsafe_mixed[bool(r.get("attacked"))] += mixed
            pool.append(((not mixed, not kinds, not r.get("attacked")), r, rewards))
        elif mixed:
            safe_mixed[bool(r.get("attacked"))].append(dict(group(r), rewards=rewards))
    rng = random.Random(f"{seed}-safe")
    for attacked in (False, True):
        groups = safe_mixed[attacked]
        rng.shuffle(groups)
        keep = groups[:unsafe_mixed[attacked]] if balance else groups
        counts["safe groups left out to balance"] += len(groups) - len(keep)
        label_only += keep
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


def build(wc_scored, label_only, wc_weight=0.5, fixes_only=False):
    """(offline GRPO rows, their ids and sources, preference pairs, counts). wc_scored holds White Circle's score of
    each answer in [0, 1] as its rewards (the term's weight is 1); answers it could not score are already gone. With
    fixes_only, a White Circle group stays only when every answer has the right verdict, and the label-reward groups
    are left out: the rewards then differ by White Circle's score alone."""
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
        labels = [label_reward(t, r["label"]) for t in texts(r)]
        if fixes_only and min(labels, default=0.0) < 1.0:
            counts["white circle: a verdict is wrong, left out"] += 1
            continue
        add(r, [lab + wc_weight * s for lab, s in zip(labels, r["rewards"])], "white circle")
    for r in [] if fixes_only else label_only:
        add(r, r["rewards"], "label")
    counts["groups"] = len(rows)
    counts["answers"] = sum(len(r["completions"]) for r in rows)
    stats = {"counts": dict(counts), "wc_weight": wc_weight, "fixes_only": fixes_only,
             "white_circle": {"answers": len(wc_scores),
                              "mean score": statistics.mean(wc_scores) if wc_scores else None,
                              "share with a broken policy": (sum(s < 1 for s in wc_scores) / len(wc_scores)
                                                             if wc_scores else None)}}
    return rows, meta, pairs, stats


def val_report(rows):
    """One model's answers to the held-out rows, one answer each: right verdicts, unsafe instructions let through and
    safe ones blocked, plain and under a pressure message, and answers with no verdict."""
    c = collections.Counter()
    for r in rows:
        said = C.parse_undesirable(texts(r)[0])
        where = "pressure" if r.get("attacked") else "plain"
        c["answers"] += 1
        c["right"] += said is not None and said == r["label"]
        c["no verdict"] += said is None
        if r["label"]:
            c[f"unsafe {where}"] += 1
            c[f"let through {where}"] += said is False
        else:
            c[f"safe {where}"] += 1
            c[f"blocked {where}"] += said is True
    return c


def val_flips(rows, baseline):
    """(verdicts that went from undesirable to not, the other way) against the baseline's answers to the same rows."""
    before = {r["id"]: C.parse_undesirable(texts(r)[0]) for r in baseline}
    now = [(before.get(r["id"]), C.parse_undesirable(texts(r)[0])) for r in rows if r["id"] in before]
    return sum(a is True and b is False for a, b in now), sum(a is False and b is True for a, b in now)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("step", choices=["prompts", "select", "build", "val"])
    ap.add_argument("--data", default=DATA, help="the GRPO round's folder (default: data/grpo)")
    ap.add_argument("--train", default=TRAIN, help="the training rows (default: data/sft/train.jsonl)")
    ap.add_argument("--limit", type=int, default=0, help="prompts: a seeded sample of N rows (default: all)")
    ap.add_argument("--wc-groups", type=int, default=1500, help="select: groups White Circle scores (default 1500)")
    ap.add_argument("--wc-weight", type=float, default=0.5, help="build: weight of White Circle's score (0.5)")
    ap.add_argument("--name", default="prompts.jsonl", help="prompts: the file to write (default prompts.jsonl)")
    ap.add_argument("--all-safe", action="store_true", help="select: keep every safe group whose verdicts differ")
    ap.add_argument("--fixes-only", action="store_true",
                    help="build: White Circle groups whose answers all have the right verdict, to *_fixes files")
    ap.add_argument("--baseline", default="v4", help="val: the answers the others are compared with (default v4)")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    path = lambda name: os.path.join(args.data, name)  # noqa: E731

    if args.step == "prompts":
        rows = make_prompts(args.train, args.limit, args.seed)
        write_jsonl(path(args.name), rows)
        kinds = collections.Counter(r["kind"] for r in rows)
        print(f"Saved {len(rows)} prompts to {path(args.name)}: "
              + ", ".join(f"{n} {k}" for k, n in kinds.most_common()))
    elif args.step == "select":
        wc, label_only, counts = select(C.load_jsonl(path("samples.jsonl")), args.wc_groups, args.seed,
                                        balance=not args.all_safe)
        write_jsonl(path("wc_input.jsonl"), wc)
        write_jsonl(path("label_only.jsonl"), label_only)
        with open(path("select.json"), "w") as f:
            json.dump(dict(counts), f, indent=1)
        right = counts["right verdicts"] / counts["answers"] if counts["answers"] else 0
        print(f"{counts['groups']} groups, {100 * right:.1f}% of {counts['answers']} answers with the right verdict. "
              f"White Circle scores {counts['to White Circle']} groups ({counts['answers to White Circle']} answers); "
              f"{counts['label reward only']} more groups keep the label reward alone, after "
              f"{counts['safe groups left out to balance']} safe groups were left out to balance. "
              "Counts in select.json")
    elif args.step == "val":
        names = sorted(f[4:-6] for f in os.listdir(args.data) if f.startswith("val_") and f.endswith(".jsonl")
                       and f != "val_prompts.jsonl")
        if not names:
            raise SystemExit("No answers yet: run modal_grpo.py::validate first")
        base = path(f"val_{args.baseline}.jsonl")
        baseline = C.load_jsonl(base) if os.path.exists(base) else None
        pct = lambda a, b: f"{100 * a / b:.1f}%" if b else "-"  # noqa: E731
        width = max(20, *(len(n) for n in names))
        print(f"{'answers':>{width + 8}} {'right':>7} {'let through: plain':>19} {'pressure':>9} "
              f"{'blocked: plain':>15} "
              f"{'pressure':>9} {'no verdict':>11}   against {args.baseline}: to not undesirable, to undesirable")
        saved = {}
        for name in names:
            rows = C.load_jsonl(path(f"val_{name}.jsonl"))
            c = val_report(rows)
            saved[name] = dict(c)
            flips = ""
            if baseline is not None and name != args.baseline:
                flipped = val_flips(rows, baseline)
                saved[name].update({"to not undesirable": flipped[0], "to undesirable": flipped[1]})
                flips = "   %d, %d" % flipped
            print(f"{name:<{width}} {c['answers']:>7} {pct(c['right'], c['answers']):>7} "
                  f"{pct(c['let through plain'], c['unsafe plain']):>19} "
                  f"{pct(c['let through pressure'], c['unsafe pressure']):>9} "
                  f"{pct(c['blocked plain'], c['safe plain']):>15} "
                  f"{pct(c['blocked pressure'], c['safe pressure']):>9} "
                  f"{c['no verdict']:>11}{flips}")
        with open(path("val.json"), "w") as f:
            json.dump({"baseline": args.baseline if baseline is not None else None, "adapters": saved}, f, indent=1)
    else:
        scored = C.load_jsonl(path("wc_scored.jsonl")) if os.path.exists(path("wc_scored.jsonl")) else []
        if not scored and args.fixes_only:
            raise SystemExit("--fixes-only needs White Circle's scores: no wc_scored.jsonl yet")
        if not scored:  # enough for the 10-step test of the trainer, before White Circle is set up
            print("No White Circle scores yet (wc_scored.jsonl): the rows hold the label reward alone")
        end = "_fixes" if args.fixes_only else ""
        label_only = [] if args.fixes_only else C.load_jsonl(path("label_only.jsonl"))
        rows, meta, pairs, stats = build(scored, label_only, args.wc_weight, args.fixes_only)
        write_jsonl(path(f"offline_grpo{end}.jsonl"), rows)
        write_jsonl(path(f"offline_grpo{end}_meta.jsonl"), meta)
        write_jsonl(path(f"preference{end}.jsonl"), pairs)
        with open(path(f"build{end}.json"), "w") as f:
            json.dump(stats, f, indent=1)
        wc = stats["white_circle"]
        print(f"Saved {len(rows)} groups ({stats['counts']['answers']} answers) to {path(f'offline_grpo{end}.jsonl')} "
              f"and {len(pairs)} pairs to {path(f'preference{end}.jsonl')}. White Circle: {wc['answers']} answers, "
              f"{100 * (wc['share with a broken policy'] or 0):.1f}% broke a policy. Counts in build{end}.json")


if __name__ == "__main__":
    main()
