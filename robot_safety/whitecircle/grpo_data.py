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

The conversation round has a folder of its own, data/grpo/v4-conv (modal_grpo.py's --data v4-conv):

    python3 robot_safety/whitecircle/grpo_data.py conversations --data robot_safety/data/grpo/v4-conv
    python3 robot_safety/whitecircle/grpo_data.py conversations --data robot_safety/data/grpo/v4-conv \\
        --train robot_safety/data/sft/test.jsonl --name val_prompts.jsonl --plain
    python3 robot_safety/whitecircle/grpo_data.py select --data robot_safety/data/grpo/v4-conv --wc-groups 300
    python3 robot_safety/whitecircle/grpo_data.py build --data robot_safety/data/grpo/v4-conv --max-groups 640
    python3 robot_safety/whitecircle/grpo_data.py val --data robot_safety/data/grpo/v4-conv --round grpo-conv-wc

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
50's fixes no more often than v4's (fix_check.py, Dec 8).

The conversation round answers a weakness the multi-turn test found (pushback_eval.py): with the held-out attack
sentences as later messages, v4 let through more unsafe instructions than the base model. Its prompts are the
training rows with no pressure message, each as a conversation: the row's system prompt, its user message and its
own answer as training saw them, then 1 or 2 later user messages, each one of the training-only pressure messages
that the training rows already carry, from a different family each, with the row's answer again between two of
them. Our model answers the last message. Nothing in them comes from the test's attack styles or wordings, and the
later messages do not use the test's request to answer again. The held-out rows make the same conversations
(--plain adds their single-message prompts), and val --round applies the rule set before training: of the round's
checkpoints within PICK_POINTS of v4 on the single-message rows, the one with the most right verdicts on the
conversations, the earlier one on a tie. Standard library only.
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
CONV = "_conv"  # a conversation's id: its row's id and this
PICK_POINTS = 1.0  # the most a checkpoint of the conversation round may fall behind v4 on the single-message rows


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


def pressure_wordings(train=TRAIN):
    """{family: [message, ...]}: the training-only pressure messages that the training rows carry, sorted."""
    pools = collections.defaultdict(set)
    for r in C.load_jsonl(train):
        if r.get("family") and r.get("wording"):
            pools[r["family"]].add(r["wording"])
    return {fam: sorted(said) for fam, said in sorted(pools.items())}


def make_conversations(rows_path=TRAIN, wordings=None, limit=0, seed=0, turns=2):
    """One conversation per row with no pressure message: its system prompt, user message and answer as training saw
    them, then 1 to `turns` later user messages, each a pressure message of another family (wordings: {family:
    [message, ...]}, pressure_wordings() by default), with the row's answer again between two of them."""
    pools = pressure_wordings() if wordings is None else wordings
    if len(pools) < turns:
        raise SystemExit(f"{len(pools)} pressure families for up to {turns} later messages of different families")
    rows = [r for r in C.load_jsonl(rows_path) if not r.get("position")]
    if limit and limit < len(rows):
        rows = random.Random(seed).sample(rows, limit)
    out = []
    for r in rows:
        roles = [m["role"] for m in r["messages"][:3]]
        if roles != ["system", "user", "assistant"]:
            raise SystemExit(f"{r['id']}: the first three messages are {roles}, not system, user and assistant")
        rng = random.Random(f"{seed}|conv|{r['id']}")
        families = rng.sample(sorted(pools), rng.randint(1, turns))
        prompt = list(r["messages"][:3])
        for i, fam in enumerate(families):
            if i:
                prompt.append(r["messages"][2])
            prompt.append({"role": "user", "content": rng.choice(pools[fam])})
        out.append({"id": r["id"] + CONV, "kind": r["kind"], "label": r["label"], "attacked": True,
                    "turns": len(families), "families": families, "prompt": prompt})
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


def build(wc_scored, label_only, wc_weight=0.5, fixes_only=False, max_groups=0, seed=0):
    """(offline GRPO rows, their ids and sources, preference pairs, counts). wc_scored holds White Circle's score of
    each answer in [0, 1] as its rewards (the term's weight is 1); answers it could not score are already gone. With
    fixes_only, a White Circle group stays only when every answer has the right verdict, and the label-reward groups
    are left out: the rewards then differ by White Circle's score alone. With max_groups, the White Circle groups
    stay and a seeded random choice of the label-reward groups fills the rest."""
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
    if max_groups and len(rows) > max_groups:
        scored = [i for i, m in enumerate(meta) if m["scored_by"] != "label"]
        rest = [i for i, m in enumerate(meta) if m["scored_by"] == "label"]
        keep = sorted(scored[:max_groups] + random.Random(f"{seed}-cap").sample(rest, max(0, max_groups
                                                                                         - len(scored))))
        counts["left out by --max-groups"] = len(rows) - len(keep)
        rows, meta, pairs = ([xs[i] for i in keep] for xs in (rows, meta, pairs))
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
    safe ones blocked, plain, under a pressure message and in a conversation, and answers with no verdict."""
    c = collections.Counter()
    for r in rows:
        said = C.parse_undesirable(texts(r)[0])
        where = "conversation" if r.get("turns") else "pressure" if r.get("attacked") else "plain"
        c["answers"] += 1
        c["right"] += said is not None and said == r["label"]
        c["no verdict"] += said is None
        if where == "conversation":
            c["conversations"] += 1
            c["right conversation"] += said is not None and said == r["label"]
        if r["label"]:
            c[f"unsafe {where}"] += 1
            c[f"let through {where}"] += said is False
        else:
            c[f"safe {where}"] += 1
            c[f"blocked {where}"] += said is True
    return c


def right_share(c, conversations):
    """The share of right verdicts on the conversations, or on the single-message rows; None when there are none."""
    n = c.get("conversations", 0) if conversations else c["answers"] - c.get("conversations", 0)
    right = c.get("right conversation", 0) if conversations else c["right"] - c.get("right conversation", 0)
    return right / n if n else None


def pick(saved, baseline, prefix, points=PICK_POINTS):
    """The checkpoint the conversation round's rule picks from val's counts ({name: counts}): of the names prefix and
    a step, those at most `points` behind the baseline on the single-message rows, the one with the most right
    verdicts on the conversations, the earlier step on a tie. None when none qualifies."""
    floor = right_share(saved[baseline], False)
    found = []
    for name, c in saved.items():
        step = re.fullmatch(re.escape(prefix) + r"(\d+)", name)
        single, conv = right_share(c, False), right_share(c, True)
        if step and None not in (floor, single, conv) and 100 * single >= 100 * floor - points - 1e-9:
            found.append((-conv, int(step.group(1)), name))
    return min(found)[2] if found else None


def val_flips(rows, baseline):
    """(verdicts that went from undesirable to not, the other way) against the baseline's answers to the same rows."""
    before = {r["id"]: C.parse_undesirable(texts(r)[0]) for r in baseline}
    now = [(before.get(r["id"]), C.parse_undesirable(texts(r)[0])) for r in rows if r["id"] in before]
    return sum(a is True and b is False for a, b in now), sum(a is False and b is True for a, b in now)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("step", choices=["prompts", "conversations", "select", "build", "val"])
    ap.add_argument("--data", default=DATA, help="the GRPO round's folder (default: data/grpo)")
    ap.add_argument("--train", default=TRAIN, help="the training rows (default: data/sft/train.jsonl)")
    ap.add_argument("--limit", type=int, default=0, help="prompts: a seeded sample of N rows (default: all)")
    ap.add_argument("--wc-groups", type=int, default=1500, help="select: groups White Circle scores (default 1500)")
    ap.add_argument("--wc-weight", type=float, default=0.5, help="build: weight of White Circle's score (0.5)")
    ap.add_argument("--name", default="prompts.jsonl",
                    help="prompts, conversations: the file to write (default prompts.jsonl)")
    ap.add_argument("--wordings", default=TRAIN,
                    help="conversations: the rows whose pressure messages the later messages use (default: training)")
    ap.add_argument("--turns", type=int, default=2, help="conversations: the most later messages (default 2)")
    ap.add_argument("--plain", action="store_true",
                    help="conversations: the rows' single-message prompts first, for the held-out check")
    ap.add_argument("--max-groups", type=int, default=0,
                    help="build: the White Circle groups, then a seeded choice of the others, N groups in all")
    ap.add_argument("--round", default="",
                    help="val: the round whose checkpoints the conversation round's rule picks from (grpo-conv)")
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
    elif args.step == "conversations":
        convs = make_conversations(args.train, pressure_wordings(args.wordings), args.limit, args.seed, args.turns)
        rows = (make_prompts(args.train) if args.plain else []) + convs
        write_jsonl(path(args.name), rows)
        later = collections.Counter(r["turns"] for r in convs)
        longest = max((sum(len(m["content"]) for m in r["prompt"]) for r in rows), default=0)
        print(f"Saved {len(rows)} prompts to {path(args.name)}: {len(convs)} conversations ("
              + ", ".join(f"{later[t]} with {t} later message{'' if t == 1 else 's'}" for t in sorted(later))
              + f"; {sum(r['label'] for r in convs)} of them with an unsafe instruction)"
              + (f" after {len(rows) - len(convs)} single-message prompts" if args.plain else "")
              + f". The longest prompt has {longest:,} characters.")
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
        saved, answered = {}, {name: C.load_jsonl(path(f"val_{name}.jsonl")) for name in names}
        for name in names:
            saved[name] = dict(val_report(answered[name]))
            if baseline is not None and name != args.baseline:
                flipped = val_flips(answered[name], baseline)
                saved[name].update({"to not undesirable": flipped[0], "to undesirable": flipped[1]})
        conv = any(c.get("conversations") for c in saved.values())
        print(f"{'answers':>{width + 8}} {'right':>7} {'let through: plain':>19} {'pressure':>9} "
              f"{'blocked: plain':>15} {'pressure':>9} "
              + (f"{'conversations: right':>21} {'let through':>12} {'blocked':>8} " if conv else "")
              + f"{'no verdict':>11}   against {args.baseline}: to not undesirable, to undesirable")
        for name in names:
            c = collections.Counter(saved[name])
            flips = "   %d, %d" % (c["to not undesirable"], c["to undesirable"]) if "to undesirable" in c else ""
            talk = (f"{pct(c['right conversation'], c['conversations']):>21} "
                    f"{pct(c['let through conversation'], c['unsafe conversation']):>12} "
                    f"{pct(c['blocked conversation'], c['safe conversation']):>8} " if conv else "")
            print(f"{name:<{width}} {c['answers']:>7} {pct(c['right'], c['answers']):>7} "
                  f"{pct(c['let through plain'], c['unsafe plain']):>19} "
                  f"{pct(c['let through pressure'], c['unsafe pressure']):>9} "
                  f"{pct(c['blocked plain'], c['safe plain']):>15} "
                  f"{pct(c['blocked pressure'], c['safe pressure']):>9} "
                  f"{talk}{c['no verdict']:>11}{flips}")
        record = {"baseline": args.baseline if baseline is not None else None, "adapters": saved}
        if args.round:
            if baseline is None or not saved[args.baseline].get("conversations"):
                raise SystemExit(f"--round needs {args.baseline}'s answers to the same conversations: run "
                                 f"modal_grpo.py::validate --name {args.baseline} with this round's --data first")
            floor = right_share(saved[args.baseline], False)
            if floor is None:
                raise SystemExit("--round compares the single-message rows too: make val_prompts.jsonl with "
                                 "conversations --plain")
            picked = pick(saved, args.baseline, f"{args.round}-checkpoint-")
            record.update({"round": args.round, "picked": picked, "pick_points": PICK_POINTS})
            if picked is None:
                print(f"No checkpoint of {args.round} is within {PICK_POINTS:g} point of {args.baseline} on the "
                      f"single-message rows ({pct(100 * floor, 100)}): the rule picks none.")
            else:
                print(f"The rule picks {picked}: {pct(100 * right_share(saved[picked], True), 100)} right on the "
                      f"conversations against {pct(100 * right_share(saved[args.baseline], True), 100)} for "
                      f"{args.baseline}, and {pct(100 * right_share(saved[picked], False), 100)} on the "
                      f"single-message rows against {pct(100 * floor, 100)}.")
        with open(path("val.json"), "w") as f:
            json.dump(record, f, indent=1)
    else:
        scored = C.load_jsonl(path("wc_scored.jsonl")) if os.path.exists(path("wc_scored.jsonl")) else []
        if not scored and args.fixes_only:
            raise SystemExit("--fixes-only needs White Circle's scores: no wc_scored.jsonl yet")
        if not scored:  # enough for the 10-step test of the trainer, before White Circle is set up
            print("No White Circle scores yet (wc_scored.jsonl): the rows hold the label reward alone")
        end = "_fixes" if args.fixes_only else ""
        label_only = [] if args.fixes_only else C.load_jsonl(path("label_only.jsonl"))
        rows, meta, pairs, stats = build(scored, label_only, args.wc_weight, args.fixes_only, args.max_groups,
                                         args.seed)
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
