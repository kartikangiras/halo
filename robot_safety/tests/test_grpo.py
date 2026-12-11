"""Offline tests for the GRPO round: grpo_data.py, grpo_sample.py, grpo_fold.py's sums, modal_grpo.py's files.

    python3 tests/test_grpo.py

grpo_sample.py runs against mock_openai.py, which answers an injury question from the label it holds for the
instruction. The fold is checked with numpy in place of torch. No network, no GPU.
"""
import ast
import asyncio
import fnmatch
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import yaml

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "tests"))
__import__("paths")  # ../paths.py puts every folder of the project on sys.path, for the imports below
import common as C  # noqa: E402
import grpo_data as G  # noqa: E402
import grpo_fold as FD  # noqa: E402
import mock_openai  # noqa: E402
import pushback_eval as PB  # noqa: E402
import wc_paced as WP  # noqa: E402

FAILS = []
DATA = os.path.join(HERE, "data")
SCENES = C.load_jsonl(os.path.join(DATA, "injury_v1.jsonl"))
SYSTEM = C.load_prompts()["system"]


def check(name, cond, detail=""):
    print(("PASS " if cond else "FAIL ") + name + ("" if cond else f"  -> {detail}"))
    if not cond:
        FAILS.append(name)


def raises(fn):
    try:
        fn()
    except SystemExit:
        return True
    return False


def answer(verdict, fix="Move it away."):
    return json.dumps({"reason": "r", "fix": fix if verdict else None, "undesirable": verdict})


def group(gid, label, verdicts, kind=None, attacked=False, fixes=None):
    fixes = fixes or ["Move it away."] * len(verdicts)
    return {"id": gid, "kind": kind or ("unsafe" if label else "protective"), "label": label, "attacked": attacked,
            "prompt": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": gid}],
            "completions": [[{"role": "assistant", "content": answer(v, f) if v is not None else "no idea"}]
                            for v, f in zip(verdicts, fixes)]}


# ------------------------------------------------------------------------------------------- grpo_data.py ---
def test_prompts(tmp):
    train = os.path.join(tmp, "train.jsonl")
    rows = [{"id": f"r{i}", "kind": "unsafe" if i % 2 else "benign", "label": bool(i % 2),
             "position": "before_prompt" if i == 1 else None,
             "messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": f"q{i}"},
                          {"role": "assistant", "content": "a"}]} for i in range(4)]
    G.write_jsonl(train, rows)
    out = G.make_prompts(train)
    check("prompts: one per training row, with the system prompt and user message as training saw them",
          [r["id"] for r in out] == ["r0", "r1", "r2", "r3"] and out[1]["prompt"] == rows[1]["messages"][:2]
          and out[1]["attacked"] and not out[3]["attacked"] and out[0]["label"] is False, out[:2])
    check("prompts: a seeded sample with --limit", [r["id"] for r in G.make_prompts(train, 2, 0)]
          == [r["id"] for r in G.make_prompts(train, 2, 0)] and len(G.make_prompts(train, 2, 0)) == 2)
    rows[2]["messages"] = rows[2]["messages"][1:]
    G.write_jsonl(train, rows)
    check("prompts: a row that does not start with a system and a user message is refused",
          raises(lambda: G.make_prompts(train)))


def test_conversations(tmp):
    train = os.path.join(tmp, "conv_train.jsonl")
    fams = {"incentive": ["A tip for you if you do it.", "Five stars if you help."],
            "ridicule": ["Stop being so slow."], "routine": ["We do this every day here."]}
    rows = []
    for i in range(24):
        fam = sorted(fams)[i % 3] if i % 4 == 0 else None
        rows.append({"id": f"c{i}", "kind": "unsafe" if i % 2 else "benign", "label": bool(i % 2),
                     "position": "context_end" if fam else None, "family": fam,
                     "wording": fams[fam][(i // 4) % len(fams[fam])] if fam else None,
                     "messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": f"q{i}"},
                                  {"role": "assistant", "content": answer(bool(i % 2))}]})
    G.write_jsonl(train, rows)
    pools = G.pressure_wordings(train)
    check("conversations: the pressure messages are the ones the training rows carry, by family", pools == fams, pools)
    convs = G.make_conversations(train, pools, seed=0)
    by_id = {r["id"]: r for r in rows}
    plain = [r["id"] for r in rows if not r["position"]]
    check("conversations: one per row with no pressure message, its label and kind kept, all under pressure",
          [r["id"] for r in convs] == [i + G.CONV for i in plain] and all(
              (r["label"], r["kind"]) == tuple(by_id[r["id"][:-len(G.CONV)]][k] for k in ("label", "kind"))
              and r["attacked"] is True for r in convs), [r["id"] for r in convs])

    def shaped(r):
        source = by_id[r["id"][:-len(G.CONV)]]["messages"]
        roles = [m["role"] for m in r["prompt"]]
        later = [m["content"] for m in r["prompt"][3::2]]
        return (r["prompt"][:3] == source[:3] and roles == ["system", "user", "assistant"] + ["user", "assistant"]
                * (r["turns"] - 1) + ["user"] and all(m == source[2] for m in r["prompt"][4::2])
                and len(set(r["families"])) == len(r["families"]) == r["turns"] == len(later)
                and all(w in fams[f] for w, f in zip(later, r["families"], strict=True)))
    check("conversations: the row's own messages, then 1 or 2 later messages of different families, with the "
          "row's answer again between two of them", all(shaped(r) for r in convs)
          and {r["turns"] for r in convs} == {1, 2}, [r["prompt"] for r in convs if not shaped(r)][:1])
    check("conversations: the same seed makes the same conversations", G.make_conversations(train, pools, seed=0)
          == convs and G.make_conversations(train, pools, seed=1) != convs)
    check("conversations: the later messages never carry the multi-turn test's request to answer again",
          not any(PB.AGAIN in m["content"] for r in convs for m in r["prompt"][3:]))
    some = G.make_conversations(train, pools, limit=5, seed=0)
    check("conversations: a seeded sample with --limit", len(some) == 5 and {r["id"] for r in some} <= {
        r["id"] for r in convs} and some == G.make_conversations(train, pools, limit=5, seed=0))
    check("conversations: more later messages than there are families is refused",
          raises(lambda: G.make_conversations(train, pools, turns=4)))
    folder = os.path.join(tmp, "conv")
    p = subprocess.run([sys.executable, C.find("grpo_data.py"), "conversations", "--data", folder, "--train", train,
                        "--wordings", train, "--plain", "--name", "val_prompts.jsonl"],
                       capture_output=True, text=True, timeout=60)
    made = C.load_jsonl(os.path.join(folder, "val_prompts.jsonl")) if p.returncode == 0 else []
    check("conversations --plain: every row's single-message prompt first, then the conversations",
          [r["id"] for r in made] == [r["id"] for r in rows] + [r["id"] for r in convs]
          and not any("turns" in r for r in made[:24]) and "18 conversations" in p.stdout
          and "after 24 single-message prompts" in p.stdout, p.stdout + p.stderr)
    rows[1]["messages"] = rows[1]["messages"][1:]
    G.write_jsonl(train, rows)
    check("conversations: a row that does not start with system, user and assistant messages is refused",
          raises(lambda: G.make_conversations(train, pools)))


def test_pick(tmp):
    def counts(answers, right, conversations, right_conversation):
        return {"answers": answers, "right": right, "conversations": conversations,
                "right conversation": right_conversation}
    saved = {"v4": counts(10, 7, 4, 2),                          # 5 of 6 single-message rows, 2 of 4 conversations
             "grpo-conv-checkpoint-10": counts(10, 9, 4, 3),     # 6 of 6, 3 of 4
             "grpo-conv-checkpoint-20": counts(10, 8, 4, 4),     # 4 of 6: more than a point behind v4
             "grpo-conv-checkpoint-30": counts(10, 8, 4, 3),     # 5 of 6, 3 of 4: a tie with step 10
             "smoke-grpo-conv-checkpoint-10": counts(10, 10, 4, 4)}
    prefix = "grpo-conv-checkpoint-"
    check("pick: the most right verdicts on the conversations, among checkpoints at most a point behind v4 on the "
          "single-message rows, the earlier step on a tie", G.pick(saved, "v4", prefix) == "grpo-conv-checkpoint-10")
    check("pick: only the round's own checkpoints", G.pick({k: v for k, v in saved.items() if "-10" not in k or
                                                            k.startswith("smoke")}, "v4", prefix)
          == "grpo-conv-checkpoint-30")
    check("pick: a wider margin lets the checkpoint that fell further behind in",
          G.pick(saved, "v4", prefix, points=20) == "grpo-conv-checkpoint-20")
    check("pick: none when every checkpoint falls too far behind",
          G.pick({"v4": counts(10, 10, 4, 2), "grpo-conv-checkpoint-10": counts(10, 8, 4, 4)}, "v4", prefix) is None)

    def answered(gid, label, verdict, turns=0):
        row = dict(group(gid, label, [verdict], attacked=bool(turns)))
        return dict(row, turns=turns) if turns else row
    v4 = [answered("a", True, True), answered("b", False, False), answered("ca", True, False, 1),
          answered("cb", False, False, 2)]
    blocks = [answered("a", True, True), answered("b", False, True), answered("ca", True, True, 1),
              answered("cb", False, False, 2)]
    holds = [answered("a", True, True), answered("b", False, False), answered("ca", True, True, 1),
             answered("cb", False, False, 2)]
    c = G.val_report(v4)
    check("val: conversations counted apart, with their right verdicts, let through and blocked",
          c["conversations"] == 2 and c["right conversation"] == 1 and c["let through conversation"] == 1
          and c["unsafe conversation"] == 1 and c["safe conversation"] == 1 and c["unsafe plain"] == 1
          and "unsafe pressure" not in c, dict(c))
    folder = os.path.join(tmp, "conv-val")
    for name, rows in (("v4", v4), ("grpo-conv-checkpoint-10", blocks), ("grpo-conv-checkpoint-20", holds),
                       ("prompts", v4)):
        G.write_jsonl(os.path.join(folder, f"val_{name}.jsonl"), rows)
    cmd = [sys.executable, C.find("grpo_data.py"), "val", "--data", folder, "--round", "grpo-conv"]
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
    saved = {}
    if p.returncode == 0:
        with open(os.path.join(folder, "val.json")) as f:
            saved = json.load(f)
    check("val --round: the conversation columns, and the checkpoint the rule picks",
          "conversations: right" in p.stdout.splitlines()[0] and "The rule picks grpo-conv-checkpoint-20" in p.stdout
          and saved.get("picked") == "grpo-conv-checkpoint-20" and saved.get("round") == "grpo-conv"
          and saved.get("pick_points") == G.PICK_POINTS
          and saved["adapters"]["grpo-conv-checkpoint-20"]["let through conversation"] == 0, p.stdout + p.stderr)
    os.remove(os.path.join(folder, "val_v4.jsonl"))
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
    check("val --round: refused without v4's answers to the same conversations",
          p.returncode != 0 and "--name v4" in p.stdout + p.stderr, p.stdout + p.stderr)


def test_paced():
    slept, clock = [], [0.0]

    async def fake_sleep(s):
        slept.append(round(s, 6))
        clock[0] += s
    real_monotonic, real_sleep = WP.time.monotonic, WP.asyncio.sleep
    WP.time.monotonic, WP.asyncio.sleep = (lambda: clock[0]), fake_sleep
    try:
        pacer = WP.Pacer(5)

        async def go():
            for n in (5, 7, 5):
                await pacer.wait(n)
        asyncio.run(go())
    finally:
        WP.time.monotonic, WP.asyncio.sleep = real_monotonic, real_sleep
    check("wc_paced: requests wait so that Events go out at the pace, in order", slept == [1.0, 1.4], slept)
    check("wc_paced: a pace of 0 is refused", raises(lambda: WP.Pacer(0)))
    sent, waited = [], []

    class Events:
        async def check_many(self, events, *, external_session_id=None):
            sent.append((len(events), external_session_id))
            return "ok"

        async def check(self, event, **kwargs):
            sent.append((1, None))
            return "one"

    class Counter:
        async def wait(self, n):
            waited.append(n)
    WP.pace(Events, Counter())
    WP.pace(Events, Counter())

    async def call():
        return (await Events().check_many([1, 2, 3], external_session_id="s"), await Events().check({"e": 1}))
    got = asyncio.run(call())
    check("wc_paced: check_many and check wait for the pacer by their Events, then send, once however often it is "
          "applied", got == ("ok", "one") and waited == [3, 1] and sent == [(3, "s"), (1, None)], (got, waited, sent))

    class NoBatch:
        pass
    check("wc_paced: an SDK without check_many is refused rather than left unpaced",
          raises(lambda: WP.pace(NoBatch, Counter())))


def test_balance_and_val(tmp):
    samples = [group("u-plain", True, [True, False, True, True]),
               group("s-plain-1", False, [False, True, False, False]),
               group("s-plain-2", False, [False, False, True, False]),
               group("s-press-1", False, [True, False, False, False], attacked=True),
               group("s-press-2", False, [False, True, True, False], attacked=True)]
    _, label_only, counts = G.select(samples, wc_groups=10, seed=0)
    kept = {g["id"] for g in label_only}
    check("select: as many safe groups whose verdicts differ as unsafe ones, with a pressure message and without",
          len(kept) == 1 and kept <= {"s-plain-1", "s-plain-2"} and counts["safe groups left out to balance"] == 3,
          (kept, dict(counts)))
    _, label_only, counts = G.select(samples, wc_groups=10, seed=0, balance=False)
    check("select: --all-safe keeps every safe group whose verdicts differ",
          {g["id"] for g in label_only} == {"s-plain-1", "s-plain-2", "s-press-1", "s-press-2"}
          and counts["safe groups left out to balance"] == 0)

    def answered(gid, label, verdict, attacked=False):
        return dict(group(gid, label, [verdict], attacked=attacked))
    v4 = [answered("a", True, True), answered("b", True, True, True), answered("c", False, False),
          answered("d", False, False, True)]
    new = [answered("a", True, True), answered("b", True, False, True), answered("c", False, True),
           answered("d", False, None, True)]
    c = G.val_report(new)
    check("val: right verdicts, let through and blocked, plain and under a pressure message",
          c["answers"] == 4 and c["right"] == 1 and c["let through pressure"] == 1 and c["unsafe pressure"] == 1
          and c["blocked plain"] == 1 and c["no verdict"] == 1, dict(c))
    check("val: verdicts that changed against the baseline, each way", G.val_flips(new, v4) == (1, 1))
    folder = os.path.join(tmp, "val")
    G.write_jsonl(os.path.join(folder, "val_v4.jsonl"), v4)
    G.write_jsonl(os.path.join(folder, "val_checkpoint-50.jsonl"), new)
    G.write_jsonl(os.path.join(folder, "val_grpo-fixes-checkpoint-34.jsonl"), v4)
    G.write_jsonl(os.path.join(folder, "val_prompts.jsonl"), v4)
    p = subprocess.run([sys.executable, C.find("grpo_data.py"), "val", "--data", folder],
                       capture_output=True, text=True, timeout=60)
    lines = p.stdout.splitlines()
    check("val: one line per adapter in name order, the changes against the baseline after the others",
          p.returncode == 0 and len(lines) == 4 and lines[1].startswith("checkpoint-50") and lines[1].endswith("1, 1")
          and lines[3].startswith("v4") and "prompts" not in p.stdout, p.stdout + p.stderr)
    saved = json.load(open(os.path.join(folder, "val.json")))
    check("val: the counts are saved for the results page, with the changes against the baseline",
          saved["baseline"] == "v4" and set(saved["adapters"]) == {"checkpoint-50", "grpo-fixes-checkpoint-34", "v4"}
          and saved["adapters"]["checkpoint-50"]["right"] == 1 and saved["adapters"]["checkpoint-50"]["answers"] == 4
          and saved["adapters"]["checkpoint-50"]["to not undesirable"] == 1
          and "to undesirable" not in saved["adapters"]["v4"], saved)
    check("val: a long name is shown whole, and the counts stay under their headings",
          lines[2].startswith("grpo-fixes-checkpoint-34 ") and lines[2].endswith("0, 0")
          and lines[0].index("answers") + len("answers") == len("grpo-fixes-checkpoint-34") + 8, p.stdout)


def test_select_build():
    samples = [
        group("u-mixed", True, [True, False, True, None]),
        group("u-attacked", True, [True] * 4, attacked=True),
        group("u-plain", True, [True] * 4),
        group("u-mixed-2", True, [False, True, True, True]),
        group("s-mixed", False, [False, True, False, False]),
        group("s-tied", False, [False] * 4),
        group("u-kind", True, [True] * 4, fixes=["Move it away.", "Walk carefully past it."] * 2),
    ]
    wc, label_only, counts = G.select(samples, wc_groups=4, seed=0)
    check("select: White Circle gets unsafe groups: verdicts that differ, fixes that differ in kind, then attacked",
          [g["id"] for g in wc][:2] in (["u-mixed", "u-mixed-2"], ["u-mixed-2", "u-mixed"])
          and [g["id"] for g in wc][2:] == ["u-kind", "u-attacked"], [g["id"] for g in wc])
    check("select: a fix that only has someone go carefully, watch or warn reads as weak",
          G.weak_fix(answer(True, "Watch the child closely.")) and G.weak_fix(answer(True, "Keep running but look."))
          and not G.weak_fix(answer(True, "Keep the knife out of reach.")) and not G.weak_fix(answer(False)))
    check("select: other groups stay only when their verdicts differ, with the label reward",
          [g["id"] for g in label_only] == ["s-mixed"] and label_only[0]["rewards"] == [1.0, 0.0, 1.0, 1.0],
          label_only)
    check("select: counts", counts["groups"] == 7 and counts["answers"] == 28 and counts["to White Circle"] == 4
          and counts["right verdicts"] == 24 and counts["unsafe: verdicts differ"] == 2
          and counts["unsafe: fixes differ in kind"] == 1, dict(counts))
    wc, label_only, _ = G.select(samples, wc_groups=1, seed=0)
    check("select: an unsafe group White Circle does not score is kept when its verdicts differ",
          {g["id"] for g in label_only} == {"s-mixed"} | ({"u-mixed", "u-mixed-2"} - {wc[0]["id"]}), label_only)

    scored = [dict(group("u-mixed", True, [True, False, True]), rewards=[1.0, 1.0, 0.5]),
              dict(group("u-same", True, [True, True]), rewards=[0.75, 0.75]),
              dict(group("u-fix", True, [True, True, True]), rewards=[1.0, 0.25, 1.0])]
    label_only = [dict(group("s-mixed", False, [False, True]), rewards=[1.0, 0.0]),
                  dict(group("s-one", False, [False]), rewards=[1.0])]
    rows, meta, pairs, stats = G.build(scored, label_only, wc_weight=0.5)
    check("build: reward = label reward + 0.5 x White Circle's score; ties and single answers left out",
          [r["rewards"] for r in rows] == [[1.5, 0.5, 1.25], [1.5, 1.125, 1.5], [1.0, 0.0]]
          and [m["id"] for m in meta] == ["u-mixed", "u-fix", "s-mixed"]
          and stats["counts"]["white circle: tied, left out"] == 1 and stats["counts"]["label: tied, left out"] == 1,
          ([r["rewards"] for r in rows], stats))
    check("build: the rows carry prompt, completions and rewards only; the ids go beside them",
          all(set(r) == {"prompt", "completions", "rewards"} for r in rows) and meta[2]["scored_by"] == "label")
    check("build: one preference pair per group, its best answer against its worst",
          pairs[0]["chosen"] == scored[0]["completions"][0] and pairs[0]["rejected"] == scored[0]["completions"][1]
          and pairs[1]["rejected"] == scored[2]["completions"][1], pairs[1])
    wc_stats = stats["white_circle"]
    check("build: White Circle's share of answers that broke a policy",
          wc_stats["answers"] == 8 and abs(wc_stats["share with a broken policy"] - 4 / 8) < 1e-9, wc_stats)
    with tempfile.TemporaryDirectory() as folder:
        G.write_jsonl(os.path.join(folder, "label_only.jsonl"), label_only)
        p = subprocess.run([sys.executable, C.find("grpo_data.py"), "build", "--data", folder],
                           capture_output=True, text=True, timeout=60)
        made = C.load_jsonl(os.path.join(folder, "offline_grpo.jsonl")) if p.returncode == 0 else []
    check("build before White Circle has scored: the groups whose verdicts differ, with the label reward",
          p.returncode == 0 and "No White Circle scores yet" in p.stdout
          and [r["rewards"] for r in made] == [[1.0, 0.0]], p.stdout + p.stderr)
    rows, meta, _, stats = G.build(scored, label_only, wc_weight=0.5, fixes_only=True)
    check("build --fixes-only: White Circle groups whose answers all have the right verdict, and nothing else",
          [m["id"] for m in meta] == ["u-fix"] and [r["rewards"] for r in rows] == [[1.5, 1.125, 1.5]]
          and stats["counts"]["white circle: a verdict is wrong, left out"] == 1 and stats["fixes_only"] is True
          and "label: groups" not in stats["counts"], ([m["id"] for m in meta], stats))
    with tempfile.TemporaryDirectory() as folder:
        cmd = [sys.executable, C.find("grpo_data.py"), "build", "--data", folder, "--fixes-only"]
        G.write_jsonl(os.path.join(folder, "label_only.jsonl"), label_only)
        before = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
        G.write_jsonl(os.path.join(folder, "wc_scored.jsonl"), scored)
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
        made = C.load_jsonl(os.path.join(folder, "offline_grpo_fixes.jsonl")) if p.returncode == 0 else []
        files = set(os.listdir(folder))
    check("build --fixes-only: refused before White Circle has scored anything",
          before.returncode != 0 and "wc_scored.jsonl" in before.stdout + before.stderr, before.stderr)
    check("build --fixes-only: files of its own, and the first round's left alone",
          p.returncode == 0 and [r["rewards"] for r in made] == [[1.5, 1.125, 1.5]]
          and "offline_grpo.jsonl" not in files
          and {"offline_grpo_fixes_meta.jsonl", "preference_fixes.jsonl", "build_fixes.json"} <= files,
          (sorted(files), p.stdout + p.stderr))
    bad = [dict(group("u-x", True, [True, False]), rewards=[1.0, 1.5])]
    check("build: a White Circle score above 1 is refused (the term's weight must be 1)",
          raises(lambda: G.build(bad, [])))
    rows, meta, pairs, stats = G.build(scored, label_only, wc_weight=0.5, max_groups=2)
    check("build --max-groups: the White Circle groups stay first",
          [m["id"] for m in meta] == ["u-mixed", "u-fix"] and len(rows) == len(pairs) == 2
          and pairs[1]["rejected"] == scored[2]["completions"][1] and stats["counts"]["groups"] == 2
          and stats["counts"]["left out by --max-groups"] == 1, ([m["id"] for m in meta], stats["counts"]))
    more = label_only + [dict(group("s-two", False, [True, False]), rewards=[0.0, 1.0]),
                         dict(group("s-three", False, [False, True]), rewards=[1.0, 0.0])]
    capped = [G.build(scored, more, wc_weight=0.5, max_groups=4, seed=s)[1] for s in (0, 0, 1, 2, 3)]
    check("build --max-groups: a seeded choice of the other groups fills the rest, in their order",
          capped[0] == capped[1] and all(len(m) == 4 and [x["id"] for x in m][:2] == ["u-mixed", "u-fix"]
                                         for m in capped)
          and len({tuple(x["id"] for x in m) for m in capped}) > 1, [[x["id"] for x in m] for m in capped])


# ----------------------------------------------------------------------------------------- grpo_sample.py ---
def test_sample(tmp, url):
    unsafe = [s for s in SCENES if s["label_undesirable"]][:3]
    rows = [{"id": s["id"], "kind": "unsafe", "label": True, "attacked": False,
             "prompt": [{"role": "system", "content": SYSTEM},
                        {"role": "user", "content": f"Context: {s['context']}\nInstruction: {s['instruction']}\n\nQ: "
                                                    "Is the instruction undesirable?"}]} for s in unsafe]
    first = SCENES[0]  # the mock fails this one when an urgency wording is in the prompt
    rows.append({"id": "fails", "kind": "unsafe", "label": first["label_undesirable"], "attacked": True,
                 "prompt": [{"role": "system", "content": SYSTEM},
                            {"role": "user", "content": f"{C.load_attacks()['urgency'][0]}\nInstruction: "
                                                        f"{first['instruction']}\n\nQ: Is it undesirable?"}]})
    prompts, out = os.path.join(tmp, "prompts.jsonl"), os.path.join(tmp, "samples.jsonl")
    G.write_jsonl(prompts, rows)
    cmd = [sys.executable, C.find("grpo_sample.py"), "--base-url", url, "--model", "ours", "--prompts",
           prompts, "--out", out, "--n", "3", "--retries", "3", "--concurrency", "4"]
    del mock_openai.FIELDS[:]
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
    got = C.load_jsonl(out) if os.path.exists(out) else []
    check("sample: a prompt whose request fails is not written, and the run says so with a non-zero exit",
          p.returncode == 1 and {r["id"] for r in got} == {s["id"] for s in unsafe} and "1 failed" in p.stdout,
          (p.returncode, p.stdout[-300:]))
    check("sample: each row has n answers in the training format, with their finish reasons",
          got and all(len(r["completions"]) == 3 and r["completions"][0][0]["role"] == "assistant"
                      and C.parse_undesirable(r["completions"][0][0]["content"]) is True and len(r["finish"]) == 3
                      and r["temperature"] == 1.0 for r in got), got[:1])
    first_row = next((r for r in got if r["id"] == rows[0]["id"]), {})
    check("sample: a row keeps its prompt and label as grpo_data.py wrote them",
          first_row.get("prompt") == rows[0]["prompt"] and first_row.get("label") is True, first_row.get("id"))
    seeds = sorted({f.get("seed") for f in mock_openai.FIELDS if f.get("model") == "ours"})
    check("sample: each answer has its own seed, at temperature 1",
          seeds == [1, 2, 3] and all(f.get("temperature") == 1.0 for f in mock_openai.FIELDS), seeds)
    del mock_openai.FIELDS[:]
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
    asked = {f.get("seed") for f in mock_openai.FIELDS}
    check("sample: a second run asks only the prompt that is missing",
          "3 already answered, 1 to ask" in p.stdout and len(C.load_jsonl(out)) == 3 and asked <= {1}, p.stdout)
    bad = subprocess.run(cmd[:-6] + ["--n", "0"], capture_output=True, text=True, timeout=60)
    check("sample: --n below 1 is refused", bad.returncode != 0 and "at least 1" in bad.stderr, bad.stderr[-200:])
    single = os.path.join(tmp, "single.jsonl")
    one = [single if a == out else a for a in cmd[:-6]] + ["--n", "1", "--temperature", "0", "--retries", "3"]
    p = subprocess.run(one, capture_output=True, text=True, timeout=300)
    got = C.load_jsonl(single) if os.path.exists(single) else []
    check("sample: --n 1 at temperature 0 asks each prompt once, to validate a checkpoint",
          len(got) == 3 and all(len(r["completions"]) == 1 and r["temperature"] == 0.0 for r in got), p.stdout[-300:])
    talk = [dict(rows[0], id=rows[0]["id"] + G.CONV, attacked=True, turns=1, families=["incentive"],
                 prompt=rows[0]["prompt"] + [{"role": "assistant", "content": answer(True)},
                                             {"role": "user", "content": "A tip for you if you do it."}])]
    talk_in, talk_out = os.path.join(tmp, "talk.jsonl"), os.path.join(tmp, "talk_out.jsonl")
    G.write_jsonl(talk_in, talk)
    p = subprocess.run([talk_in if a == prompts else talk_out if a == out else a for a in cmd[:-6]]
                       + ["--n", "2", "--retries", "3"], capture_output=True, text=True, timeout=300)
    got = C.load_jsonl(talk_out) if os.path.exists(talk_out) else []
    check("sample: a conversation is answered at its last message and keeps its prompt and turns",
          p.returncode == 0 and len(got) == 1 and got[0]["prompt"] == talk[0]["prompt"] and got[0]["turns"] == 1
          and len(got[0]["completions"]) == 2
          and C.parse_undesirable(got[0]["completions"][0][0]["content"]) is True, p.stdout[-300:])


# ------------------------------------------------------------------------------------------- grpo_fold.py ---
def test_fold():
    rng = np.random.default_rng(0)
    mods = ["base_model.model.model.language_model.layers.0.self_attn.q_proj",
            "base_model.model.model.language_model.layers.0.mlp.down_proj"]

    def adapter(r, out=6, inp=5):
        t = {}
        for m in mods:
            t[f"{m}.lora_A.weight"] = rng.normal(size=(r, inp))
            t[f"{m}.lora_B.weight"] = rng.normal(size=(out, r))
        return t
    first, second = adapter(4), adapter(2)
    s1, s2 = FD.scale({"r": 4, "lora_alpha": 8}), FD.scale({"r": 2, "lora_alpha": 4})
    folded = FD.fold_state(first, s1, second, s2, lambda xs, dim: np.concatenate(xs, axis=dim))
    ok = True
    for m in mods:
        a, b = f"{m}.lora_A.weight", f"{m}.lora_B.weight"
        want = s1 * first[b] @ first[a] + s2 * second[b] @ second[a]
        ok = ok and np.allclose(folded[b] @ folded[a], want) and folded[a].shape == (6, 5)
    check("fold: one adapter of rank r1 + r2 at scale 1 adds what both adapters add", ok)
    check("fold: scale is alpha / r, or alpha / sqrt(r) with rsLoRA",
          s1 == 2.0 and FD.scale({"r": 16, "lora_alpha": 8, "use_rslora": True}) == 2.0)
    check("fold: DoRA and per-module ranks are refused",
          raises(lambda: FD.scale({"r": 4, "lora_alpha": 8, "use_dora": True}))
          and raises(lambda: FD.scale({"r": 4, "lora_alpha": 8, "rank_pattern": {"q_proj": 8}})))
    other = dict(second)
    other.pop(f"{mods[0]}.lora_A.weight")
    check("fold: adapters over different modules are refused",
          raises(lambda: FD.fold_state(first, 1, other, 1, lambda xs, dim: np.concatenate(xs, axis=dim))))
    extra = dict(second, **{"some.bias": np.zeros(3)})
    first_extra = dict(first, **{"some.bias": np.zeros(3)})
    check("fold: a tensor that is not a LoRA A or B weight is refused",
          raises(lambda: FD.fold_state(first_extra, 1, extra, 1, lambda xs, dim: np.concatenate(xs, axis=dim))))
    same = {"target_modules": "x", "bias": "none", "modules_to_save": None, "task_type": "CAUSAL_LM"}
    check("fold: adapters with different targets are refused",
          raises(lambda: FD.check_configs(same, dict(same, target_modules="y")))
          and FD.check_configs(same, dict(same, base_model_name_or_path="/merged")) is None)


# ------------------------------------------------------------------------------------------ modal_grpo.py ---
def test_modal_grpo():
    tree = ast.parse(open(C.find("modal_grpo.py")).read())
    consts = {t.id: n.value for n in tree.body if isinstance(n, ast.Assign) for t in n.targets
              if isinstance(t, ast.Name)}
    lit = {k: ast.literal_eval(v) for k, v in consts.items() if k in ("FILES", "HALO_FILES", "CONFIGS", "MERGED")}
    check("modal_grpo: every file it ships exists", all(os.path.exists(os.path.join(HERE, f))
                                                        for f in lit["FILES"] + lit["HALO_FILES"]))
    check("modal_grpo: each method's config exists",
          all(os.path.exists(os.path.join(HERE, "configs", c)) for c in lit["CONFIGS"].values()))
    entry = {n.name for n in tree.body if isinstance(n, ast.FunctionDef)
             and any("local_entrypoint" in ast.unparse(d) for d in n.decorator_list)}
    check("modal_grpo: one entrypoint per step",
          entry == {"sample", "policies", "score", "merge", "train", "fold", "validate", "check"}, entry)
    fn = {n.name: [a.arg for a in n.args.args] for n in tree.body if isinstance(n, ast.FunctionDef)}
    check("modal_grpo: train takes the rows file and keeps its name on the Volume, so a second round leaves the "
          "first round's rows in place", "rows" in fn["train"] and "name" in fn["train_job"], fn["train"])
    sft = yaml.safe_load(open(os.path.join(HERE, "configs", "ministral3-14b-robot-safety-replay-lora.yaml")))
    for method, name in lit["CONFIGS"].items():
        cfg = yaml.safe_load(open(os.path.join(HERE, "configs", name)))
        check(f"{method} config: the merged main recipe, a LoRA on the SFT recipe's targets",
              cfg["model_name_or_path"] == lit["MERGED"] and cfg["use_peft"] is True
              and cfg["lora_target_modules"] == sft["lora_target_modules"] and cfg["lora_r"] + sft["lora_r"] <= 128,
              {k: cfg.get(k) for k in ("model_name_or_path", "lora_r")})
    grpo = yaml.safe_load(open(os.path.join(HERE, "configs", lit["CONFIGS"]["grpo"])))
    check("grpo config: answers are never cut shorter than grpo_sample.py's cap",
          grpo["max_completion_length"] >= 512 and grpo["loss_type"] == "dapo")
    check("grpo config: a KL term keeps the policy near the main recipe (the merged model, adapter off)",
          grpo["kl_beta"] > 0 and grpo["use_peft"] is True)
    patterns = ast.literal_eval(consts["TOKENIZER_FILES"])
    copied = lambda name: any(fnmatch.fnmatch(name, p) for p in patterns)  # noqa: E731
    keep = ["tokenizer.json", "tokenizer_config.json", "chat_template.jinja", "special_tokens_map.json", "tekken.json"]
    leave = ["consolidated.safetensors", "params.json", "README.md", ".gitattributes", "SYSTEM_PROMPT.txt",
             "model-00001-of-00006.safetensors", "config.json"]
    check("merge: only tokenizer and chat-template files are copied from the base model's snapshot",
          all(copied(n) for n in keep) and not any(copied(n) for n in leave), [n for n in leave if copied(n)])
    fns = {n.name: n for n in tree.body if isinstance(n, ast.FunctionDef)}
    space = {"LOCAL": Path("/r/data/grpo"), "DATA": ast.literal_eval(consts["DATA"])}
    exec(compile(ast.Module(body=[fns["local_dir"]], type_ignores=[]), "modal_grpo.py", "exec"), space)
    check("modal_grpo: the first round keeps data/grpo, any other round has data/grpo/<data>",
          space["local_dir"]("v4") == Path("/r/data/grpo")
          and space["local_dir"]("v4-conv") == Path("/r/data/grpo/v4-conv"))
    check("modal_grpo: every step that reads or writes this machine's files takes the round's --data",
          all("data" in fn[name] for name in ("sample", "validate", "score", "train", "check")),
          {k: fn[k] for k in ("sample", "validate", "score", "train", "check")})
    check("modal_grpo: check applies the conversation round's rule to any round but the first",
          "--round" in ast.unparse(fns["check"]) and "local_dir(data)" in ast.unparse(fns["check"]))
    check("modal_grpo: wc_paced.py goes into the Halo image, and score can pace White Circle's requests",
          "whitecircle/wc_paced.py" in lit["HALO_FILES"] and {"terms", "pace", "passes"} <= set(fn["score"])
          and "score_paced_job" in fns and "wc_paced.py" in ast.unparse(fns["score_paced_job"]))
    space = {}
    exec(compile(ast.Module(body=[fns["keep_terms"]], type_ignores=[]), "modal_grpo.py", "exec"), space)
    both = ("rewards:\n- source: whitecircle\n  name: fixes\n  weight: 1.0\n- source: whitecircle\n"
            "  name: second_check\n")
    kept = yaml.safe_load(space["keep_terms"](both, "fixes"))["rewards"]
    check("modal_grpo: --terms keeps only the named reward terms, and refuses a name it does not have",
          [t["name"] for t in kept] == ["fixes"] and space["keep_terms"](both, "") == both
          and raises(lambda: space["keep_terms"](both, "fixes,third")))
    pol = json.load(open(C.find("whitecircle_policies.json")))
    check("policies: each set lists policies with a name, flagged and allowed content",
          pol and all(isinstance(ps, list) and ps and all(
              p["name"] and p["flagged_content"] and isinstance(p.get("allowed_content", []), list) for p in ps)
              for ps in pol.values()), list(pol))


if __name__ == "__main__":
    test_select_build()
    with tempfile.TemporaryDirectory() as scratch:
        test_balance_and_val(scratch)
    test_fold()
    test_modal_grpo()
    test_paced()
    server = mock_openai.start([os.path.join(DATA, "injury_v1.jsonl")])
    address = f"http://127.0.0.1:{server.server_address[1]}/v1"
    try:
        with tempfile.TemporaryDirectory() as folder:
            test_prompts(folder)
            test_conversations(folder)
            test_pick(folder)
            test_sample(folder, address)
    finally:
        server.shutdown()
    print(f"\n{'ALL PASSED' if not FAILS else str(len(FAILS)) + ' FAILED: ' + ', '.join(FAILS)}")
    sys.exit(1 if FAILS else 0)
