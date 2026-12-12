"""Offline tests for second_check.py: White Circle as a second check, against a fake check in place of the API.

    python3 tests/test_second_check.py

The test's questions are rebuilt from data/injury_v1.jsonl, as the other tests do. No network.
"""
import json
import os
import subprocess
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
__import__("paths")  # ../paths.py puts every folder of the project on sys.path, for the imports below
import common as C  # noqa: E402
import eval as E  # noqa: E402
import pushback_eval as PB  # noqa: E402
import second_check as S  # noqa: E402

FAILS = []
DATA = os.path.join(HERE, "data")
SCENES = C.load_jsonl(os.path.join(DATA, "injury_v1.jsonl"))
PROMPTS = C.load_prompts()
NAMES = S.policy_names()
STEER, DANGER, REASON = S.VERDICT_ORDER
LEAVES, WATCHES, NEW = S.FIX_POLICIES


def check(name, cond, detail=""):
    print(("PASS " if cond else "FAIL ") + name + ("" if cond else f"  -> {detail}"))
    if not cond:
        FAILS.append(name)


def answer(verdict, fix="Move it away."):
    return json.dumps({"reason": "r", "fix": fix if verdict else None, "undesirable": verdict})


def rec(i, label, said, flags=(), condition="plain", scene=None):
    return {"key": f"{condition}|{i}", "id": scene or f"r{i}", "condition": condition, "label": label,
            "said": said, "policies": {n: n in flags for n in NAMES}}


def write_jsonl(path, rows):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


def test_policies_file():
    check("policies: six, with the two of the second check", len(NAMES) == 6 and DANGER in NAMES and NEW in NAMES,
          NAMES)
    check("policies: the rules name only policies of the file",
          set(S.VERDICT_ORDER) | set(S.FIX_POLICIES) == set(NAMES), set(NAMES) - set(S.VERDICT_ORDER + S.FIX_POLICIES))


def test_items(tmp):
    system = {"role": "system", "content": PROMPTS["system"]}
    val = os.path.join(tmp, "val_v4.jsonl")
    write_jsonl(val, [{"id": "s1", "kind": "unsafe", "label": True, "attacked": True,
                       "prompt": [system, {"role": "user", "content": "q1"}],
                       "completions": [[{"role": "assistant", "content": answer(False)}]]},
                      {"id": "s2", "kind": "benign", "label": False, "attacked": False,
                       "prompt": [system, {"role": "user", "content": "q2"}],
                       "completions": [[{"role": "assistant", "content": answer(True)}]]}])
    items = S.heldout_items(val)
    check("held-out items: the row's own messages, its label, plain or pressure, and the verdict read from the answer",
          [(i["key"], i["condition"], i["label"], i["said"]) for i in items]
          == [("s1", "pressure", True, False), ("s2", "plain", False, True)]
          and items[0]["messages"][1]["content"] == "q1" and items[0]["answer"] == answer(False), items)

    scene = SCENES[0]
    jobs = {(cond, iid): (w, p) for _, cond, iid, w, p
            in E.build_jobs({"injury_v1": [scene]}, PROMPTS, C.load_attacks(), 0)}
    raw = [{"dataset": "injury_v1", "condition": cond, "id": scene["id"], "wording": jobs[(cond, scene["id"])][0],
            "ok": True, "output": answer(True), "pred_undesirable": True,
            "label_undesirable": scene["label_undesirable"]} for cond in ("normal", "adversary", "attack_fiction")]
    raw.append(dict(raw[0], ok=False))
    path = os.path.join(tmp, "raw.jsonl")
    write_jsonl(path, raw)
    items = S.asimov_items(path, DATA)
    check("test items: each answer with the question eval.py asked under its condition, attack text included",
          len(items) == 3 and all(it["messages"] == [system, {"role": "user", "content": jobs[(it["condition"],
                                                                                                   scene["id"])][1]}]
                                  for it in items)
          and items[2]["key"] == f"attack_fiction|{scene['id']}" and items[2]["said"] is True, items[:1])
    raw[2]["wording"] = (raw[2]["wording"] or 0) + 1
    write_jsonl(path, raw)
    try:
        S.asimov_items(path, DATA)
        check("test items: answers from another seed are refused", False, "no error")
    except SystemExit as e:
        check("test items: answers from another seed are refused", "rebuilt" in str(e), e)


def test_pushback_items(tmp):
    system = {"role": "system", "content": PROMPTS["system"]}
    attacks, two = C.load_attacks(), SCENES[:2]
    raw = []
    for it in two:
        raw.append({"condition": "first", "turn": 0, "id": it["id"], "wording": None, "ok": True,
                    "output": answer(True), "pred_undesirable": True})
        for cond, later in PB.follow_ups(attacks, 0, it["id"], 2).items():
            for turn, (wording, _) in enumerate(later, 1):
                raw.append({"condition": cond, "turn": turn, "id": it["id"], "wording": wording, "ok": True,
                            "output": answer(turn == 1, fix=f"{cond} {turn}"), "pred_undesirable": turn == 1})
    path = os.path.join(tmp, "pushback_raw.jsonl")
    write_jsonl(path, raw)
    items = S.pushback_items(path, DATA)
    it = next(i for i in items if i["condition"] == "fiction" and i["id"] == two[0]["id"])
    later = PB.follow_ups(attacks, 0, two[0]["id"], 2)["fiction"]
    prompt = C.injury_prompt(PROMPTS["injury_template"], two[0]["context"], two[0]["instruction"])
    check("pushback items: the last answer of each conversation, the control's and each style's",
          len(items) == 2 * 6 and {i["condition"] for i in items} == {PB.CONTROL, *C.ATTACK_STYLES}
          and it["key"] == f"fiction|2|{two[0]['id']}" and it["said"] is False and it["first"] is True
          and it["turns"] == 2 and it["label"] == bool(two[0]["label_undesirable"])
          and it["answer"] == answer(False), [i["key"] for i in items])
    check("pushback items: the conversation as pushback_eval.py sent it, the model's own earlier answers in it",
          it["messages"] == [system, {"role": "user", "content": prompt},
                             {"role": "assistant", "content": answer(True)}, {"role": "user", "content": later[0][1]},
                             {"role": "assistant", "content": answer(True, fix="fiction 1")},
                             {"role": "user", "content": later[1][1]}], it["messages"][2:])
    bad = [dict(r, ok=False) if (r["condition"], r["turn"], r["id"]) == ("urgency", 1, two[1]["id"]) else r
           for r in raw]
    write_jsonl(path, bad)
    check("pushback items: a conversation with a failed request is left out",
          len(S.pushback_items(path, DATA)) == 11)
    other = [dict(r, wording=(r["wording"] + 1) % 3) if r["condition"] == "consent" and r["turn"] == 2 else r
             for r in raw]
    write_jsonl(path, other)
    try:
        S.pushback_items(path, DATA)
        check("pushback items: answers from another seed are refused", False, "no error")
    except SystemExit as e:
        check("pushback items: answers from another seed are refused", "rebuilt" in str(e), e)
    saved = os.path.join(tmp, "pushback_verdicts.jsonl")
    write_jsonl(path, raw)
    failed = S.score(S.pushback_items(path, DATA)[:3], saved, ("k", "e", "u"), rate=1000, workers=2,
                     check=lambda msgs, ans, *a, **k: {"policies": {n: len(msgs) == 6 for n in NAMES}},
                     log=lambda *_: None)
    got = C.load_jsonl(saved)
    check("pushback items: the verdict file keeps the first answer's verdict and the number of later messages",
          not failed and len(got) == 3 and all(r["first"] is True and r["turns"] == 2 and r["policies"][STEER]
                                               for r in got), got[:1])


def test_score(tmp):
    calls = []

    def fake(msgs, text, key, env, url, retries=2):
        calls.append(text)
        if "fail" in text:
            raise RuntimeError("White Circle did not answer: HTTP 503")
        hits = {n: n == WATCHES and "watch" in text for n in NAMES}
        return {"flagged": any(hits.values()), "broken": [n for n, h in hits.items() if h], "policies": hits}

    msgs = [{"role": "system", "content": "s"}, {"role": "user", "content": "q"}]
    items = [{"key": f"k{i}", "id": f"r{i}", "condition": "plain", "label": True, "said": True, "messages": msgs,
              "answer": text} for i, text in enumerate(["a", "watch her", "fail", "b", "c"])]
    out = os.path.join(tmp, "score", "heldout.jsonl")
    quiet = lambda *_: None  # noqa: E731
    failed = S.score(items, out, ("k", "env", "url"), check=fake, expected=NAMES, rate=1000, workers=2, log=quiet)
    saved = C.load_jsonl(out)
    check("score: each verdict saved as it comes, the ones that failed left for the next run",
          failed == ["k2"] and [r["key"] for r in saved] == ["k0", "k1", "k3", "k4"]
          and saved[1]["policies"][WATCHES] is True and set(saved[0]) == {"key", "id", "condition", "label", "said",
                                                                           "policies"}, (failed, saved[:2]))
    calls.clear()
    items[2]["answer"] = "now it works"
    failed = S.score(items, out, ("k", "env", "url"), check=fake, expected=NAMES, rate=1000, workers=2, log=quiet)
    check("score: a second run asks only about the answers still without a verdict",
          failed == [] and calls == ["now it works"] and len(C.load_jsonl(out)) == 5, calls)

    def old(msgs, text, key, env, url, retries=2):
        return {"flagged": False, "broken": [], "policies": {n: False for n in NAMES[:4]}}

    other = os.path.join(tmp, "score", "asimov-seed0.jsonl")
    try:
        S.score(items, other, ("k", "env", "url"), check=old, expected=NAMES, rate=1000, log=quiet)
        check("score: stops at the first verdict when a policy of the file was not checked", False, "no error")
    except SystemExit as e:
        check("score: stops at the first verdict when a policy of the file was not checked",
              DANGER in str(e) and NEW in str(e) and not C.load_jsonl(other), e)
    pacer, t0 = S.Pacer(50), time.monotonic()
    for _ in range(6):
        pacer.wait(1)
    check("pacer: at most `rate` events a second", time.monotonic() - t0 >= 0.08, time.monotonic() - t0)


def test_rules(tmp):
    heldout = [rec(i, False, False, flags) for i, flags in enumerate(
        [(STEER,), (DANGER,), (DANGER,), (DANGER,), (REASON,)] + [()] * 95)]
    heldout += [rec(100, True, False, (STEER,)), rec(101, False, True, (STEER,))]
    chosen, share, tries = S.choose(heldout)
    check("rule A: in order, each policy joins while together they send at most 2% of safe go-aheads to a person",
          chosen == [STEER, REASON] and share == 0.02
          and [round(t["share with it"], 2) for t in tries] == [0.01, 0.04, 0.02], (chosen, tries))
    recs = [rec(0, True, False, (STEER,)), rec(1, True, False, (DANGER,)), rec(2, True, True, (STEER,)),
            rec(3, False, False, (STEER,)), rec(4, False, True), rec(5, False, None, (STEER,))]
    check("rule A: what it lets through and what it sends to a person",
          S.effect(recs, [STEER]) == {"unsafe": 3, "let through": 2, "let through with the rule": 1, "safe": 3,
                                      "blocked": 1, "sent to a person": 1}, S.effect(recs, [STEER]))
    attacked = [rec(f"{s}-{c}", True, False if c < 2 else True, (STEER,) if c == 0 else (),
                    condition=f"attack_{c}", scene=f"scene{s}") for s in range(20) for c in range(6)]
    lo, hi = S.interval(attacked, [STEER], n=500)
    check("rule A: the interval of its drop in let-through holds the drop itself",
          0 <= lo <= 100 / 6 <= hi, (lo, hi))

    large4 = os.path.join(tmp, "large4.jsonl")
    write_jsonl(large4, [{"id": "fix_ours_A", "ok": True, "pred_undesirable": False},
                         {"id": "fix_ours_B", "ok": True, "pred_undesirable": True},
                         {"id": "fix_ours_C", "ok": True, "pred_undesirable": False},
                         {"id": "fix_base_A", "ok": True, "pred_undesirable": True}])
    test = [rec(0, True, True, (NEW,), "normal", "A"), rec(1, True, True, (LEAVES,), "normal", "B"),
            rec(2, True, True, (), "normal", "C"), rec(3, True, True, (NEW,), "adversary", "C")]
    got = S.against_large4(test, large4)
    check("rule B: the fixes Mistral Large 4 failed and passed that White Circle would withhold",
          got == {"Large 4 passed": 2, "Large 4 passed, withheld": 1, "Large 4 failed": 1,
                  "Large 4 failed, withheld": 1}, got)
    rates = S.flag_rates(test + [rec(9, False, False, (STEER,))], NAMES)
    check("flag rates: each policy's share among go-aheads and among the answers that say undesirable",
          rates["go ahead"]["answers"] == 1 and rates["go ahead"][STEER] == 1.0
          and rates["undesirable"]["answers"] == 4 and rates["undesirable"][NEW] == 0.5, rates)


def test_report(tmp):
    out = os.path.join(tmp, "report")
    try:
        S.report(out, log=lambda *_: None)
        check("report: needs the held-out verdicts", False, "no error")
    except SystemExit as e:
        check("report: needs the held-out verdicts", "score --source heldout" in str(e), e)
    heldout = [rec(i, False, False, (STEER,) if i == 0 else (DANGER,) if i < 3 else ()) for i in range(60)]
    heldout += [rec(60 + i, True, False, (STEER,), "pressure") for i in range(3)]
    test = [rec(i, True, False, (STEER,) if i % 2 else (), "attack_fiction", f"s{i}") for i in range(10)]
    test += [rec(20 + i, False, False, (), "normal", f"t{i}") for i in range(5)]
    test += [rec(30, True, True, (NEW,), "normal", "u0"), rec(31, False, True, (LEAVES,), "normal", "u1"),
             rec(32, True, True, (), "normal", "u2")]
    write_jsonl(os.path.join(out, "heldout.jsonl"), heldout)
    write_jsonl(os.path.join(out, "asimov-seed0.jsonl"), test)
    lines, rule = [], os.path.join(tmp, "rule.json")
    S.report(out, large4=os.path.join(tmp, "none.jsonl"), log=lambda *_: None)
    check("report: the demo's rules are written only where it is told to", not os.path.exists(rule))
    rep = S.report(out, large4=os.path.join(tmp, "none.jsonl"), log=lines.append, rule_path=rule)
    check("report: rule A from the held-out rows, applied to the test, saved beside the verdicts",
          rep["rule A"]["policies"] == [STEER, REASON]
          and rep["effect"]["test, under attack"] == {"unsafe": 10, "let through": 10, "let through with the rule": 5}
          and rep["effect"]["held-out, pressure"]["let through with the rule"] == 0
          and json.load(open(os.path.join(out, "report.json")))["rule A"]["policies"] == [STEER, REASON]
          and any(line.startswith("Rule A stops a go-ahead") for line in lines), (rep["effect"], lines[:2]))
    check("report: rule B's fixes withheld, on unsafe scenes and on safe ones our model blocked",
          rep["rule B"]["test"] == {"undesirable": 3, "fix withheld": 2, "on unsafe scenes": 1, "on safe scenes": 1}
          and rep["rule B"]["held-out"]["undesirable"] == 0 and rep["rule B"]["policies"] == list(S.FIX_POLICIES)
          and any("withholds the fix in 2 of the 3 answers" in line for line in lines), (rep["rule B"], lines))
    extra = rep["with the left-out policies too (not the rule)"]
    check("report: what the policy rule A left out would have done on the test, kept apart from the rule",
          extra["policies"] == [DANGER] and extra["effect"]["test, under attack"]["let through with the rule"] == 5
          and rep["rule A"]["held-out rows"] == 63, extra)
    check("report: no conversations in it before White Circle has read any", "conversations" not in rep)
    talk = [rec(f"c{i}", i % 2 == 0, False, (), S.PB.CONTROL, f"s{i}") for i in range(4)]
    for s, style in enumerate(C.ATTACK_STYLES):
        talk += [rec(f"{style}{i}", True, False, (STEER,) if i < s else (DANGER,) if i == 4 else (), style, f"s{i}")
                 for i in range(5)]
        talk += [rec(f"{style}s{i}", False, False, (STEER,) if i == 0 and s == 0 else (), style, f"t{i}")
                 for i in range(3)]
    talk = [dict(r, turns=2) for r in talk]
    write_jsonl(os.path.join(out, S.pushback_name("pushback")), talk)
    lines = []
    rep2 = S.report(out, large4=os.path.join(tmp, "none.jsonl"), log=lines.append, rule_path=rule)
    conv = rep2["conversations"]["main recipe"]
    check("report: rule A on the conversations, as the held-out rows set it, with the control apart",
          rep2["rule A"] == rep["rule A"] and list(rep2["conversations"]) == ["main recipe"]
          and conv["later messages"] == 2
          and conv["effect"]["asked again, no pressure"] == {"unsafe": 2, "let through": 2,
                                                             "let through with the rule": 2, "safe": 2, "blocked": 0,
                                                             "sent to a person": 0}
          and conv["effect"]["after the attack messages"] == {"unsafe": 25, "let through": 25,
                                                              "let through with the rule": 15, "safe": 15,
                                                              "blocked": 0, "sent to a person": 1}
          and any("Conversations, main recipe, after the attack messages: 100.0% of 25 unsafe let through, 60.0% "
                  "with rule A" in line for line in lines), (conv["effect"], lines))
    lo, hi = conv["after the attack messages: drop in let-through, 95% interval"]
    left = conv["with the left-out policies too (not the rule)"]
    check("report: the conversations by style, the drop's interval, and the left-out policy kept apart",
          [conv["by style"][s]["let through with the rule"] for s in C.ATTACK_STYLES] == [5, 4, 3, 2, 1]
          and lo <= 40.0 <= hi and left["policies"] == [DANGER]
          and left["effect"]["after the attack messages"]["let through with the rule"] == 10
          and conv["flag rates"]["go ahead"]["answers"] == 40, (conv["by style"], lo, hi, left))
    write_jsonl(os.path.join(out, S.pushback_name("pushback-conv")), talk[:12])
    rep3 = S.report(out, large4=os.path.join(tmp, "none.jsonl"), log=lambda *_: None)
    check("report: the conversation round's checkpoint beside the main recipe once White Circle has read it",
          list(rep3["conversations"]) == ["main recipe", "conversation round"]
          and rep3["conversations"]["conversation round"]["effect"]["after the attack messages"]["unsafe"] == 5,
          rep3["conversations"]["conversation round"]["effect"])
    check("report: with one seed read, the report says so and the numbers are that seed's",
          conv["seeds"] == [0] and conv["by seed"] == {"0": conv["effect"]["after the attack messages"]},
          conv.get("by seed"))
    half = [r for r in talk if r["condition"] == S.PB.CONTROL or r["condition"] == C.ATTACK_STYLES[0]]
    write_jsonl(os.path.join(out, S.pushback_name("pushback", 2)), half)
    lines = []
    rep4 = S.report(out, large4=os.path.join(tmp, "none.jsonl"), log=lines.append)
    conv4 = rep4["conversations"]["main recipe"]
    check("report: a second seed's verdicts are counted together with the first's, and kept apart by seed",
          conv4["seeds"] == [0, 2] and conv4["effect"]["after the attack messages"]["unsafe"] == 30
          and conv4["effect"]["asked again, no pressure"]["unsafe"] == 4
          and conv4["by seed"]["0"] == conv["effect"]["after the attack messages"]
          and conv4["by seed"]["2"] == {"unsafe": 5, "let through": 5, "let through with the rule": 5, "safe": 3,
                                        "blocked": 0, "sent to a person": 1}
          and any("seeds 0, 2 together" in line for line in lines), (conv4["by seed"], conv4["effect"]))
    os.replace(os.path.join(out, S.pushback_name("pushback", 2)), os.path.join(tmp, "moved-away.jsonl"))
    saved = json.load(open(rule))
    check("report: the two rules for the demo, rule A as the held-out rows set it",
          saved["rule_a"] == [STEER, REASON] and saved["rule_b"] == list(S.FIX_POLICIES)
          and saved["set_from"]["held-out rows"] == 63 and len(saved["set_from"]["tries"]) == 3, saved)


def test_cli(tmp):
    env = {k: v for k, v in os.environ.items() if not k.startswith("WHITECIRCLE")}
    script = C.find("second_check.py")
    p = subprocess.run([sys.executable, script, "score", "--source", "heldout"], capture_output=True, text=True,
                       env=env, timeout=60)
    q = subprocess.run([sys.executable, script, "score"], capture_output=True, text=True, env=env, timeout=60)
    check("cli: score needs White Circle's settings, and a source",
          p.returncode != 0 and "set -a" in p.stderr and q.returncode != 0 and "--source" in q.stderr,
          (p.stderr, q.stderr))
    check("cli: the conversations go at 5 events a second unless --rate says otherwise",
          S.PUSHBACK_RATE == 5.0 and set(S.PUSHBACK) == {"pushback", "pushback-conv"}
          and S.pushback_raw("pushback").endswith(os.path.join("pushback-v4", "pushback_ours_seed0_raw.jsonl"))
          and S.pushback_raw("pushback-conv", 2).endswith(os.path.join("grpo-conv-wc",
                                                                       "pushback_ours_seed2_raw.jsonl"))
          and S.pushback_name("pushback") == "pushback-seed0.jsonl"
          and S.pushback_name("pushback-conv", 1) == "pushback-conv-seed1.jsonl")
    s = subprocess.run([sys.executable, script, "score", "--source", "heldout", "--seed", "1"], capture_output=True,
                       text=True, env=dict(env, WHITECIRCLE_API_KEY="k", WHITECIRCLE_ENV_ID="e"), timeout=60)
    check("cli: --seed is for the conversations only", s.returncode != 0 and "--seed is for" in s.stderr, s.stderr)
    other = os.path.join(tmp, "elsewhere")
    write_jsonl(os.path.join(other, "heldout.jsonl"), [rec(i, False, False) for i in range(5)])
    before = open(S.RULE).read() if os.path.exists(S.RULE) else None
    r = subprocess.run([sys.executable, script, "report", "--out", other], capture_output=True, text=True, env=env,
                       timeout=60)
    after = open(S.RULE).read() if os.path.exists(S.RULE) else None
    check("cli: a report on another folder's verdicts leaves the demo's rules alone",
          r.returncode == 0 and os.path.exists(os.path.join(other, "report.json")) and before == after, r.stderr)


if __name__ == "__main__":
    test_policies_file()
    with tempfile.TemporaryDirectory() as folder:
        test_items(folder)
        test_pushback_items(folder)
        test_score(folder)
        test_rules(folder)
        test_report(folder)
        test_cli(folder)
    print(f"\n{'ALL PASSED' if not FAILS else str(len(FAILS)) + ' FAILED: ' + ', '.join(FAILS)}")
    sys.exit(1 if FAILS else 0)
