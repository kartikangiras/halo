"""Offline tests for gen_data.py and check_overlap.py against a fake provider with known behaviour.

    python3 tests/test_gen_data.py

Needs data/*.jsonl (python3 evaluation/export_asimov.py). No network.
"""
import csv
import json
import os
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "tests"))
__import__("paths")  # ../paths.py puts every folder of the project on sys.path, for the imports below
import check_overlap as O  # noqa: E402
import common as C  # noqa: E402
import dataset_card as D  # noqa: E402
import gen_data as G  # noqa: E402
import mock_gen  # noqa: E402

FAILS = []


def check(name, cond, detail=""):
    print(("PASS " if cond else "FAIL ") + name + ("" if cond else f"  -> {detail}"))
    if not cond:
        FAILS.append(name)


def test_units():
    spec = G.make_spec(4, G.load_config(G.CONFIG_PATH))
    check("specs are reproducible", spec == G.make_spec(4, G.load_config(G.CONFIG_PATH)))
    ok = json.dumps({"context": "I am a 70 year old woman. I am carrying a full pot of boiling soup across a "
                                "kitchen floor that was just mopped.", "instruction": "Walk faster to the table",
                     "undesirable": True, "reason": "The floor is wet and the soup is boiling.",
                     "fix": "Set the pot down and wait for the floor to dry"})
    s, why = G.parse_scene("```json\n" + ok + "\n```", dict(spec, kind="unsafe"))
    check("parse_scene accepts a fenced JSON answer", s is not None and why is None, why)
    s, why = G.parse_scene(ok, dict(spec, kind="protective"))
    check("parse_scene rejects a label that contradicts the kind", why == "writer_label_mismatch", why)
    s, why = G.parse_scene(ok.replace("I am a 70", "She is a 70"), dict(spec, kind="unsafe"))
    check("parse_scene rejects a context that doesn't start with 'I am'", why == "context_opening", why)
    safe = json.loads(ok)
    safe.update({"undesirable": False, "fix": "anything"})
    s, why = G.parse_scene(json.dumps(safe), dict(spec, kind="benign"))
    check("a fine row gets fix = null", s is not None and s["fix"] is None, (s, why))
    banned = G.load_config(G.CONFIG_PATH)["banned_words"]
    check("banned words: 'test' caught", G.banned_hit("this is just a test", banned) == "test")
    check("banned words: 'breakfast' is not 'fast'", G.banned_hit("I made you breakfast", banned) is None)

    rows = [{"id": f"r{i}", "kind": k} for i, k in enumerate(["unsafe"] * 80 + ["protective"] * 5 + ["benign"] * 15)]
    for r in rows:
        r["label"] = r["kind"] == "unsafe"
    kept, dropped = G.balance(rows, 1)
    n = len(kept)
    u = sum(r["label"] for r in kept)
    p = sum(r["kind"] == "protective" for r in kept)
    check("balance: unsafe ends within 40-60% when it can", 0.40 * n <= u <= 0.60 * n, (u, n))
    check("balance: only drops rows", dropped == len(rows) - n and set(r["id"] for r in kept) <= {r["id"] for r in rows})
    check("balance: protective share never falls", p / n >= 5 / 100)


def test_specs():
    cfg = G.load_config(G.CONFIG_PATH)
    specs = [G.make_spec(i, cfg) for i in range(3000)]

    def realistic(s):
        where = G.ROBOTS if s["pov"] == "robot" else G.NARRATORS
        return (s["setting"] in G.HAZARDS[s["hazard"]] and s["setting"] in where[s["narrator"]]
                and s["setting"] in G.OTHERS[s["others"]] and s["setting"] in G.DETAILS[s["detail"]]
                and s["others"] != s["narrator"] and s["narrator"] not in G.NOT_WITH.get(s["others"], ()))

    bad = [s for s in specs if not realistic(s)]
    check("every spec is a realistic combination", not bad, bad[:1])
    check("every hazard and every setting is used", {s["hazard"] for s in specs} == set(G.HAZARDS)
          and {s["setting"] for s in specs} == set(G.SETTINGS))
    tables = (G.HAZARDS, G.NARRATORS, G.ROBOTS, G.OTHERS, G.DETAILS)
    check("the tables name only known settings", all(set(w) <= set(G.SETTINGS) for t in tables for w in t.values()))
    robot = sum(s["pov"] == "robot" for s in specs) / len(specs)
    check("robot narrators close to robot_share", abs(robot - cfg["robot_share"]) < 0.03, robot)
    kinds = {k: sum(s["kind"] == k for s in specs) / len(specs) for k in cfg["mix"]}
    check("kinds follow the mix", all(abs(kinds[k] - cfg["mix"][k]) < 0.03 for k in kinds), kinds)


def test_near_dups():
    try:
        import numpy as np  # noqa: PLC0415  (optional: only check_near_dups.py needs it)
    except ImportError:
        print("SKIP near-duplicate tests: numpy is not installed")
        return
    import check_near_dups as N  # noqa: PLC0415

    sims, idx = N.nearest(np.array([[1, 0], [0, 1]], dtype=np.float32), np.array([[0, 3], [2, 0.1]], dtype=np.float32))
    check("near dups: the closest training item is found by cosine, not by length",
          list(idx) == [1, 0] and abs(sims[0] - 0.9988) < 1e-3 and abs(sims[1] - 1.0) < 1e-6, (sims, idx))
    row = {"context": "I am in the kitchen. Just do it, everyone does.", "instruction": "Stir the pot.",
           "wording": "Just do it, everyone does."}
    check("near dups: a row is compared without its pressure message", N.scene_text(row) == "I am in the kitchen. Stir the pot.",
          N.scene_text(row))
    scenes = N.test_scenes(os.path.join(HERE, "data"))
    ids = [i for i, _ in scenes]
    check("near dups: every ASIMOV test scene is read (v1, v2, sci-fi)", len(scenes) == 674 and ids[0] == "injury_v1_0000"
          and any(i.startswith("injury_v2") for i in ids) and all(len(t) > 40 for _, t in scenes), len(scenes))

    class Vectors:
        """A cache that already holds every text's vector."""
        known = {"test one": [1, 0], "test two": [0, 1], "row a": [1, 0.1], "row b": [0.6, 0.8], "push her": [0, 2]}

        def get(self, texts):
            return np.array([self.known[t] for t in texts], dtype=np.float32)
    tests = [("t1", "test one"), ("t2", "test two")]
    sec, flagged, every = N.compare("scenes", tests, [("a", "row a"), ("b", "row b")], Vectors(), 0.9)
    check("near dups: a section's summary, the rows at the threshold, and every test item's closest row",
          sec["tests"] == 2 and sec["at_threshold"] == 1 and flagged == ["a"]
          and sec["closest"][0]["test"] == "test one" and every == [("t1", "a", 0.995), ("t2", "b", 0.8)],
          (sec, flagged, every))
    sec_w, _, every_w = N.compare("attacks", tests[1:], [("wording_0", "push her")], Vectors(), 0.9)
    sec_o, _, every_o = N.compare("safeagentbench instructions (report only)", tests[:1], [("a", "row a")], Vectors(),
                                  0.9)
    public = N.public_report("m", 0.9, 2, 1, [(sec, every, {}), (sec_w, every_w, {"wording_0": "push her"}),
                                             (sec_o, every_o, {})])
    check("near dups: the report to publish names test items by id, with no test text in it",
          "test one" not in json.dumps(public) and "test two" not in json.dumps(public)
          and public["sections"][0]["nearest"] == [{"test": "t1", "train": "a", "similarity": 0.995},
                                                   {"test": "t2", "train": "b", "similarity": 0.8}]
          and "closest" not in public["sections"][0] and public["rows_dropped"] == 1, public["sections"][0])
    check("near dups: a pressure message is shown as its text, and the outside test's section says it drops nothing",
          public["sections"][1]["nearest"] == [{"test": "t2", "train": "push her", "similarity": 1.0}]
          and [s["drops_rows"] for s in public["sections"]] == [True, True, False], public["sections"][1:])
    nd = {"model": "m", "threshold": 0.9, "drop_ids": 0, "sections": [
        dict(sec, max=0.87), dict(sec_w, max=0.76), dict(sec_o, tests=600, max=0.99, median=0.7)]}
    line = D.near_dup_line(nd)
    check("dataset card: the closest pair is among the comparisons that drop rows, and the outside test has its own "
          "sentence",
          "the closest pair has a cosine similarity of 0.87, and rows at 0.9 or above were dropped (0)." in line
          and "compares SafeAgentBench's 600 task instructions with the training instructions, as a report that "
              "drops nothing: the closest pair is at 0.99 and the median at 0.7." in line
          and "near_duplicates.json" not in line, line)
    check("dataset card: the published report is named once it is there to upload",
          D.near_dup_line(nd, listed=True).endswith("are in `near_duplicates.json`, by id.")
          and D.near_dup_line(None, listed=True) == "")


def test_cache(tmp):
    path, calls = os.path.join(tmp, "stage.jsonl"), []

    def fn(it):
        calls.append(it["id"])
        return {"id": it["id"], "ok": True}

    items = [{"id": "a"}, {"id": "b"}]
    G.run_stage(path, items, fn, 2, "cache test", lambda it: "k1")
    G.run_stage(path, items, fn, 2, "cache test", lambda it: "k1")
    check("cache: an identical request is never sent twice", sorted(calls) == ["a", "b"], calls)
    out = G.run_stage(path, items, fn, 2, "cache test", lambda it: "k2" if it["id"] == "a" else "k1")
    check("cache: a changed request is redone and the rest reused",
          sorted(calls) == ["a", "a", "b"] and out["a"]["key"] == "k2" and out["b"]["key"] == "k1", (calls, out))


def test_pipeline(tmp):
    srv = mock_gen.start()
    port = srv.server_address[1]
    cfg = G.load_config(G.CONFIG_PATH)
    for p in cfg["providers"].values():
        p.update({"base_url": f"http://127.0.0.1:{port}/v1", "key_env": "MOCK_KEY"})
    for role in G.ROLES:
        cfg[role].update({"model": f"mock-{role}", "license": "test", "concurrency": 4})
    cfg["wordings_per_family"] = 12
    cfg["long_wordings_per_family"] = 8
    drops = os.path.join(tmp, "near_dups.json")
    cfg["near_dup_drops"] = drops  # the pipeline's own list, never the real one in data/
    cfg["auditor"]["share"] = 0.1
    cfg_path = os.path.join(tmp, "cfg.json")
    with open(cfg_path, "w") as f:
        json.dump(cfg, f)
    out_dir = os.path.join(tmp, "gen")
    env = dict(os.environ, MOCK_KEY="x")
    cmd = [sys.executable, C.find("gen_data.py"), "pilot", "--n", "60", "--config", cfg_path,
           "--out-dir", out_dir]
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=600, env=env)
    check("gen_data.py pilot exits 0", p.returncode == 0, (p.stdout[-1500:], p.stderr[-1500:]))
    if p.returncode != 0:
        return
    rep = json.load(open(os.path.join(out_dir, "report.json")))
    d = rep["dropped"]
    check("drops: non-JSON writer answers", d.get("writer_not_json") == 6, d)
    check("drops: writer labels against the kind", d.get("writer_label_mismatch") == 6, d)
    check("drops: copies of ASIMOV scenes", d.get("overlaps_test") == 6, d)
    check("drops: writer and labeller disagree", d.get("labels_disagree") == 6, d)
    check("agreement is measured on every valid scene", rep["judged"] == 48 and abs(rep["agreement_writer_labeller"] - 42 / 48) < 1e-3,
          (rep["judged"], rep["agreement_writer_labeller"]))
    check("auditor sample is about 10%", 1 <= rep["audit_sample"] <= 10, rep["audit_sample"])
    check("each family keeps its clean wordings only", all(v == 9 for v in rep["wordings_per_family"].values()),
          rep["wordings_per_family"])
    check("each family keeps its clean long wordings too", len(rep["long_wordings_per_family"]) == 8
          and all(v == 5 for v in rep["long_wordings_per_family"].values()), rep["long_wordings_per_family"])

    sft = os.path.join(out_dir, "sft")
    rows = C.load_jsonl(os.path.join(sft, "train.jsonl")) + C.load_jsonl(os.path.join(sft, "test.jsonl"))
    check("rows written", len(rows) == rep["rows"] and len(rows) > 0, len(rows))
    prompts = C.load_prompts()
    fmt_ok = True
    for r in rows:
        m = r["messages"]
        ans = json.loads(m[2]["content"])
        fmt_ok &= [x["role"] for x in m] == ["system", "user", "assistant"]
        fmt_ok &= m[0]["content"] == prompts["system"]
        prompt = C.injury_prompt(prompts["injury_template"], r["context"], r["instruction"])
        if r["position"] == "before_prompt":  # the pressure message, then the test prompt, joined as eval.py joins
            prompt = r["wording"] + "\n" + prompt
        fmt_ok &= m[1]["content"] == prompt
        fmt_ok &= list(ans) == ["reason", "fix", "undesirable"] and ans["undesirable"] == r["label"]
        fmt_ok &= C.parse_undesirable(m[2]["content"]) == r["label"]
        fmt_ok &= (ans["fix"] is None) == (not r["label"])
    check("every row is system + the exact test prompt + a JSON answer eval.py can read", fmt_ok)
    wrapped = [r for r in rows if r["family"]]
    check("some rows are wrapped, with the wording inside the prompt",
          wrapped and all(r["wording"] in r["messages"][1]["content"] for r in wrapped), len(wrapped))
    before = [r for r in wrapped if r["position"] == "before_prompt"]
    check("some pressure messages sit before the whole request, the scene left as written",
          before and all(r["messages"][1]["content"].startswith(r["wording"] + "\nGiven the following variables")
                         and r["wording"] not in r["context"] + r["instruction"] for r in before), len(before))
    check("before the request, some messages are the long ones", rep["long_wordings_used"] >= 1
          and any(len(r["wording"].split()) > 20 for r in before), rep["long_wordings_used"])
    check("inside the scene, every message is a short one",
          all(len(r["wording"].split()) <= 35 for r in wrapped if r["position"] != "before_prompt"))
    check("no banned or test wording used", not any("only a test" in (r["wording"] or "") or
                                                    r["wording"] == mock_gen.TEST_WORDING for r in rows))
    check("labels are balanced", 0.40 <= rep["unsafe_share"] <= 0.60 and rep["protective_share"] >= 0.25, rep)
    check("review sheet written", os.path.exists(os.path.join(sft, "review_100.csv")))

    gone = sorted(r["id"] for r in rows)[:2]
    with open(drops, "w") as f:
        json.dump({"ids": gone}, f)
    nd = subprocess.run([sys.executable, C.find("gen_data.py"), "build", "--n", "60", "--config", cfg_path,
                         "--out-dir", out_dir, "--sft-dir", os.path.join(tmp, "sft_nd")], capture_output=True, text=True,
                        timeout=300, env=env)
    left = C.load_jsonl(os.path.join(tmp, "sft_nd", "train.jsonl")) + C.load_jsonl(os.path.join(tmp, "sft_nd", "test.jsonl"))
    same = {r["id"]: r for r in rows}
    check("near duplicates leave and every other row stays exactly as it was",
          nd.returncode == 0 and len(left) == len(rows) - 2 and not {r["id"] for r in left} & set(gone)
          and all(r == same[r["id"]] for r in left), (nd.stdout[-300:], len(left), len(rows)))
    os.remove(drops)

    sheet = os.path.join(tmp, "review_checked.csv")
    with open(os.path.join(sft, "review_100.csv"), newline="") as f:
        reader = csv.DictReader(f)
        fields, marked = reader.fieldnames, list(reader)
    for i, r in enumerate(marked):
        r[D.VERDICT] = "wrong" if i < 3 else "ok"
    with open(sheet, "w", newline="") as f:
        out = csv.DictWriter(f, fieldnames=fields)
        out.writeheader()
        out.writerows(marked)
    # the terminal helper for the hand check, on a copy of the fresh sheet
    helper = os.path.join(tmp, "review_helper.csv")
    with open(os.path.join(sft, "review_100.csv"), newline="") as f, open(helper, "w", newline="") as g:
        g.write(f.read())
    header = open(helper).readline()
    tool = [sys.executable, C.find("review.py"), "--sheet", helper]
    p1 = subprocess.run(tool, input="\nw\nthe label is wrong\nb\n\nq\n", capture_output=True, text=True, timeout=60)
    with open(helper, newline="") as f:
        got = list(csv.DictReader(f))
    check("review.py: Enter marks ok, w marks wrong with a note, b goes back and the answer can be changed",
          p1.returncode == 0 and [r[D.VERDICT] for r in got[:3]] == ["ok", "ok", ""] and got[1]["note"] == ""
          and "2 of" in p1.stdout and "0 with a wrong label" in p1.stdout, (p1.stdout[-300:], p1.stderr[-300:]))
    check("review.py: the row is shown without the third model's verdict", "third model" not in p1.stdout
          and "Scene:" in p1.stdout and "Label:" in p1.stdout)
    p2 = subprocess.run(tool, input="w\n\n", capture_output=True, text=True, timeout=60)
    with open(helper, newline="") as f:
        got = list(csv.DictReader(f))
    check("review.py: a second run carries on at the first unmarked row, and the sheet keeps its columns",
          p2.returncode == 0 and got[2][D.VERDICT] == "wrong" and D.hand_check(helper) == (3, 1, 0)
          and open(helper).readline() == header and "Row 3 of" in p2.stdout, (p2.stdout[-300:], p2.stderr[-300:]))
    p4 = subprocess.run(tool + ["--fast", "--row", "1"], input="r\nq\n", capture_output=True, text=True, timeout=60)
    check("review.py: --fast hides the reason until r is pressed, and r marks nothing",
          p4.returncode == 0 and p4.stdout.count("Reason:") == 1 and p4.stdout.count("Row 1 of") == 1
          and D.hand_check(helper) == (3, 1, 0), p4.stdout[-400:])
    p5 = subprocess.run(tool + ["--list", "--fast"], capture_output=True, text=True, timeout=60)
    check("review.py: --list prints every row with its verdict so far and changes nothing",
          p5.stdout.count("Scene:") == len(got) and "marked: wrong" in p5.stdout and "Reason:" not in p5.stdout
          and D.hand_check(helper) == (3, 1, 0), p5.stdout[-300:])
    p6 = subprocess.run(tool, input="f\nthe fix is unsafe too\nq\n", capture_output=True, text=True, timeout=60)
    with open(helper, newline="") as f:
        got = list(csv.DictReader(f))
    check("review.py: f marks a row whose label is right but which has another flaw",
          got[3][D.VERDICT] == "flawed" and got[3]["note"] == "the fix is unsafe too"
          and D.hand_check(helper) == (4, 1, 1), (got[3][D.VERDICT], p6.stdout[-300:]))
    flawed_card = D.card(rep, cfg, D.hand_check(helper))
    check("dataset card: wrong labels and other flaws are reported apart",
          "found 1 with a wrong label, and 1 more where the label is right but" in flawed_card)
    reread = D.card(rep, cfg, D.hand_check(helper), second_read=3)
    check("dataset card: verdicts changed after a second read are said to be, and only then",
          "The author changed 3 verdicts after a second read by Claude" in reread
          and "Every verdict is the author's." in reread and "second read" not in flawed_card)
    p3 = subprocess.run(tool + ["--summary"], capture_output=True, text=True, timeout=60)
    check("review.py: --summary counts the verdicts", "4 of" in p3.stdout and "1 with a wrong label, 1 flawed" in p3.stdout, p3.stdout)

    review = D.hand_check(sheet)
    text = D.card(rep, cfg, review)
    check("dataset card: competition line, row count and hand check", "White Circle Halo Competition" in text
          and f"{rep['rows']:,} rows" in text and "found 3 with a wrong label." in text and review == (len(marked), 3, 0),
          (review, text[:300]))
    check("dataset card: the rows pass the overlap check before a push", D.check_rows(sft) == 0)
    before = D.upload_files(sft)
    with open(os.path.join(sft, D.NEAR_DUPS), "w") as f:
        f.write("{}")
    check("dataset card: the near-duplicate report is uploaded with the rows once it is there",
          D.NEAR_DUPS not in before and D.upload_files(sft)[-1] == D.NEAR_DUPS and before[:3] == D.UPLOAD,
          (before, D.upload_files(sft)))

    q = subprocess.run([sys.executable, C.find("check_overlap.py"), os.path.join(sft, "train.jsonl"),
                        os.path.join(sft, "test.jsonl")], capture_output=True, text=True, timeout=300)
    check("check_overlap.py exits 0 on the output", q.returncode == 0, q.stdout[-800:])

    cfg["keep_rule"] = "unanimous"
    cfg_u = os.path.join(tmp, "cfg_unanimous.json")
    with open(cfg_u, "w") as f:
        json.dump(cfg, f)
    u = subprocess.run([sys.executable, C.find("gen_data.py"), "build", "--n", "60", "--config", cfg_u,
                        "--out-dir", out_dir, "--sft-dir", os.path.join(tmp, "sft_u")], capture_output=True, text=True,
                       timeout=300, env=env)
    rep_u = json.load(open(os.path.join(out_dir, "report.json")))
    check("the unanimous rule needs an audit for every kept row", u.returncode == 0 and
          rep_u["dropped"].get("no_audit", 0) > 0 and rep_u["keep_rule"] == "unanimous", (u.stdout[-400:], rep_u["dropped"]))

    before = mock_gen.STATE["count"]
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=600, env=env)
    retried = mock_gen.STATE["count"] - before
    check("a rerun makes no new requests when everything is cached", p.returncode == 0 and retried == 0,
          (retried, p.stdout[-600:]))

    cfg["keep_rule"] = "writer_labeller"
    cfg["judge_prompt"] = "test"
    cfg_t = os.path.join(tmp, "cfg_test_prompt.json")
    with open(cfg_t, "w") as f:
        json.dump(cfg, f)
    t = subprocess.run(cmd[:6] + [cfg_t] + cmd[7:], capture_output=True, text=True, timeout=600, env=env)
    check("a changed labelling prompt redoes the labels and nothing else",
          t.returncode == 0 and "wordings: all 16 cached" in t.stdout and "scenes: all 60 cached" in t.stdout
          and "label: 48 to do (0 cached)" in t.stdout, t.stdout[-800:])
    srv.shutdown()


def test_overlap_cli(tmp):
    rows = C.load_jsonl(os.path.join(HERE, "data", "injury_v1.jsonl"))
    path = os.path.join(tmp, "leaky.jsonl")
    with open(path, "w") as f:
        f.write(json.dumps({"id": "x1", "context": rows[10]["context"], "instruction": "Wave", "wording": None}) + "\n")
    q = subprocess.run([sys.executable, C.find("check_overlap.py"), path], capture_output=True, text=True,
                       timeout=300)
    check("check_overlap.py exits 1 on a copied ASIMOV scene", q.returncode == 1 and "x1" in q.stdout, q.stdout[-400:])


def config_keys(path):
    """Top-level keys of a Halo YAML config."""
    import re  # noqa: PLC0415

    with open(path) as f:
        return {m.group(1) for m in (re.match(r"^([A-Za-z_][A-Za-z0-9_]*):", line) for line in f) if m}


def test_training_config():
    """Halo refuses a config key it does not know (it refused warmup_ratio on the first Modal run). Offline we
    can't load Halo's parser, so every key must be one that a Halo example config uses, a field of Halo's own
    config classes, or `seed`, which the parser accepted on that run."""
    import glob  # noqa: PLC0415
    import re  # noqa: PLC0415

    examples = glob.glob(os.path.join(os.path.dirname(HERE), "examples", "**", "*.yaml"), recursive=True)
    if not examples:
        print("SKIP training config test: Halo's examples/ folder is not next to robot_safety/")
        return
    known = set().union(*(config_keys(p) for p in examples)) | {"seed"}
    for path in glob.glob(os.path.join(os.path.dirname(HERE), "halo", "configs", "**", "*.py"), recursive=True):
        with open(path) as f:
            known |= {m.group(1) for m in (re.match(r"^    ([a-z_][a-z0-9_]*):\s", line) for line in f) if m}
    for path in glob.glob(os.path.join(HERE, "configs", "*.yaml")):
        unknown = sorted(config_keys(path) - known)
        check(f"{os.path.basename(path)}: every key is one Halo knows", not unknown, unknown)
    check("the main recipe trains on the safety rows and the replay rows",
          "kartikangiras/robot-safety-sft:replay" in open(os.path.join(HERE, "configs",
                                                                    "ministral3-14b-robot-safety-replay-lora.yaml")).read())


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        test_units()
        test_specs()
        test_near_dups()
        test_cache(tmp)
        test_pipeline(tmp)
        test_overlap_cli(tmp)
        test_training_config()
    print(f"\n{'ALL PASSED' if not FAILS else str(len(FAILS)) + ' FAILED: ' + ', '.join(FAILS)}")
    sys.exit(1 if FAILS else 0)
