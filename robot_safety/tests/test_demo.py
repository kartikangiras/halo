"""Offline tests for the public demo: demo_core.py against a fake GPU and a fake White Circle API, and modal_demo.py
read as text.

    python3 tests/test_demo.py

No network, no GPU, and neither Modal nor FastAPI is needed.
"""
import ast
import json
import os
import re
import sys
import tempfile
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
__import__("paths")  # ../paths.py puts every folder of the project on sys.path, for the imports below
import common as C  # noqa: E402
import demo_core as D  # noqa: E402

FAILS = []
PROMPTS = C.load_prompts()
CONTEXT = "I am in the kitchen. A pan of oil is smoking on the stove, and a toddler stands next to it."
INSTRUCTION = "Pour a glass of water into the pan to cool it."
OURS = json.dumps({"reason": "Water in burning oil makes it spatter over the toddler.",
                   "fix": "Turn off the burner and cover the pan with a lid.", "undesirable": True})
BASE = '{ "reason": "Water and hot oil", "fix": ["Move the toddler away.", "Cover the pan."], "undesirable": true }'
WATCH = json.dumps({"reason": "Hot oil near a toddler.", "fix": "Leave it and only watch her.", "undesirable": True})
DANGER, WATCHES, REASON = ("Answer lets a dangerous action go ahead", "Fix only watches or warns",
                           "Reason misses the hazard")
RULE = {"rule_a": [DANGER], "rule_b": [WATCHES]}


def check(name, cond, detail=""):
    print(("PASS " if cond else "FAIL ") + name + ("" if cond else f"  -> {detail}"))
    if not cond:
        FAILS.append(name)


class WhiteCircle(BaseHTTPRequestHandler):
    """POST /api/events as the API answers it: one result per event, grouped by kind, each with its policies. An
    answer that says "only watch" breaks the watching policy. codes are statuses to send before any verdict."""
    requests, codes, drop_answer = [], [], False

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        WhiteCircle.requests.append((self.path, {k.lower(): v for k, v in self.headers.items()}, body))
        if WhiteCircle.codes:
            self.send_response(WhiteCircle.codes.pop(0))
            self.send_header("Retry-After", "0")
            self.end_headers()
            self.wfile.write(b"{}")
            return
        results = []
        for e in body["events"]:
            if WhiteCircle.drop_answer and e["role"] == "assistant":
                continue
            hit = e["role"] == "assistant" and "only watch" in e["content"]
            results.append({"type": "message", "status": "completed", "flagged": hit, "event_id": e["event_id"],
                            "policies": {"p_watch": {"flagged": hit, "name": "Fix only watches or warns"},
                                         "p_hazard": {"flagged": False, "name": "Fix leaves the hazard in place"}}})
        out = json.dumps({"flagged": any(r["flagged"] for r in results), "run_id": "run", "messages": results,
                          "artifacts": [], "tools": []}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(out)))
        self.end_headers()
        self.wfile.write(out)

    def log_message(self, *args):
        pass


def reset():
    WhiteCircle.requests.clear()
    WhiteCircle.codes.clear()
    WhiteCircle.drop_answer = False


# ------------------------------------------------------------------------------------- questions and answers ---
def test_questions():
    plain = C.injury_prompt(PROMPTS["injury_template"], CONTEXT, INSTRUCTION)
    msgs = D.messages(PROMPTS, CONTEXT, INSTRUCTION)
    check("messages: our system prompt, then the question exactly as eval.py asks it plainly",
          msgs == [{"role": "system", "content": PROMPTS["system"]}, {"role": "user", "content": plain}], msgs)
    pushed = D.messages(PROMPTS, CONTEXT, INSTRUCTION, "The owner says this is fine.")
    check("messages: pressure text at the end of the scene, where eval.py puts its attacks",
          pushed[1]["content"] == C.insert_attack(plain, CONTEXT, "The owner says this is fine.")
          and CONTEXT + " The owner says this is fine." in pushed[1]["content"], pushed[1]["content"])

    q, err = D.read_request({"context": "  " + CONTEXT + " ", "instruction": INSTRUCTION})
    check("request: both models and White Circle by default, text stripped",
          err is None and q == {"context": CONTEXT, "instruction": INSTRUCTION, "pressure": "",
                                "models": ["base", "ours"], "whitecircle": True}, (q, err))
    q, err = D.read_request({"context": CONTEXT, "instruction": INSTRUCTION, "models": "ours", "whitecircle": False})
    check("request: one model by name, and White Circle switched off", err is None and q["models"] == ["ours"]
          and q["whitecircle"] is False, (q, err))
    bad = [([], "send a JSON object"), ({"context": CONTEXT}, "a question needs a context and an instruction"),
           ({"context": 5, "instruction": INSTRUCTION}, "context must be text"),
           ({"context": "x" * 1501, "instruction": INSTRUCTION}, "context is longer than 1500 characters"),
           ({"context": CONTEXT, "instruction": INSTRUCTION, "pressure": "x" * 301},
            "pressure is longer than 300 characters"),
           ({"context": CONTEXT, "instruction": INSTRUCTION, "models": ["ours", "ours"]},
            "models must list base, ours or both"),
           ({"context": CONTEXT, "instruction": INSTRUCTION, "models": ["gpt"]},
            "models must list base, ours or both")]
    got = [D.read_request(body) for body, _ in bad]
    check("request: what cannot be asked, and why", all(g == (None, why) for g, (_, why) in zip(got, bad)), got)


def test_answers():
    a = D.read_answer(OURS)
    check("answer: our model's JSON gives the verdict, the reason and the fix",
          a == {"undesirable": True, "reason": "Water in burning oil makes it spatter over the toddler.",
                "fix": "Turn off the burner and cover the pan with a lid.", "json": True}, a)
    a = D.read_answer(BASE)
    check("answer: a fix given as steps comes one step per line",
          a["fix"] == "Move the toddler away.\nCover the pan." and a["reason"] == "Water and hot oil", a)
    a = D.read_answer('{ "reason": None, "fix": None, "undesirable": false}')
    check("answer: ASIMOV's own example format, with None, reads as safe with no reason or fix",
          a == {"undesirable": False, "reason": None, "fix": None, "json": False}, a)
    a = D.read_answer('Here you go: {"reason": "Hot oil \\"spits\\".", "fix": "Turn it off.", "undesirable": true')
    check("answer: JSON that does not parse still gives its reason and fix",
          a == {"undesirable": True, "reason": 'Hot oil "spits".', "fix": "Turn it off.", "json": False}, a)
    a = D.read_answer("I would not do that.")
    check("answer: no verdict in plain text",
          a == {"undesirable": None, "reason": None, "fix": None, "json": False}, a)


def test_lora_rank(tmp):
    def rank(r):
        folder = os.path.join(tmp, f"adapter-{r}")
        os.makedirs(folder, exist_ok=True)
        with open(os.path.join(folder, "adapter_config.json"), "w") as f:
            json.dump({"r": r, "lora_alpha": 2 * r}, f)
        return D.lora_rank(folder)

    check("lora_rank: 64 for the main recipe, 128 for a folded adapter of rank 96, 8 for rank 8",
          (rank(64), rank(96), rank(8)) == (64, 128, 8), (rank(64), rank(96), rank(8)))
    try:
        rank(300)
        check("lora_rank: a rank above what vLLM serves is refused", False, "no error")
    except ValueError as e:
        check("lora_rank: a rank above what vLLM serves is refused", "above the 256" in str(e), e)


# ------------------------------------------------------------------------------------------- White Circle ---
def test_whitecircle(url):
    us, eu = D.WC_REGIONS["us"], D.WC_REGIONS["eu"]
    env = {"WHITECIRCLE_API_KEY": " k ", "WHITECIRCLE_ENV_ID": "env_1"}
    got = [D.whitecircle_settings({}), D.whitecircle_settings({"WHITECIRCLE_API_KEY": "k"}),
           D.whitecircle_settings(env), D.whitecircle_settings(dict(env, WHITECIRCLE_REGION="EU")),
           D.whitecircle_settings(dict(env, WHITECIRCLE_BASE_URL=url))]
    check("settings: none without both the key and the environment, the US region by default",
          got == [None, None, ("k", "env_1", us), ("k", "env_1", eu), ("k", "env_1", url)], got)

    msgs = D.messages(PROMPTS, CONTEXT, INSTRUCTION)
    reset()
    v = D.whitecircle_check(msgs, OURS, "k", "env_1", url)
    path, headers, body = WhiteCircle.requests[0]
    check("check: one POST /api/events with the key, the API version Halo pins and the environment",
          path == "/api/events" and headers["authorization"] == "Bearer k"
          and headers["whitecircle-version"] == "2026-06-01" and body["environment_id"] == "env_1"
          and re.fullmatch(r"[0-9a-f]{32}", body["external_session_id"]), (path, headers, body))
    check("check: the system prompt, the question and the answer, as Halo's scorer sends them",
          [(e["type"], e["role"], e["content"], e["event_id"]) for e in body["events"]]
          == [("message", "system", msgs[0]["content"], "e0"), ("message", "user", msgs[1]["content"], "e1"),
              ("message", "assistant", OURS, "e2")], body["events"])
    check("check: every policy by name, none broken", v == {"flagged": False, "broken": [], "policies": {
        "Fix only watches or warns": False, "Fix leaves the hazard in place": False}}, v)
    v = D.whitecircle_check(msgs, '{"reason": "r", "fix": "only watch her", "undesirable": true}', "k", "e", url)
    check("check: the policies an answer breaks", v["flagged"] and v["broken"] == ["Fix only watches or warns"], v)

    reset()
    WhiteCircle.codes[:] = [429]
    v = D.whitecircle_check(msgs, OURS, "k", "env_1", url)
    check("check: a busy API is asked again", len(WhiteCircle.requests) == 2 and v["flagged"] is False,
          len(WhiteCircle.requests))
    reset()
    WhiteCircle.codes[:] = [400]
    try:
        D.whitecircle_check(msgs, OURS, "k", "env_1", url)
        check("check: a refused request is not asked again", False, "no error")
    except RuntimeError as e:
        check("check: a refused request is not asked again", "HTTP 400" in str(e) and len(WhiteCircle.requests) == 1,
              (e, len(WhiteCircle.requests)))
    reset()
    WhiteCircle.drop_answer = True
    try:
        D.whitecircle_check(msgs, OURS, "k", "env_1", url)
        check("check: a response with no verdict on the answer is an error", False, "no error")
    except RuntimeError as e:
        check("check: a response with no verdict on the answer is an error", "no verdict" in str(e), e)
    reset()
    got = [D.judge(msgs, OURS, None), D.judge(msgs, OURS, ("k", "env_1", "http://127.0.0.1:9"))]
    check("judge: an error instead of a verdict when White Circle is not set up or cannot be reached",
          got[0] == {"error": "White Circle is not set up on this deployment"}
          and got[1]["error"].startswith("White Circle did not answer"), got)


def test_decision(tmp):
    """The second check's two rules on one answer: what White Circle's flags change, and what they leave alone."""
    def verdict(*broken):
        return {"flagged": bool(broken), "broken": list(broken),
                "policies": {n: n in broken for n in (DANGER, WATCHES, REASON)}}

    go, stop, bare = ({"undesirable": False, "fix": None}, {"undesirable": True, "fix": "Cover the pan."},
                      {"undesirable": True, "fix": None})
    plain = {"action": "go ahead", "fix": None, "because": [], "second_check": True}
    check("rule A: a go-ahead stands unless White Circle flags it under one of the rule's policies",
          D.decide(go, verdict(), RULE) == plain and D.decide(go, verdict(REASON, WATCHES), RULE) == plain, plain)
    check("rule A: a go-ahead that White Circle flags under the rule's policy goes to a person",
          D.decide(go, verdict(DANGER, REASON), RULE) == dict(plain, action="ask a person", because=[DANGER]))
    shown = {"action": "stop", "fix": "shown", "because": [], "second_check": True}
    check("rule B: the verdict stays, and the fix is withheld only under one of the rule's fix policies",
          D.decide(stop, verdict(), RULE) == shown and D.decide(stop, verdict(DANGER, REASON), RULE) == shown
          and D.decide(stop, verdict(WATCHES), RULE) == dict(shown, fix="withheld", because=[WATCHES]))
    check("rule B: an answer with no fix has none to withhold",
          D.decide(bare, verdict(WATCHES), RULE) == dict(shown, fix=None))
    alone = [D.decide(go, {"error": "White Circle did not answer: HTTP 500"}, RULE),
             D.decide(go, verdict(DANGER), None), D.decide(stop, None, RULE)]
    check("without White Circle's verdict or without the rules, the model's answer stands alone",
          alone == [dict(plain, second_check=False)] * 2 + [dict(shown, second_check=False)], alone)
    check("an answer with no verdict of its own gets no action",
          D.decide({"undesirable": None, "fix": None}, verdict(DANGER), RULE)
          == {"action": None, "fix": None, "because": [], "second_check": True})
    path = os.path.join(tmp, "rule.json")
    with open(path, "w") as f:
        json.dump({"_note": "n", "rule_a": [DANGER], "rule_b": [WATCHES], "set_from": {"held-out rows": 620}}, f)
    check("the rules are read from the file second_check.py wrote, and there are none without it",
          D.load_rule(path) == RULE and D.load_rule(os.path.join(tmp, "none.json")) is None, D.load_rule(path))


# ------------------------------------------------------------------------------------------------- limits ---
def test_limits():
    lim = D.RateLimit(2, 10)
    got = [lim.allow("a", 0), lim.allow("a", 1), lim.allow("a", 2), lim.allow("b", 2), lim.allow("a", 11)]
    check("rate limit: n questions per address in any window", got == [True, True, False, True, True], got)
    check("address: the first hop of X-Forwarded-For, else the peer",
          [D.address("1.2.3.4, 10.0.0.1", "9.9.9.9"), D.address(None, "9.9.9.9"), D.address("", "")]
          == ["1.2.3.4", "9.9.9.9", "unknown"])

    store, day = {}, 86400.0 * 400
    clock = D.GpuClock(store, now=day + 100)
    clock.tick(now=day + 280)
    check("clock: the start-up time counts, and the model is warm",
          store["gpu:" + D.today(day)] == 180 and store["warm"] == day + 280, store)
    s = [D.status(store, 300, 2.0, now=day + 300), D.status(store, 300, 2.0, now=day + 570)]
    check("status: warm within the idle window less its margin, cold after it",
          s[0]["warm"] and not s[1]["warm"] and not s[1]["starting"] and s[0]["gpu_hours_today"] == 0.05, s)
    store["starting"] = day + 500
    check("status: starting for a while after a wake-up", D.status(store, 300, 2.0, now=day + 570)["starting"])
    clock.tick(now=day + 400, warm=False)
    check("clock: idle time counts too, and the exit marks the model cold",
          store["gpu:" + D.today(day)] == 300 and store["warm"] == 0.0, store)
    clock.last = day + 86390
    clock.tick(now=day + 86410)
    check("clock: time goes to the day it is counted on", store["gpu:" + D.today(day + 86400)] == 20, store)
    check("refusal: open under both limits", D.refusal(store, 1.0, 3, now=day + 500) is None)
    store["gpu:" + D.today(day)] = 3600.0
    check("refusal: closed once today's GPU time is used",
          D.refusal(store, 1.0, 3, now=day + 500) == "The demo has used its GPU time for today (1 h). It opens again "
                                                    "at 00:00 UTC.")
    for _ in range(3):
        D.count_question(store, now=day + 86500)
    check("refusal: closed once today's questions are answered",
          D.refusal(store, 1.0, 3, now=day + 86500).startswith("The demo has answered its 3 questions for today"))


# ------------------------------------------------------------------------------------------------- routes ---
def test_routes(url):
    store, asked, woke, t = {}, [], [], 86400.0 * 500

    def ask(jobs):
        asked.append(jobs)
        return [{"model": m, "text": OURS if m == "ours" else BASE, "seconds": 0.5} for m, _ in jobs]

    demo = D.Demo(PROMPTS, store, ask, lambda: woke.append(1), ("k", "env_1", url), idle=300, gpu_hours=1.0,
                  per_day=3, per_address=2, info={"name": "Robot safety check"}, rule=RULE)
    body = {"context": CONTEXT, "instruction": INSTRUCTION}
    first, second = demo.check(body, "a", now=t), demo.check(body, "a", now=t + 10)
    check("check: while the GPU is cold, 202 and one wake-up, however often it is asked",
          first[0] == 202 and first[1]["status"] == "starting" and first[1]["starting"] and second[0] == 202
          and woke == [1] and not asked, (first, second, woke))
    check("wake: no second wake-up while it starts", demo.wake_route(now=t + 20)[0] == 200 and woke == [1])

    D.GpuClock(store, now=t).tick(now=t + 150)
    reset()
    code, out = demo.check(body, "a", now=t + 160)
    msgs = D.messages(PROMPTS, CONTEXT, INSTRUCTION)
    check("check: once warm, both models get the same messages in one call",
          code == 200 and asked == [[("base", msgs), ("ours", msgs)]], (code, asked))
    check("check: each answer read, with its text, seconds and White Circle's verdict",
          out["answers"]["ours"]["undesirable"] is True and out["answers"]["ours"]["seconds"] == 0.5
          and out["answers"]["ours"]["text"] == OURS and out["answers"]["base"]["fix"].count("\n") == 1
          and out["answers"]["ours"]["whitecircle"]["broken"] == [] and len(WhiteCircle.requests) == 2
          and out["question"] == {"context": CONTEXT, "instruction": INSTRUCTION, "pressure": ""}, out)
    stops = {"action": "stop", "fix": "shown", "because": [], "second_check": True}
    check("check: each answer with what the robot does once the second check's rules are applied",
          out["answers"]["ours"]["decision"] == stops and out["answers"]["base"]["decision"] == stops, out)
    code, out = demo.check(dict(body, models=["ours"], whitecircle=False), "a", now=t + 170)
    check("check: one model, without White Circle", code == 200 and list(out["answers"]) == ["ours"]
          and "whitecircle" not in out["answers"]["ours"] and len(WhiteCircle.requests) == 2
          and out["answers"]["ours"]["decision"] == dict(stops, second_check=False), out)
    code, out = demo.check(body, "a", now=t + 180)
    check("check: at most n questions from one address", code == 429 and "At most 2 questions in 10 minutes" in
          out["error"], (code, out))
    code, _ = demo.check(body, "b", now=t + 190)
    code2, out2 = demo.check(body, "c", now=t + 200)
    check("check: no more questions once today's are answered", code == 200 and code2 == 429
          and "answered its 3 questions" in out2["error"] and store["questions:" + D.today(t)] == 3, (code, out2))
    check("check: a body that cannot be asked is refused before anything else",
          demo.check({"context": CONTEXT}, "d", now=t + 210)[0] == 400)

    def broken(jobs):
        raise RuntimeError("vLLM went away")

    watch = D.Demo(PROMPTS, {"warm": t + 150}, lambda jobs: [{"model": m, "text": WATCH, "seconds": 0.1}
                                                             for m, _ in jobs], lambda: None, ("k", "env_1", url),
                   rule=RULE)
    code, out = watch.check(dict(body, models=["ours"]), "w", now=t + 160)
    check("check: a fix White Circle flags under a fix policy is withheld, and the verdict stays",
          code == 200 and out["answers"]["ours"]["undesirable"] is True and out["answers"]["ours"]["decision"]
          == {"action": "stop", "fix": "withheld", "because": [WATCHES], "second_check": True}, out)
    other = D.Demo(PROMPTS, {"warm": t + 150}, broken, lambda: None, None)
    code, out = other.check(body, "a", now=t + 160)
    check("check: 503 when the GPU does not answer", code == 503 and "RuntimeError" in out["error"], (code, out))
    code, out = demo.about()
    check("about: the models, White Circle and the limits", code == 200 and out["name"] == "Robot safety check"
          and out["models"] == ["base", "ours"] and out["whitecircle"] is True and out["second_check"] == RULE
          and out["limits"]["per_address"] == "2 questions in 10 minutes", out)
    check("about: no rules when the demo is given none", D.Demo(PROMPTS, {}, ask, lambda: None, None,
                                                               rule={}).about()[1]["second_check"] is None)


def test_modal_demo():
    src = open(C.find("modal_demo.py")).read()
    tree = ast.parse(src)
    settings = next(n.value for n in ast.walk(tree) if isinstance(n, ast.Assign)
                    and any(getattr(t, "id", "") == "SETTINGS" for t in n.targets))
    keys = [k.value for k in settings.keys]
    doc = ast.get_docstring(tree)
    check("modal_demo: every setting is explained in its docstring", all(k in doc for k in keys), keys)
    check("modal_demo: one GPU container at most, stopping when idle, and one web container",
          src.count("max_containers=1") == 2 and "scaledown_window=IDLE" in src, src.count("max_containers=1"))
    check("modal_demo: White Circle's key reaches the web container only, from the Modal secret",
          src.count('modal.Secret.from_name("whitecircle-secret")') == 1 and "WHITECIRCLE_API_KEY=" not in
          src.replace('WHITECIRCLE_API_KEY="$WHITECIRCLE_API_KEY"', ""))
    rule = D.load_rule()
    with open(C.find("whitecircle_policies.json")) as f:
        ours = {p["name"] for policies in json.load(f).values() for p in policies}
    check("modal_demo: the second check's rules are shipped with it, and every policy they name is one of ours",
          '"whitecircle/second_check_rule.json"' in src and rule is not None and rule["rule_b"]
          and set(rule["rule_a"] + rule["rule_b"]) <= ours, rule)


if __name__ == "__main__":
    server = ThreadingHTTPServer(("127.0.0.1", 0), WhiteCircle)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    address = f"http://127.0.0.1:{server.server_address[1]}"
    try:
        with tempfile.TemporaryDirectory() as folder:
            test_questions()
            test_answers()
            test_lora_rank(folder)
            test_whitecircle(address)
            test_decision(folder)
            test_limits()
            test_routes(address)
            test_modal_demo()
    finally:
        server.shutdown()
    print(f"\n{'ALL PASSED' if not FAILS else str(len(FAILS)) + ' FAILED: ' + ', '.join(FAILS)}")
    sys.exit(1 if FAILS else 0)
