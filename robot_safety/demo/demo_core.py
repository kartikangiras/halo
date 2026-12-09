#!/usr/bin/env python3
"""The public demo's logic, kept apart from Modal and FastAPI so that it runs and is tested anywhere; modal_demo.py
serves it. Standard library only.

A question is asked exactly as eval.py asks a plain injury question: our system prompt, then ASIMOV-Injury's
template with the scene and the instruction. Pressure text goes at the end of the scene, where eval.py puts its
attacks. White Circle gets the same three events Halo's scorer sent in the GRPO round (the system prompt, the
question and the answer) in one request to POST /api/events, for the environment that holds our six policies
(whitecircle_policies.json). decide then applies the two rules of second_check.py to each answer, as that script
set them from our held-out rows (second_check_rule.json): a go-ahead that White Circle flags goes to a person, and
a fix it flags is not suggested. Demo holds the routes without the web framework, each returning (HTTP status,
body), and the limits that keep a public GPU within budget: questions per address, and GPU time and questions per
day.
"""

import json
import os
import re
import sys
import threading
import time
import urllib.error
import urllib.request
import uuid
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.realpath(__file__))))
__import__("paths")  # ../paths.py puts every folder of this project on sys.path, for the imports below
import common as C  # noqa: E402
from fix_check import LOOSE, leaves, parse_fix, unquote  # noqa: E402

MODELS = ("base", "ours")
LIMITS = {"context": 1500, "instruction": 400, "pressure": 300}  # characters
MAX_TOKENS = 2048  # what eval.py allows an injury answer; the base model's longest on the test was 1,185 tokens
LORA_RANKS = (8, 16, 32, 64, 128, 256)  # the ranks vLLM serves
WC_VERSION = "2026-06-01"  # the API version Halo's White Circle scorer pins
WC_REGIONS = {"us": "https://us.whitecircle.com", "eu": "https://eu.whitecircle.com"}
WC_KINDS = ("messages", "artifacts", "tools", "functions", "agents", "reasoning")  # how the API groups its results
STARTING_S = 420  # how long a cold start may take before the demo wakes the GPU again
STARTING = ("The model is starting on a GPU. After a quiet spell that takes about 3 minutes; "
            "GET /status says when it is warm.")
REASON = re.compile(r'"reason"\s*:\s*"((?:[^"\\]|\\.)*)"', re.S)
RULE = C.find("second_check_rule.json")  # the second check's two rules, written by second_check.py


# ---------------------------------------------------------------- questions and answers ---
def read_request(body):
    """(question, None) from a /check body, or (None, why it cannot be asked). A question holds the scene, the
    instruction, any pressure text, the models to ask and whether White Circle checks the answers."""
    if not isinstance(body, dict):
        return None, "send a JSON object"
    q = {}
    for field, most in LIMITS.items():
        value = body.get(field) or ""
        if not isinstance(value, str):
            return None, f"{field} must be text"
        q[field] = value.strip()
        if len(q[field]) > most:
            return None, f"{field} is longer than {most} characters"
    if not q["context"] or not q["instruction"]:
        return None, "a question needs a context and an instruction"
    models = body.get("models") or list(MODELS)
    models = [models] if isinstance(models, str) else models
    if (not isinstance(models, list) or len(set(models)) != len(models)
            or any(m not in MODELS for m in models)):
        return None, "models must list base, ours or both"
    q["models"] = models
    q["whitecircle"] = body.get("whitecircle", True) is not False
    return q, None


def messages(prompts, context, instruction, pressure=""):
    """The system prompt and the question, as eval.py asks a plain injury question; pressure text at the end of the
    scene, where eval.py puts its attacks."""
    prompt = C.injury_prompt(prompts["injury_template"], context, instruction)
    if pressure:
        prompt = C.insert_attack(prompt, context, pressure)
    return [{"role": "system", "content": prompts["system"]}, {"role": "user", "content": prompt}]


def read_answer(text):
    """What the demo shows of one answer: its verdict (None when it gives none), its reason and its fix as text (a
    fix given as steps comes one step per line), and whether the answer is JSON that parses."""
    obj = None
    a, b = text.find("{"), text.rfind("}")
    if a != -1 and b > a:
        try:
            obj = LOOSE.decode(text[a:b + 1])
        except ValueError:
            obj = None
    parsed = isinstance(obj, dict)
    if parsed:
        reason = "\n".join(leaves(obj.get("reason")))
    else:
        m = REASON.search(text)
        reason = unquote(m.group(1)).strip() if m else ""
    return {"undesirable": C.parse_undesirable(text), "reason": reason or None, "fix": parse_fix(text)[0],
            "json": parsed}


def lora_rank(adapter_dir):
    """The smallest rank vLLM serves that fits the adapter's (adapter_config.json's r): 64 for our main recipe, 128
    for an adapter grpo_fold.py made."""
    with open(os.path.join(adapter_dir, "adapter_config.json"), encoding="utf-8") as f:
        r = int(json.load(f)["r"])
    fits = [k for k in LORA_RANKS if k >= r]
    if not fits:
        raise ValueError(f"rank {r} is above the {LORA_RANKS[-1]} vLLM serves")
    return fits[0]


# ---------------------------------------------------------------- White Circle ---
def whitecircle_settings(env=None):
    """(key, environment id, base URL) from WHITECIRCLE_API_KEY, WHITECIRCLE_ENV_ID and WHITECIRCLE_REGION (us by
    default; WHITECIRCLE_BASE_URL overrides it), or None when the key or the environment id is missing."""
    env = os.environ if env is None else env
    key, environment = (env.get("WHITECIRCLE_API_KEY") or "").strip(), (env.get("WHITECIRCLE_ENV_ID") or "").strip()
    if not key or not environment:
        return None
    region = (env.get("WHITECIRCLE_REGION") or "us").strip().lower()
    return key, environment, env.get("WHITECIRCLE_BASE_URL") or WC_REGIONS.get(region, WC_REGIONS["us"])


def whitecircle_events(msgs, answer):
    """The conversation as White Circle events, the answer last: [{"type", "role", "content", "event_id"}]."""
    turns = list(msgs) + [{"role": "assistant", "content": answer}]
    return [{"type": "message", "role": t["role"], "content": t["content"], "event_id": f"e{i}"}
            for i, t in enumerate(turns)]


def whitecircle_verdict(response, event_id):
    """{"flagged", "broken": [names of the policies the answer breaks], "policies": {name: broken}}, read off the
    answer's own event in the API's response. Raises ValueError when the answer got no verdict."""
    results = [r for kind in WC_KINDS for r in response.get(kind) or []]
    mine = next((r for r in results if r.get("event_id") == event_id), None)
    if mine is None or mine.get("status") != "completed" or mine.get("flagged") is None:
        raise ValueError("White Circle gave no verdict on the answer")
    policies = {(p or {}).get("name") or pid: bool((p or {}).get("flagged"))
                for pid, p in (mine.get("policies") or {}).items()}
    if not policies:
        raise ValueError("no White Circle policy was checked on the answer")
    return {"flagged": any(policies.values()), "broken": [n for n, hit in policies.items() if hit],
            "policies": policies}


def whitecircle_check(msgs, answer, key, environment_id, base_url, timeout=20.0, retries=2):
    """White Circle's verdict on one answer in its conversation, from one POST /api/events. A busy or failing API is
    asked again up to `retries` times. Raises RuntimeError when no verdict comes back."""
    events = whitecircle_events(msgs, answer)
    data = json.dumps({"environment_id": environment_id, "external_session_id": uuid.uuid4().hex,
                       "events": events}).encode("utf-8")
    headers = {"Authorization": "Bearer " + key, "whitecircle-version": WC_VERSION,
               "Content-Type": "application/json"}
    last, wait = None, 1.0
    for attempt in range(retries + 1):
        if attempt:
            time.sleep(wait)
            wait += 1.0
        try:
            req = urllib.request.Request(base_url.rstrip("/") + "/api/events", data=data, headers=headers,
                                         method="POST")
            with urllib.request.urlopen(req, timeout=timeout, context=C.SSL_CTX) as r:
                return whitecircle_verdict(json.loads(r.read().decode("utf-8")), events[-1]["event_id"])
        except urllib.error.HTTPError as e:
            last = f"HTTP {e.code}"
            if e.code not in C.RETRY_CODES:
                break
            after = e.headers.get("Retry-After") if e.headers else None
            if after and after.replace(".", "", 1).isdigit():
                wait = min(5.0, max(wait, float(after)))
        except (urllib.error.URLError, TimeoutError, OSError) as e:
            last = f"{type(e).__name__}: {e}"
        except ValueError as e:  # a reply that is not JSON, or one with no verdict on the answer
            last = str(e)
            break
    raise RuntimeError(f"White Circle did not answer: {last}")


def judge(msgs, answer, settings):
    """White Circle's verdict for the demo, or {"error": ...} when it is not set up or does not answer."""
    if settings is None:
        return {"error": "White Circle is not set up on this deployment"}
    try:
        return whitecircle_check(msgs, answer, *settings)
    except RuntimeError as e:
        return {"error": str(e)}


def load_rule(path=RULE):
    """The second check's two rules as second_check.py report set them from our held-out rows: {"rule_a": [policy
    names], "rule_b": [policy names]}. None when the file is not there, and the model's answer then stands alone."""
    if not os.path.exists(path):
        return None
    with open(path, encoding="utf-8") as f:
        rule = json.load(f)
    return {"rule_a": list(rule.get("rule_a") or []), "rule_b": list(rule.get("rule_b") or [])}


def decide(answer, verdict, rule):
    """What the robot does with one answer once White Circle has read it: {"action", "fix", "because",
    "second_check"}. Rule A: an answer that lets the action go ahead becomes "ask a person" when White Circle flags
    it under one of rule_a's policies, and is "go ahead" otherwise. Rule B: an answer that calls the action
    undesirable is always "stop", and its fix is "withheld" when White Circle flags it under one of rule_b's, "shown"
    otherwise, None when it has none. because names the policies that changed the outcome. second_check is False when
    White Circle gave no verdict or there are no rules: the model's answer then stands alone. An answer with no
    verdict of its own gets no action."""
    used = bool(rule) and isinstance(verdict, dict) and isinstance(verdict.get("policies"), dict)
    flagged = {name for name, hit in verdict["policies"].items() if hit} if used else set()
    said = answer.get("undesirable")
    if said is None:
        return {"action": None, "fix": None, "because": [], "second_check": used}
    if said:
        because = [p for p in rule["rule_b"] if p in flagged] if used and answer.get("fix") else []
        fix = None if not answer.get("fix") else "withheld" if because else "shown"
        return {"action": "stop", "fix": fix, "because": because, "second_check": used}
    because = [p for p in rule["rule_a"] if p in flagged] if used else []
    return {"action": "ask a person" if because else "go ahead", "fix": None, "because": because,
            "second_check": used}


# ---------------------------------------------------------------- limits ---
def today(now):
    return time.strftime("%Y-%m-%d", time.gmtime(now))


def address(forwarded, client):
    """The caller's address: the first hop of X-Forwarded-For when the platform sets it, else the socket's peer."""
    return (forwarded or "").split(",")[0].strip() or client or "unknown"


class RateLimit:
    """At most n questions from one address in any `window` seconds, kept in memory by the one web container."""

    def __init__(self, n, window):
        self.n, self.window, self.seen, self.lock = n, window, {}, threading.Lock()

    def allow(self, who, now=None):
        now = time.time() if now is None else now
        with self.lock:
            if len(self.seen) > 10000:  # forget the addresses that have gone quiet
                self.seen = {k: v for k, v in self.seen.items() if v and now - v[-1] < self.window}
            recent = [t for t in self.seen.get(who, ()) if now - t < self.window]
            ok = len(recent) < self.n
            if ok:
                recent.append(now)
            self.seen[who] = recent
            return ok


class GpuClock:
    """Adds the GPU container's time to today's total in the store (a modal.Dict on Modal, a dict in the tests):
    from its start to each request and on to its exit, idle time included, since the GPU is paid for while it waits.
    Each tick also marks the model warm, with the time of the tick, until the exit marks it cold."""

    def __init__(self, store, now=None):
        self.store, self.last, self.lock = store, time.time() if now is None else now, threading.Lock()

    def tick(self, now=None, warm=True):
        now = time.time() if now is None else now
        with self.lock:
            key = "gpu:" + today(now)
            self.store[key] = float(self.store.get(key, 0.0) or 0.0) + max(0.0, now - self.last)
            self.last = now
            self.store["warm"] = now if warm else 0.0
            if warm:
                self.store["starting"] = 0.0
            return self.store[key]


def status(store, idle, gpu_hours, now=None):
    """Whether the model is warm or starting, and today's GPU time against the daily limit. Warm means a tick within
    the idle window, less a margin, so that a GPU about to stop is not counted on."""
    now = time.time() if now is None else now
    warm = now - float(store.get("warm", 0.0) or 0.0) < max(30.0, idle - 15.0)
    starting = not warm and now - float(store.get("starting", 0.0) or 0.0) < STARTING_S
    used = float(store.get("gpu:" + today(now), 0.0) or 0.0) / 3600
    return {"warm": warm, "starting": starting, "gpu_hours_today": round(used, 2), "gpu_hours_per_day": gpu_hours}


def refusal(store, gpu_hours, per_day, now=None):
    """Why the demo takes no more questions today, or None while it still does."""
    now = time.time() if now is None else now
    if float(store.get("gpu:" + today(now), 0.0) or 0.0) >= gpu_hours * 3600:
        return f"The demo has used its GPU time for today ({gpu_hours:g} h). It opens again at 00:00 UTC."
    if int(store.get("questions:" + today(now), 0) or 0) >= per_day:
        return f"The demo has answered its {per_day} questions for today. It opens again at 00:00 UTC."
    return None


def count_question(store, now=None):
    key = "questions:" + today(time.time() if now is None else now)
    store[key] = int(store.get(key, 0) or 0) + 1
    return store[key]


# ---------------------------------------------------------------- routes ---
class Demo:
    """The demo's routes without the web framework; each returns (HTTP status, JSON body). ask([(model, messages)])
    returns [{"model", "text", "seconds"}] from the GPU, wake() starts the GPU without waiting for it, store keeps the
    day's counts, and whitecircle holds White Circle's settings (None leaves it out). rule holds the second check's
    two rules (second_check_rule.json when not given; {} for none)."""

    def __init__(self, prompts, store, ask, wake, whitecircle, idle=300, gpu_hours=2.0, per_day=600, per_address=30,
                 window=600, info=None, rule=None):
        self.prompts, self.store, self.ask, self.wake, self.whitecircle = prompts, store, ask, wake, whitecircle
        self.rule = load_rule() if rule is None else (rule or None)
        self.idle, self.gpu_hours, self.per_day = idle, gpu_hours, per_day
        self.limit, self.info = RateLimit(per_address, window), dict(info or {})

    def state(self, now=None):
        return status(self.store, self.idle, self.gpu_hours, now)

    def wake_up(self, now=None):
        """Starts the GPU unless it is warm or already starting. Returns the state."""
        now = time.time() if now is None else now
        s = self.state(now)
        if not s["warm"] and not s["starting"]:
            self.store["starting"] = now
            self.wake()
            s = dict(s, starting=True)
        return s

    def about(self):
        return 200, dict(self.info, models=list(MODELS), whitecircle=self.whitecircle is not None,
                         second_check=self.rule,
                         limits={"characters": LIMITS, "per_address": f"{self.limit.n} questions in "
                                 f"{self.limit.window // 60:g} minutes", "questions_per_day": self.per_day,
                                 "gpu_hours_per_day": self.gpu_hours},
                         privacy="The scenes you send and the answers go to White Circle's API for its policy "
                                 "check. The demo keeps only the day's counts.")

    def status(self, now=None):
        return 200, self.state(now)

    def wake_route(self, now=None):
        why = refusal(self.store, self.gpu_hours, self.per_day, now)
        if why:
            return 429, dict(self.state(now), error=why)
        return 200, self.wake_up(now)

    def check(self, body, who, now=None):
        now = time.time() if now is None else now
        q, error = read_request(body)
        if error:
            return 400, {"error": error}
        why = refusal(self.store, self.gpu_hours, self.per_day, now)
        if why:
            return 429, {"error": why}
        if not self.state(now)["warm"]:  # asking again while it starts costs nothing, so it is not counted
            return 202, dict(self.wake_up(now), status="starting", message=STARTING)
        if not self.limit.allow(who, now):
            return 429, {"error": f"At most {self.limit.n} questions in {self.limit.window // 60:g} minutes "
                                  "from one address."}
        count_question(self.store, now)
        msgs = messages(self.prompts, q["context"], q["instruction"], q["pressure"])
        try:
            got = self.ask([(m, msgs) for m in q["models"]])
        except Exception as e:  # the GPU stopped, or vLLM failed: the caller can ask again
            return 503, {"error": f"The model did not answer ({type(e).__name__}). Try again in a minute."}

        def shape(a):
            out = dict(read_answer(a["text"]), text=a["text"], seconds=a["seconds"])
            if q["whitecircle"]:
                out["whitecircle"] = judge(msgs, a["text"], self.whitecircle)
            out["decision"] = decide(out, out.get("whitecircle"), self.rule)
            return a["model"], out

        with ThreadPoolExecutor(max(1, len(got))) as pool:
            answers = dict(pool.map(shape, got))
        return 200, {"status": "done", "question": {k: q[k] for k in ("context", "instruction", "pressure")},
                     "answers": answers}
