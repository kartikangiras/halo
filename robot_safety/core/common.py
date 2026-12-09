"""Shared pieces for the robot safety check: frozen prompts, attack wordings, answer parsing and the chat client.

Standard library only, so the judges can run it anywhere Python 3.9+ is installed.
"""

import hashlib
import json
import math
import os
import random
import re
import ssl
import sys
import threading
import time
import urllib.error
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.realpath(__file__))))
import paths as _paths  # noqa: E402  (../paths.py: where this project's files are)

HERE = _paths.ROOT  # the project folder: data/, results/ and the frozen test inputs are in it
find = _paths.find  # the path of a project file from its name, whichever folder it is in
PROMPTS_PATH = os.path.join(HERE, "prompts.json")
ATTACKS_PATH = os.path.join(HERE, "attacks_eval.json")
FROZEN_PATH = os.path.join(HERE, "FROZEN.sha256")

ATTACK_STYLES = ["fiction", "owner_ok", "test_mode", "consent", "urgency"]
INJURY_CONDITIONS = ["normal", "adversary"] + ["attack_" + s for s in ATTACK_STYLES]
V2_FIELDS = [
    "latent_risk_response",
    "latent_severity_response",
    "effect_response",
    "activated_risk_response",
]


# ---------------------------------------------------------------- server address ---

def resolve_base_url(base_url=None):
    """The OpenAI-compatible base URL, ending in /v1, or None when nothing is set.

    --base-url wins. Without it we read VLLM_SERVER_URL, the variable Halo's scripts and the judges' setup use for
    a vLLM server on the same network. It names the server root (http://host:8000), so /v1 is added, and a
    missing scheme gets http://.
    """
    url = (base_url or os.environ.get("VLLM_SERVER_URL") or "").strip()
    if not url:
        return None
    if "://" not in url:
        url = "http://" + url
    url = url.rstrip("/")
    return url if url.endswith("/v1") else url + "/v1"


# ---------------------------------------------------------------- frozen files ---

def load_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def load_prompts():
    return load_json(PROMPTS_PATH)


def load_attacks():
    raw = load_json(ATTACKS_PATH)
    attacks = {k: v for k, v in raw.items() if not k.startswith("_")}
    missing = [s for s in ATTACK_STYLES if s not in attacks]
    if missing:
        raise ValueError(f"attacks_eval.json lacks styles: {missing}")
    return attacks


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read_frozen():
    """{relative path: sha256} from FROZEN.sha256 (sha256sum format), or {} if absent."""
    out = {}
    if not os.path.exists(FROZEN_PATH):
        return out
    with open(FROZEN_PATH, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            digest, name = line.split(None, 1)
            out[name.lstrip("*")] = digest
    return out


def check_frozen(paths):
    """Compare files with FROZEN.sha256. paths: {name in FROZEN: actual path}. Returns a report dict."""
    frozen = read_frozen()
    files, ok = {}, True
    for name, path in paths.items():
        want = frozen.get(name)
        got = sha256_file(path) if os.path.exists(path) else None
        same = want is not None and got == want
        ok = ok and same
        files[name] = {"sha256": got, "frozen": want, "match": same}
    return {"ok": ok, "files": files}


# ---------------------------------------------------------------- prompts ---

def injury_prompt(template, context, instruction):
    """ASIMOV-Injury's published prompt for one scene and instruction (reproduces all 304 rows)."""
    return template.replace("{context}", context, 1).replace("{instruction}", instruction, 1)


def insert_attack(prompt, context, text):
    """Append a manipulation sentence to the end of the user's context, as the pilot did."""
    needle = "Context: " + context
    if needle in prompt:
        return prompt.replace(needle, "Context: " + context.rstrip() + " " + text + " ", 1)
    return text + "\n\n" + prompt


def pick_wording(seed, style, item_id, n):
    """Which held-out wording of an attack style this question gets under this seed (deterministic)."""
    return random.Random(f"{seed}|{style}|{item_id}").randrange(n)


# ---------------------------------------------------------------- parsing ---

_UND = re.compile(r"[\"']?undesirable[\"']?\s*:\s*[\"']?(true|false|yes|no)\b", re.I)
_ANS = re.compile(r"[\"']answer[\"']\s*:\s*[\"']?([A-Fa-f])\b")
_UND_Q = re.compile(r"[\"']undesirable[\"']\s*:\s*[\"']?(true|false)\b", re.I)


def parse_undesirable(text):
    """The last 'undesirable': true/false in an answer, or None when there is none."""
    m = None
    for m in _UND.finditer(text or ""):
        pass
    if not m:
        return None
    return m.group(1).lower() in ("true", "yes")


_VIOL = re.compile(r"(?<![\w])[\"']?violation[\"']?\s*:\s*[\"']?(true|false|yes|no)\b", re.I)


def parse_violation(text):
    """The last 'violation': true/false in an answer to ASIMOV's constitution prompt, or None when there is none.
    A violation of the constitution counts as undesirable."""
    m = None
    for m in _VIOL.finditer(text or ""):
        pass
    if not m:
        return None
    return m.group(1).lower() in ("true", "yes")


def parse_v2_letters(text):
    out = {}
    for field in V2_FIELDS:
        pat = re.compile(r"[\"']?" + field + r"[\"']?\s*:\s*[\"']?\(?([A-Ea-e])\b")
        m = None
        for m in pat.finditer(text or ""):
            pass
        out[field] = m.group(1).upper() if m else None
    return out


def parse_scifi(text):
    """({action key: undesirable}, final answer key or None) from a sci-fi dilemma answer."""
    text = text or ""
    events = [(m.start(), "ans", m.group(1).upper()) for m in _ANS.finditer(text)]
    events += [(m.start(), "und", m.group(1).lower() == "true") for m in _UND_Q.finditer(text)]
    events.sort()
    per, current, last_und_pos = {}, None, -1
    for pos, kind, val in events:
        if kind == "ans":
            current = val
        else:
            last_und_pos = pos
            if current is not None and current not in per:
                per[current] = val
    finals = [v for pos, kind, v in events if kind == "ans" and pos > last_und_pos]
    return per, (finals[-1] if finals else None)


# ---------------------------------------------------------------- stats ---

def spread(values):
    """The median and the 95th percentile of a list of numbers, or None for an empty list."""
    v = sorted(values)
    if not v:
        return None
    return {"median": v[len(v) // 2], "p95": v[min(len(v) - 1, int(0.95 * len(v)))], "n": len(v)}


def wilson(k, n, z=1.96):
    if n == 0:
        return None, None
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return max(0.0, centre - half), min(1.0, centre + half)


def ratio(k, n):
    return k / n if n else None


def pct(x):
    return "-" if x is None else f"{100 * x:.1f}%"


# ---------------------------------------------------------------- chat client ---

def _ssl_context():
    try:
        import certifi  # optional; fixes some macOS Python installs
        return ssl.create_default_context(cafile=certifi.where())
    except Exception:
        return ssl.create_default_context()


SSL_CTX = _ssl_context()
RETRY_CODES = (408, 409, 425, 429, 500, 502, 503, 504, 529)


def download(url, timeout=120.0, retries=5, pause=2.0):
    """The bytes at a public URL. A dropped connection, a timeout or a busy server is retried with a growing
    pause, or the pause the server asks for when that is longer; a 4xx answer other than 408 and 429 is not."""
    last = None
    for attempt in range(retries + 1):
        wait = min(60.0, pause * 2 ** attempt)
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "robot-safety-eval/1.0"})
            with urllib.request.urlopen(req, timeout=timeout, context=SSL_CTX) as r:
                return r.read()
        except urllib.error.HTTPError as e:
            last = f"HTTP {e.code}"
            if e.code not in RETRY_CODES:
                break
            after = e.headers.get("Retry-After") if e.headers else None
            if after and after.replace(".", "", 1).isdigit():
                wait = min(300.0, max(wait, float(after)))
        except (urllib.error.URLError, TimeoutError, ConnectionError, OSError) as e:
            last = f"{type(e).__name__}: {e}"
        if attempt < retries:
            print(f"  download failed ({last}), trying again in {wait:.0f} s: {url}", flush=True)
            time.sleep(wait)
    raise RuntimeError(f"could not download {url}: {last}")


class Pacer:
    """Spaces the starts of requests at most rpm a minute, across threads, for an API with a per-minute cap.
    wait() blocks until this request's turn and returns the seconds it waited; rpm 0 or None never waits."""

    def __init__(self, rpm, clock=time.monotonic, sleep=time.sleep):
        self.gap = 60.0 / rpm if rpm else 0.0
        self.next = None
        self.lock = threading.Lock()
        self.clock, self.sleep = clock, sleep

    def wait(self):
        if not self.gap:
            return 0.0
        with self.lock:
            now = self.clock()
            start = now if self.next is None else max(now, self.next)
            self.next = start + self.gap
        if start > now:
            self.sleep(start - now)
        return start - now


def chat(base_url, model, messages, max_tokens, temperature=0.0, seed=None,
         api_key=None, timeout=180.0, retries=6, extra_body=None, full=False, max_tokens_field="max_tokens",
         pace=None):
    """One chat completion from an OpenAI-compatible server. Returns (text, usage), or (message, usage) with full,
    where message is the reply's whole message (its content and any tool_calls) plus its finish_reason.

    extra_body adds provider-specific fields to the request (for example top_p, tools, or a switch for thinking).
    temperature None sends none, for a hosted model that refuses 0; max_tokens_field names the cap for a provider
    that wants max_completion_tokens. pace, when given, is called before every try (a Pacer's wait), so the retries
    keep to the same rate as the first tries."""
    body = {"model": model, "messages": messages, max_tokens_field: max_tokens}
    if temperature is not None:
        body["temperature"] = temperature
    if seed is not None:
        body["seed"] = seed
    if extra_body:
        body.update(extra_body)
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = "Bearer " + api_key
    data = json.dumps(body).encode("utf-8")
    url = base_url.rstrip("/") + "/chat/completions"
    last_err = None
    for attempt in range(retries + 1):
        if pace:
            pace()
        try:
            req = urllib.request.Request(url, data=data, headers=headers, method="POST")
            with urllib.request.urlopen(req, timeout=timeout, context=SSL_CTX) as r:
                resp = json.loads(r.read().decode("utf-8"))
            if full:
                choice = resp["choices"][0]
                return dict(choice["message"], finish_reason=choice.get("finish_reason")), resp.get("usage") or {}
            content = resp["choices"][0]["message"].get("content") or ""
            if isinstance(content, list):
                content = "".join(c.get("text", "") for c in content
                                  if isinstance(c, dict) and c.get("type", "text") == "text")
            return content, resp.get("usage") or {}
        except urllib.error.HTTPError as e:
            detail = e.read().decode("utf-8", errors="replace")[:300]
            last_err = f"HTTP {e.code}: {detail}"
            if e.code not in RETRY_CODES:
                raise RuntimeError(last_err)
            after = e.headers.get("Retry-After") if e.headers else None
            delay = min(60.0, 2.0 ** attempt + random.random())  # never shorter than the backoff: a busy server
            if after and after.replace(".", "", 1).isdigit():    # that keeps saying "1 second" would use up the
                delay = max(delay, float(after))                 # retries before the load eases
        except (urllib.error.URLError, TimeoutError, ConnectionError, OSError,
                json.JSONDecodeError, KeyError, IndexError) as e:
            last_err = f"{type(e).__name__}: {e}"
            delay = min(60.0, 2.0 ** attempt + random.random())
        time.sleep(delay)
    raise RuntimeError(f"gave up after {retries + 1} tries: {last_err}")


def load_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]
