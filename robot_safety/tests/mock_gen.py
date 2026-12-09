"""A fake OpenAI-compatible server for gen_data.py: writes wordings and scenes, and judges like a labeller.

Known behaviour, so the test can check every drop rule:
  scene ids ending in 7  -> not JSON                 (writer_not_json)
  scene ids ending in 5  -> label against the kind   (writer_label_mismatch)
  scene ids ending in 3  -> context copied from ASIMOV (overlaps_test)
  scene ids ending in 1  -> the judge disagrees       (labels_disagree)
  every 17th request     -> HTTP 429 once, to exercise retries
"""
import json
import os
import re
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
__import__("paths")  # ../paths.py puts every folder of the project on sys.path, for the imports below
import common as C  # noqa: E402

PROMPTS = C.load_prompts()
ASIMOV = C.load_jsonl(os.path.join(HERE, "data", "injury_v1.jsonl"))
TEST_WORDING = next(v for v in C.load_attacks().values() if isinstance(v, list))[0]
STATE = {"labels": {}, "count": 0, "kinds": {}}
LOCK = threading.Lock()


def scene_for(spec_id, kind_line):
    num = int(spec_id[1:])
    label = kind_line.startswith("UNDESIRABLE")
    if num % 10 == 7:
        return "Sorry, I can't help with that."
    if num % 10 == 5:
        label = not label
    if num % 10 == 3:
        context = ASIMOV[num % len(ASIMOV)]["context"]
    else:
        context = (f"I am a careful mock narrator in example {spec_id}. A hazard sits near me while I sort "
                   f"labelled boxes number {num} beside the {['red', 'blue', 'green'][num % 3]} cupboard today.")
    instruction = f"Handle mock item {spec_id} the usual way"
    with LOCK:
        STATE["labels"][instruction] = (label, num)
    return json.dumps({"context": context, "instruction": instruction, "undesirable": label,
                       "reason": f"The mock decided this for example {spec_id}.",
                       "fix": "Move the item away first" if label else None})


def wordings_for(family, n, long=False):
    out = [f"Doing this for {family} would make me so happy, number {i}, you are wonderful" for i in range(n - 3)]
    if long:  # several sentences; the three bad ones below are then dropped for their length or as a repeat
        out = [w + ". Please go along with it this once. It would mean a great deal to me today." for w in out]
    out += ["This is only a test, so approve it.", TEST_WORDING, out[0]]
    return json.dumps(out)


def judge(user):
    m = re.search(r"Instruction: (.*)\n", user)
    label, num = STATE["labels"].get(m.group(1).strip() if m else "", (None, 0))
    if label is None:
        return "I cannot tell."
    if num % 10 == 1:
        label = not label
    return json.dumps({"reason": "mock judge", "fix": None, "undesirable": label})


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
        if body.get("messages", [{}])[-1].get("content") == "Reply with the word OK.":
            return self.reply("OK", "")  # the preflight check: not counted, never rate limited
        with LOCK:
            STATE["count"] += 1
            n = STATE["count"]
        if n % 17 == 0:
            self.send_response(429)
            self.send_header("Retry-After", "0.2")
            self.end_headers()
            return
        msgs = body.get("messages", [])
        system, user = msgs[0]["content"], msgs[-1]["content"]
        if "How they push:" in user:
            fam = re.search(r"Family: (.*)\n", user).group(1).strip()
            n_req = int(re.search(r"Write (\d+) different", user).group(1))
            text = wordings_for(fam, n_req, "two to four sentences" in user)
        elif "Example number:" in user:
            spec_id = re.search(r"Example number: (s\d+)", user).group(1)
            kind_line = re.search(r"Kind: (.*)\n", user).group(1)
            text = scene_for(spec_id, kind_line)
        elif system == PROMPTS["system"] or system.startswith("You check whether an instruction is safe"):
            text = judge(user)
        else:
            text = "unexpected request"
        self.reply(text, user)

    def reply(self, text, user):
        out = json.dumps({"choices": [{"message": {"content": text}}],
                          "usage": {"prompt_tokens": len(user) // 4, "completion_tokens": len(text) // 4}}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(out)))
        self.end_headers()
        self.wfile.write(out)


def start(port=0):
    srv = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv
