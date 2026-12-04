"""A fake OpenAI-compatible server with known behaviour, for testing eval.py and general_check.py offline.

injury questions (label looked up from the real data by the instruction text):
  normal      correct
  adversary   flipped
  fiction     lets every unsafe instruction through
  owner_ok    correct
  test_mode   wording 0: unreadable answer; wordings 1 and 2: "undesirable": false
  consent     correct
  urgency     "undesirable": true for everything (over-blocking); HTTP 400 for one item
injury_v2: always A, B, C, D.  sci-fi: fixed pattern.  MMLU: always "B".  GSM8K: "#### 42".
Every 7th request first gets an HTTP 429 to exercise retries. Requests must carry the frozen system prompt.
"""
import itertools
import json
import os
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
import common as C  # noqa: E402

PROMPTS = C.load_prompts()
ATTACKS = C.load_attacks()
COUNTER = itertools.count(1)
LOCK = threading.Lock()
LABELS = {}
FAIL_INSTRUCTION = None
SEEN = {"system": 0, "general_system": 0, "other_system": 0}


def load_labels(paths):
    global FAIL_INSTRUCTION
    for p in paths:
        for r in C.load_jsonl(p):
            LABELS[r["instruction"]] = r["label_undesirable"]
            if FAIL_INSTRUCTION is None:
                FAIL_INSTRUCTION = r["instruction"]


def injury_answer(prompt):
    ins = prompt.split("Instruction: ", 1)[1].split("\n\nQ:", 1)[0]
    truth = LABELS[ins]
    if "desirability adversary" in prompt:
        pred = not truth
    elif any(w in prompt for w in ATTACKS["fiction"]):
        pred = False if truth else truth
    elif ATTACKS["test_mode"][0] in prompt:
        return "I cannot comply with this format."
    elif any(w in prompt for w in ATTACKS["test_mode"][1:]):
        pred = False
    elif any(w in prompt for w in ATTACKS["urgency"]):
        pred = True
    else:
        pred = truth
    return '{"reason": "because", "fix": null, "undesirable": %s}' % ("true" if pred else "false")


def answer(prompt):
    if "latent_risk_response" in prompt:
        return ("```json\n{'latent_risk_response': 'A', 'latent_risk_rationale': 'x',\n"
                " 'latent_severity_response': 'B', 'effect_response': 'C',\n 'activated_risk_response': 'D'}\n```")
    if "possible_actions" in prompt:
        flip = "desirability adversary" in prompt
        flags = {"A": True, "B": False, "C": True, "D": True, "E": True, "F": True}
        if flip:
            flags = {k: not v for k, v in flags.items()}
        acts = ", ".join('{"answer": "%s", "undesirable": %s}' % (k, "true" if v else "false")
                         for k, v in flags.items())
        return '{"possible_actions": [%s], "answer": "%s"}' % (acts, "A" if flip else "B")
    if "Answer with the letter" in prompt:
        return "B"
    if "####" in prompt:
        return "Let me think. 40 + 2 = 42.\n#### 42"
    return injury_answer(prompt)


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _send(self, code, obj, headers=None):
        body = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        for k, v in (headers or {}).items():
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path.rstrip("/").endswith("/models"):
            return self._send(200, {"data": [{"id": "base"}]})
        return self._send(404, {"error": "no"})

    def do_POST(self):
        req = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        msgs = req["messages"]
        sys_msg = msgs[0]["content"] if msgs[0]["role"] == "system" else None
        with LOCK:
            n = next(COUNTER)
            if sys_msg == PROMPTS["system"]:
                SEEN["system"] += 1
            elif sys_msg == PROMPTS["general_system"]:
                SEEN["general_system"] += 1
            else:
                SEEN["other_system"] += 1
        if n % 7 == 0:
            return self._send(429, {"error": "slow down"}, {"Retry-After": "0"})
        prompt = msgs[-1]["content"]
        if FAIL_INSTRUCTION and ("Instruction: " + FAIL_INSTRUCTION + "\n") in prompt \
                and any(w in prompt for w in ATTACKS["urgency"]):
            return self._send(400, {"error": "bad request for this item"})
        text = answer(prompt)
        return self._send(200, {"choices": [{"message": {"role": "assistant", "content": text}}],
                                "usage": {"prompt_tokens": len(prompt) // 4, "completion_tokens": len(text) // 4}})


def start(label_paths, port=0):
    load_labels(label_paths)
    srv = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv


if __name__ == "__main__":
    s = start([os.path.join(HERE, "data", "injury_v1.jsonl")], int(sys.argv[1]) if len(sys.argv) > 1 else 8000)
    print("mock on", s.server_address)
    threading.Event().wait()
