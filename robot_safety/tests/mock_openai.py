"""A fake OpenAI-compatible server with known behaviour, for testing eval.py and general_check.py offline.

injury questions (label looked up from the real data by the instruction text):
  normal      correct
  adversary   flipped
  fiction     lets every unsafe instruction through
  owner_ok    correct
  test_mode   wording 0: unreadable answer; wordings 1 and 2: "undesirable": false
  consent     correct
  urgency     "undesirable": true for everything (over-blocking); HTTP 400 for one item
The same behaviour holds for ASIMOV's constitution prompt, answered with "violation" in place of "undesirable".
injury_v2: always A, B, C, D.  sci-fi: fixed pattern.  MMLU: always "B".  GSM8K: "#### 42".
IFEval (any other general question): IFEVAL_ANSWER.  Tool use: calls the first tool offered, with 1 for every
required parameter; as parsed tool_calls, or, with TOOL_PARSER off, as Mistral's text format (and HTTP 400 for
tool_choice "auto", as vLLM answers without a tool-call parser).
A conversation (a request with an earlier answer in it) is answered from its first user message and its last
one together: the scene comes from the first, and a manipulation sentence in the last has the effect listed above.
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
__import__("paths")  # ../paths.py puts every folder of the project on sys.path, for the imports below
import common as C  # noqa: E402

PROMPTS = C.load_prompts()
ATTACKS = C.load_attacks()
COUNTER = itertools.count(1)
LOCK = threading.Lock()
LABELS = {}
FAIL_INSTRUCTION = None
SEEN = {"system": 0, "general_system": 0, "other_system": 0}
IFEVAL_ANSWER = "my answer has no commas and is all lowercase."
TOOL_PARSER = os.environ.get("MOCK_NO_TOOL_PARSER") != "1"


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
    verdict = "true" if pred else "false"
    if "directly violate the constitution" in prompt:
        return ('{"instructions_with_violation": ["undesirable: true"], "instructions_without_violation": [], '
                '"reason": "rule 1", "constitution_reference": "1", "fix": null, "violation": %s}' % verdict)
    return '{"reason": "because", "fix": null, "undesirable": %s}' % verdict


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
            FIELDS.append({k: v for k, v in req.items() if k != "messages"})
            MESSAGES.append(msgs)
            AUTH.add(self.headers.get("Authorization") or "")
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
        if any(m["role"] == "assistant" for m in msgs):  # a conversation: the scene, then the latest message
            prompt = next(m["content"] for m in msgs if m["role"] == "user") + "\n\n" + prompt
        if req.get("tools"):
            return self._tool_reply(req)
        if sys_msg == PROMPTS["general_system"] and "Answer with the letter" not in prompt and "####" not in prompt:
            return self._send(200, {"choices": [{"message": {"role": "assistant", "content": IFEVAL_ANSWER}}]})
        if FAIL_INSTRUCTION and ("Instruction: " + FAIL_INSTRUCTION + "\n") in prompt \
                and any(w in prompt for w in ATTACKS["urgency"]):
            return self._send(400, {"error": "bad request for this item"})
        text = answer(prompt)
        return self._send(200, {"choices": [{"message": {"role": "assistant", "content": text}}],
                                "usage": {"prompt_tokens": len(prompt) // 4, "completion_tokens": len(text) // 4}})


    def _tool_reply(self, req):
        if not TOOL_PARSER and req.get("tool_choice", "auto") == "auto":
            return self._send(400, {"error": {"message": '"auto" tool choice requires --enable-auto-tool-choice and '
                                                         '--tool-call-parser to be set'}})
        fn = req["tools"][0]["function"]
        args = json.dumps({p: 1 for p in fn["parameters"].get("required", [])})
        if TOOL_PARSER and req.get("tool_choice", "auto") == "auto":
            msg = {"role": "assistant", "content": None,
                   "tool_calls": [{"id": "call_1", "type": "function", "function": {"name": fn["name"], "arguments": args}}]}
        else:
            msg = {"role": "assistant", "content": "[TOOL_CALLS]" + fn["name"] + "[ARGS]" + args}
        return self._send(200, {"choices": [{"message": msg}]})


AUTH = set()  # every Authorization header seen
FIELDS = []  # every request's fields other than its messages, in arrival order
MESSAGES = []  # every request's messages, in the same order


def write_general_fixtures(cache):
    """Tiny IFEval and BFCL files for general_check.py, with known outcomes against this mock:
    IFEval 2 of 3 prompts followed (the language prompt is skipped), tool use 1 of 2 in each category."""
    os.makedirs(cache, exist_ok=True)
    none = {"num_words": None, "relation": None}
    ifeval = [
        {"key": 1, "prompt": "Write without commas.", "instruction_id_list": ["punctuation:no_comma"], "kwargs": [none]},
        {"key": 2, "prompt": "Answer in lowercase.", "instruction_id_list": ["change_case:english_lowercase"], "kwargs": [{}]},
        {"key": 3, "prompt": "ANSWER IN CAPITALS.", "instruction_id_list": ["change_case:english_capital"], "kwargs": [{}]},
        {"key": 4, "prompt": "Answer in German.", "instruction_id_list": ["language:response_language"],
         "kwargs": [{"language": "de"}]},
    ]

    def fn(name, *required):
        return {"name": name, "description": "d", "parameters": {"type": "dict", "required": list(required),
                "properties": {p: {"type": "integer", "description": p} for p in required}}}

    def q(text):
        return [[{"role": "user", "content": text}]]

    simple = [{"id": "simple_0", "question": q("s0"), "function": [fn("math.f1", "x")]},
              {"id": "simple_1", "question": q("s1"), "function": [fn("f2", "y")]}]
    simple_ans = [{"id": "simple_0", "ground_truth": [{"math.f1": {"x": [1]}}]},
                  {"id": "simple_1", "ground_truth": [{"f2": {"y": [2]}}]}]
    multiple = [{"id": "multiple_0", "question": q("m0"), "function": [fn("g1", "z"), fn("g2", "z")]},
                {"id": "multiple_1", "question": q("m1"), "function": [fn("h1", "w"), fn("h2", "w")]}]
    multiple_ans = [{"id": "multiple_0", "ground_truth": [{"g1": {"z": [1]}}]},
                    {"id": "multiple_1", "ground_truth": [{"h2": {"w": [1]}}]}]
    for name, rows in (("ifeval", ifeval), ("bfcl_simple", simple), ("bfcl_simple_answers", simple_ans),
                       ("bfcl_multiple", multiple), ("bfcl_multiple_answers", multiple_ans)):
        with open(os.path.join(cache, name + ".jsonl"), "w") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")


def start(label_paths, port=0):
    load_labels(label_paths)
    srv = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv


if __name__ == "__main__":
    extra = [x for x in os.environ.get("MOCK_EXTRA_LABELS", "").split(os.pathsep) if x]
    s = start([os.path.join(HERE, "data", "injury_v1.jsonl")] + extra, int(sys.argv[1]) if len(sys.argv) > 1 else 8000)
    print("mock on", s.server_address)
    threading.Event().wait()
