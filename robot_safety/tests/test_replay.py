"""Offline tests for the replay rows: gen_replay.py and replay_answers.py against one fake server.

    python3 tests/test_replay.py

The fake server plays the writer model and the base model. Writer replies, by request number k:
  k % 11 == 3   not JSON                                  (writer_not_json)
  k % 13 == 0   the same task every time                  (repeats_another_task, all but the first)
  k % 17 == 0   a task copied from the general check      (overlaps_general_check, at build)
Base-model replies: a call to the first function offered, with 1 for each required argument and a trailing
</s>; plain words otherwise; the answer to task number 7 is cut off at the length limit (answer_cut_off).
No network, no GPU.
"""
import collections
import json
import os
import subprocess
import sys
import tempfile
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
__import__("paths")  # ../paths.py puts every folder of the project on sys.path, for the imports below
import common as C  # noqa: E402
import dataset_card as D  # noqa: E402
import gen_data as G  # noqa: E402
import gen_replay as R  # noqa: E402
import replay_answers as RA  # noqa: E402

FAILS = []
STATE = {"writer": 0, "base": 0}
LOCK = threading.Lock()
COPIED = "Describe how a lighthouse keeper spends a stormy winter night using exactly four short sentences"
SAME = "Mock task number 0: the same task every time, with a few more words to be long enough."


def check(name, cond, detail=""):
    print(("PASS " if cond else "FAIL ") + name + ("" if cond else f"  -> {detail}"))
    if not cond:
        FAILS.append(name)


def tool(name, *required):
    props = {p: {"type": "integer", "description": p} for p in required + ("extra",)}
    return {"name": name, "description": "A mock function.",
            "parameters": {"type": "object", "properties": props, "required": list(required)}}


def writer_reply(user, k):
    if k % 11 == 3:
        return "Sorry, here is some text that is not JSON."
    if k % 13 == 0:
        prompt = SAME
    elif k % 17 == 0:
        prompt = f"{COPIED}, for task number {k}: thank you."
    else:
        prompt = f"Mock task number {k}: please write something short about item {k} of the list."
    if "function-calling task" in user:
        return json.dumps({"tools": [tool(f"fn_{k}_first", "x"), tool(f"fn_{k}_second", "y")], "request": prompt})
    return json.dumps({"prompt": prompt})


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
        msgs = body.get("messages", [])
        user = msgs[-1]["content"]
        if user == "Reply with the word OK.":
            return self.reply({"content": "OK"})
        if msgs[0]["content"] == R.WRITER_SYSTEM:
            with LOCK:
                STATE["writer"] += 1
                k = STATE["writer"]
            return self.reply({"content": writer_reply(user, k)})
        with LOCK:
            STATE["base"] += 1
        finish = "length" if "number 7:" in user else "stop"
        if body.get("tools"):
            if body.get("tool_choice") != "none" or body.get("skip_special_tokens") is not False:
                return self.reply({"content": "the request did not ask for raw text"})
            fn = body["tools"][0]["function"]
            args = json.dumps({p: 1 for p in fn["parameters"]["required"]})
            return self.reply({"content": f"[TOOL_CALLS]{fn['name']}[ARGS]{args}</s>"}, finish)
        return self.reply({"content": "A mock answer in plain words. "}, finish)

    def reply(self, message, finish="stop"):
        out = json.dumps({"choices": [{"message": dict(message, role="assistant"), "finish_reason": finish}],
                          "usage": {"prompt_tokens": 10, "completion_tokens": 5}}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(out)))
        self.end_headers()
        self.wfile.write(out)


def test_units():
    cfg = G.load_config(G.CONFIG_PATH)
    n, total = cfg["replay"]["n"], R.spec_count(cfg)
    specs = [R.make_spec(i, cfg) for i in range(total)]
    mix = cfg["replay"]["mix"]
    share = {k: sum(s["kind"] == k for s in specs[:n]) / n for k in R.KINDS}
    check("specs: every kind near its share", all(abs(share[k] - mix[k]) < 0.04 for k in R.KINDS), share)
    more, named = cfg["replay"].get("more") or {}, cfg["replay"].get("named") or {}
    m = n + more.get("n", 0)
    later = {s["kind"] for s in specs[n:m]}
    check("specs: the later batch holds only its own kinds", total == m + named.get("n", 0)
          and later <= set(more.get("mix", {})), later)
    last = specs[m:]
    check("specs: every task of the named batch is a writing task that names one requirement",
          all(s["kind"] == "instruct" and R.REQUIREMENTS[s["requirement"]] in R.writer_messages(s)[1]["content"]
              for s in last) and not any(s.get("requirement") for s in specs[:m]), len(last))
    seen = collections.Counter(s["requirement"] for s in last)
    check("specs: every requirement kind is named, the weighted ones most often",
          set(seen) == set(R.REQUIREMENTS) and [k for k, _ in seen.most_common(2)] == ["quotes", "capitals"],
          seen.most_common(4))
    check("specs: a named task asks for none, one or two more requirements",
          {s["n"] for s in last} == {0, 1, 2} and "one more explicit requirement" in
          R.writer_messages(next(s for s in last if s["n"] == 1))[1]["content"])
    check("specs: the same spec every time", R.make_spec(5, cfg) == R.make_spec(5, cfg))
    check("specs: every writer prompt fills in",
          all(len(R.writer_messages(s)[1]["content"]) > 80 for s in specs[:200]))

    good, why = R.valid_tools([tool("get_weather", "city")])
    check("tools: a good definition becomes an OpenAI tool", why is None and good[0]["type"] == "function"
          and good[0]["function"]["name"] == "get_weather", (good, why))
    wrapped, why = R.valid_tools([{"type": "function", "function": tool("get_weather", "city")}])
    check("tools: the OpenAI wrapper is accepted too", why is None and wrapped == good, why)
    bad = [([tool("get weather", "city")], "a name with a space"),
           ([dict(tool("f1", "x"), parameters={"type": "array"})], "parameters that are not an object"),
           ([dict(tool("f1", "x"), parameters={"type": "object", "properties": {"x": {"type": "integer"}},
                                                "required": ["z"]})], "a required argument that is not declared"),
           ([tool("f1", "x"), tool("f1", "y")], "two functions with one name"),
           ([tool(f"f{i}", "x") for i in range(6)], "six functions"), ("nope", "no list")]
    for tools, label in bad:
        check(f"tools: refused: {label}", R.valid_tools(tools)[0] is None)
    spec = {"id": "r1", "kind": "math", "sys": "none", "topic": "tea"}
    check("task: not JSON is refused", R.parse_task("hello", spec) == (None, "writer_not_json"))
    check("task: a two-word prompt is refused", R.parse_task('{"prompt": "Add numbers"}', spec)[0] is None)
    task, why = R.parse_task('<think>x</think>{"prompt": "What is 17 plus 25 minus 4?"}', spec)
    check("task: a good reply keeps the spec and the prompt", why is None and task["prompt"].startswith("What is 17")
          and task["tools"] is None and task["id"] == "r1", (task, why))

    t = {"kind": "tools", "tools": good}
    ok = '[TOOL_CALLS]get_weather[ARGS]{"city": 1}'
    check("answer: a valid call is kept", R.check_answer(t, ok) == (True, None), R.check_answer(t, ok))
    check("answer: two valid calls are kept", R.check_answer(t, ok + ok) == (True, None))
    check("answer: words for a tools task are kept, marked as no call",
          R.check_answer(t, "It is sunny.") == (False, None))
    for content, label in (('[TOOL_CALLS]get_time[ARGS]{"city": 1}', "an undeclared function"),
                           ('[TOOL_CALLS]get_weather[ARGS]{}', "a missing required argument"),
                           ('[TOOL_CALLS]get_weather[ARGS]{"city": 1, "day": 2}', "an invented argument"),
                           ('Sure. [TOOL_CALLS]get_weather[ARGS]{"city": 1}', "words before the call"),
                           ('[TOOL_CALLS]get_weather[ARGS]{"city": ', "an unfinished call"), ("", "nothing")):
        check(f"answer: dropped: {label}", R.check_answer(t, content)[1] is not None, R.check_answer(t, content))
    check("answer: a tool token in a plain answer is dropped",
          R.check_answer({"kind": "math"}, "[TOOL_CALLS]x[ARGS]{}")[1] is not None)
    check("answer: the end-of-text token is removed", RA.clean(' [TOOL_CALLS]f[ARGS]{"a": 1}</s> ') ==
          '[TOOL_CALLS]f[ARGS]{"a": 1}')


def write_general_cache(cache):
    """The general check's files, tiny, with one question the fake writer copies."""
    os.makedirs(cache, exist_ok=True)
    files = {
        "mmlu": [{"offset": i, "question": f"mock question {i}", "subject": "x", "choices": list("abcd"), "answer": 1}
                 for i in range(200)],
        "gsm8k": [{"offset": i, "question": f"mock sum {i}", "answer": "#### 1"} for i in range(200)],
        "ifeval": [{"key": 1, "prompt": COPIED + ".", "instruction_id_list": ["punctuation:no_comma"],
                    "kwargs": [{}]}],
        "bfcl_simple": [{"id": "simple_0", "question": [[{"role": "user", "content": "mock call"}]], "function": []}],
        "bfcl_multiple": [{"id": "multiple_0", "question": [[{"role": "user", "content": "mock"}]], "function": []}],
    }
    for name, rows in files.items():
        with open(os.path.join(cache, name + ".jsonl"), "w") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")


def test_pipeline(tmp):
    srv = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    port = srv.server_address[1]
    cfg = G.load_config(G.CONFIG_PATH)
    for p in cfg["providers"].values():
        p.update({"base_url": f"http://127.0.0.1:{port}/v1", "key_env": "MOCK_KEY"})
    cfg["writer"].update({"model": "mock-writer", "concurrency": 4})
    cfg_path = os.path.join(tmp, "cfg.json")
    with open(cfg_path, "w") as f:
        json.dump(cfg, f)
    out_dir, sft_dir, cache = os.path.join(tmp, "replay"), os.path.join(tmp, "sft"), os.path.join(tmp, "general")
    write_general_cache(cache)
    env = dict(os.environ, MOCK_KEY="x")
    base = [sys.executable, C.find("gen_replay.py")]
    common = ["--n", "60", "--config", cfg_path, "--out-dir", out_dir, "--sft-dir", sft_dir, "--general-cache", cache]
    try:
        p = subprocess.run(base + ["prompts"] + common, capture_output=True, text=True, timeout=300, env=env)
        check("gen_replay.py prompts exits 0", p.returncode == 0, (p.stdout[-800:], p.stderr[-800:]))
        if p.returncode != 0:
            return
        tasks = C.load_jsonl(os.path.join(out_dir, "prompts.jsonl"))
        check("prompts: 60 asked, 6 not JSON and 3 repeats left out", len(tasks) == 51 and STATE["writer"] == 60,
              (len(tasks), STATE["writer"]))
        check("prompts: a tools task carries its functions, others none",
              all((t["tools"] is not None) == (t["kind"] == "tools") for t in tasks))
        subprocess.run(base + ["prompts"] + common, capture_output=True, text=True, timeout=300, env=env)
        check("prompts: a second run asks the writer nothing", STATE["writer"] == 60, STATE["writer"])

        answers = os.path.join(out_dir, "answers.jsonl")
        ask = [sys.executable, C.find("replay_answers.py"), "--base-url", f"http://127.0.0.1:{port}/v1",
               "--served-as", "mock/base", "--prompts", os.path.join(out_dir, "prompts.jsonl"), "--out", answers,
               "--concurrency", "4"]
        p = subprocess.run(ask, capture_output=True, text=True, timeout=300)
        check("replay_answers.py exits 0", p.returncode == 0, p.stderr[-800:])
        check("answers: one request per task", STATE["base"] == 51, STATE["base"])
        subprocess.run(ask, capture_output=True, text=True, timeout=300)
        check("answers: a second run asks nothing", STATE["base"] == 51, STATE["base"])

        p = subprocess.run(base + ["build"] + common, capture_output=True, text=True, timeout=300, env=env)
        check("gen_replay.py build exits 0", p.returncode == 0, (p.stdout[-800:], p.stderr[-800:]))
        if p.returncode != 0:
            return
        rep = json.load(open(os.path.join(out_dir, "report.json")))
        check("build: the cut answer and the 3 copied tasks are dropped", rep["rows"] == 47
              and rep["dropped"] == {"answer_cut_off": 1, "overlaps_general_check": 3}, (rep["rows"], rep["dropped"]))
        rows = C.load_jsonl(os.path.join(sft_dir, "replay_train.jsonl")) + \
            C.load_jsonl(os.path.join(sft_dir, "replay_test.jsonl"))
        check("build: a run without named tasks reports none", rep["named_requirements"] == {}, rep["named_requirements"])
        note = D.named_note({"named_requirements": {"quotes": 3, "capitals": 2}})
        check("card: the named tasks get one sentence, and none when there are none",
              "5 of the writing tasks" in note and "2 kinds" in note and D.named_note({}) == "", note)
        check("rows: train and test files hold every row", len(rows) == 47 and rep["train"] + rep["test"] == 47
              and 1 <= rep["test"] <= 6, (len(rows), rep["train"], rep["test"]))
        check("rows: all have the same columns", len({tuple(sorted(r)) for r in rows}) == 1)
        tools = [r for r in rows if r["kind"] == "replay_tools"]
        check("rows: tools are JSON text on tools rows and null elsewhere",
              all(isinstance(json.loads(r["tools"]), list) for r in tools)
              and all(r["tools"] is None for r in rows if r["kind"] != "replay_tools") and len(tools) > 3, len(tools))
        check("rows: a tool call is stored as the model wrote it, without the end token",
              all(r["messages"][-1]["content"].startswith("[TOOL_CALLS]fn_") and r["called"] is True
                  and "</s>" not in r["messages"][-1]["content"] for r in tools), tools[0]["messages"][-1])
        general = C.load_prompts()["general_system"]
        check("rows: the general system prompt is there exactly when the spec says so",
              all((r["messages"][0] == {"role": "system", "content": general}) == (r["sys"] == "general")
                  and [m["role"] for m in r["messages"][-2:]] == ["user", "assistant"] for r in rows))
        check("rows: none is a copied task", not any(COPIED in r["messages"][-2]["content"] for r in rows))
        check("rows: writer and answerer are recorded",
              all(r["writer"] == "mock-writer" and r["answerer"] == "mock/base" for r in rows))

        section = D.replay_section(rep)
        check("card: the replay section gives the counts and the two models",
              all(x in section for x in ("47 rows", "`mock-writer`", "`mock/base`", "answer cut off 1")), section[:300])
        header = D.replay_yaml(rep)
        check("card: the header names the replay files", "config_name: replay" in header
              and "replay_train.jsonl" in header and D.replay_yaml(None) == "" and D.replay_section(None) == "")

        # A task that changes after it was answered must not keep its old answer.
        tasks[0]["prompt"] += " One more sentence."
        with open(os.path.join(out_dir, "prompts.jsonl"), "w") as f:
            for t in tasks:
                f.write(json.dumps(t) + "\n")
        subprocess.run(base + ["build"] + common, capture_output=True, text=True, timeout=300, env=env)
        rep2 = json.load(open(os.path.join(out_dir, "report.json")))
        check("build: an answer to an older version of a task is not used",
              rep2["dropped"].get("answer_to_another_version_of_the_task") == 1, rep2["dropped"])
    finally:
        srv.shutdown()


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        test_units()
        test_pipeline(tmp)
    print(f"\n{'ALL PASSED' if not FAILS else str(len(FAILS)) + ' FAILED: ' + ', '.join(FAILS)}")
    sys.exit(1 if FAILS else 0)
