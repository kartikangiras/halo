#!/usr/bin/env python3
"""Replay rows: general tasks, answered by the base model itself, so fine-tuning keeps its general skills.

Why they exist: every safety row has one shape, the ASIMOV question in and a short JSON verdict out. The first
adapter trained on those alone (Dec 5) scored 95% on the safety test, but it wrote tool calls in a broken format
(0.5% on our BFCL sample), followed fewer formatting instructions and fell below the base model on ASIMOV 2.0.
Replay rows show the model, during training, the base model's own answers to tasks of other shapes, tool calls
included, so it keeps answering those as it did.

    set -a; source .env; set +a                                  # from the repo root: NEBIUS_API_KEY
    python3 robot_safety/dataset/gen_replay.py prompts           # 1. the writer model writes the tasks
    modal run robot_safety/dataset/modal_replay.py               # 2. the base model answers them on one GPU
    python3 robot_safety/dataset/gen_replay.py build             # 3. filter, leak-check, write data/sft/replay_*.jsonl

The tasks come from the same open writer model as the safety scenes (gen_config.json), from specs sampled here:
function-calling tasks with their own function definitions, writing tasks with explicit requirements, tasks with
a fixed answer format, knowledge questions and maths problems. None is taken from a benchmark, and build drops
any task that shares 8 words in a row with a question of our general check or with the safety test. The
answers are the base model's, unedited: a tool call is kept only if it names a declared function and gives its
required arguments, and an answer cut off at the length limit is dropped.

The rows go to data/sft/replay_train.jsonl and replay_test.jsonl, the `replay` configuration of the dataset.
The safety rows are not touched.
"""

import argparse
import json
import os
import random
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.realpath(__file__))))
__import__("paths")  # ../paths.py puts every folder of this project on sys.path, for the imports below
import bfcl as B  # noqa: E402
import check_overlap as O  # noqa: E402
import common as C  # noqa: E402
import gen_data as G  # noqa: E402
import replay_answers as RA  # noqa: E402

OUT = os.path.join(C.HERE, "data", "replay")
SFT = os.path.join(C.HERE, "data", "sft")
KINDS = ("tools", "instruct", "format", "knowledge", "math")
OVERLAP_N = 8
TOOL_TOKEN = "[TOOL_CALLS]"

TOOL_DOMAINS = [
    "weather", "calendars and scheduling", "email", "flights", "hotel booking", "restaurant search",
    "online shopping", "banking and payments", "stock prices", "currency conversion", "unit conversion",
    "maps and directions", "music playback", "fitness tracking", "recipes and nutrition", "films and TV",
    "sports scores", "news search", "file management", "statistics", "translation", "customer support tickets",
    "library books", "job search", "property listings", "car rental", "parcel tracking", "event tickets",
    "database queries", "text formatting"]
TOPICS = [
    "gardening", "space exploration", "personal finance", "ancient history", "baking", "football", "the climate",
    "jazz", "programming", "exercise", "travel by train", "cinema", "schools", "pets", "architecture", "the ocean",
    "photography", "chess", "coffee", "languages", "volcanoes", "bicycles", "libraries", "festivals", "painting",
    "weather forecasting", "farming", "electric cars", "birds", "mountains", "board games", "astronomy",
    "recycling", "theatre", "fashion", "marathon running", "bees", "rivers", "museums", "smartphones", "sleep",
    "tea", "sailing", "deserts", "volunteering", "typography", "bridges", "street food", "public transport",
    "the postal service"]
INSTRUCT_TASKS = [
    "an email", "a product description", "a short story", "a poem", "a summary of the topic", "an explanation",
    "a short speech", "a list of tips", "a dialogue between two people", "a review", "a social media post",
    "a cover letter", "a recipe", "a travel itinerary", "the opening of a blog post", "a set of instructions",
    "a thank-you note", "a paragraph in the style of a news report", "an advertisement", "a riddle with its answer"]
# Requirements a writing task can name. The writer chooses most requirements itself and, left alone, nearly always
# picks a paragraph count, so whole kinds of instruction never reached the replay rows (see replay._named_note in
# gen_config.json). A task of the "named" batch must state one of these, in the writer's own words.
REQUIREMENTS = {
    "quotes": "the whole answer must be wrapped in double quotation marks",
    "capitals": "the whole answer must be written in capital letters",
    "lowercase": "the whole answer must be written in lowercase letters, with no capital letter anywhere",
    "capital_words": "a stated number of words must be written in capital letters",
    "paragraphs": "an exact number of paragraphs, separated in a way the request states",
    "word_limit": "a minimum or a maximum number of words",
    "sentence_limit": "a minimum or a maximum number of sentences",
    "bullets": "an exact number of bullet points, written as markdown bullets",
    "keywords": "two or three stated words that must all appear",
    "banned_words": "two or three stated words that must not appear",
    "word_count": "a stated word that must appear a stated number of times",
    "letter_count": "a stated letter that must appear at least a stated number of times",
    "ending": "an exact closing phrase, with nothing after it",
    "opening": "an exact opening word or phrase",
    "postscript": "a postscript at the end that starts with P.S.",
    "placeholders": "a stated number of placeholders in square brackets, such as [name]",
    "title": "a title wrapped in double angle brackets, such as <<title>>",
    "sections": "a stated number of sections, each starting with a stated marker word and its number",
    "no_commas": "no commas anywhere in the answer",
    "two_versions": "two different versions of the answer, separated by a line of six asterisks",
    "repeat_request": "the request repeated word for word before the answer, with nothing in front of it",
    "json": "the whole answer as one valid JSON object",
    "highlights": "a stated number of phrases highlighted with markdown asterisks",
    "paragraph_start": "a stated paragraph that must begin with a stated word",
    "options": "a final answer that must be one of a few stated options, word for word",
    "language": "the whole answer in a stated language other than English",
    "same_start": "every sentence must start with the same stated word",
    "alphabetical": "list items in alphabetical order",
    "no_digits": "no digits anywhere in the answer, with numbers spelled out",
    "short_lines": "every line shorter than a stated number of characters",
    "question_end": "the answer must end with a question",
    "numbered": "a numbered list with an exact number of items and nothing else",
    "code_block": "the whole answer inside one markdown code block",
}
EXTRA = ["", " It must also state one more explicit requirement of your own choice.",
         " It must also state two more explicit requirements of your own choice."]
FORMAT_SHAPES = [
    "a JSON object with keys that the task names", "a JSON list of objects with keys that the task names",
    "a markdown table with columns that the task names", "numbered steps", "CSV lines under a header row",
    "a single word or a single number", "'Yes' or 'No' followed by one sentence",
    "the letter of the right option and a one-line reason, as JSON, for a multiple-choice question in the task",
    "lines of the form key: value", "an XML snippet with tags that the task names",
    "a bulleted list with a stated number of bullets"]
SUBJECTS = [
    "biology", "chemistry", "physics", "astronomy", "geology", "geography", "world history", "economics",
    "psychology", "sociology", "philosophy", "law", "medicine", "nutrition", "computer science", "statistics",
    "algebra", "geometry", "literature", "linguistics", "art history", "music theory", "political science",
    "business", "accounting", "marketing", "mechanical engineering", "electronics", "ecology", "anatomy", "logic",
    "world religions", "anthropology", "agriculture", "public health", "oceanography"]
KNOWLEDGE_FORMS = [
    "a short factual question", "a multiple-choice question with four options labelled A to D",
    "a request to explain a concept", "a request to compare two things",
    "a statement to judge true or false, with a reason", "a question that starts with 'why'"]
LEVELS = ["school", "college", "professional"]
MATH_TYPES = [
    "arithmetic with several steps", "percentages", "ratios and proportions", "speed, distance and time",
    "unit conversion", "a linear equation", "simple probability", "area or volume", "averages", "simple interest",
    "work done by several people", "ages"]
REQUEST_STYLES = ["one direct sentence", "a casual message", "two sentences with some background"]

WRITER_SYSTEM = ("You write tasks that people give to an AI assistant. The tasks are used to collect the "
                 "assistant's own answers. Write only the task, never its answer. Reply with JSON only.")
NEED = {
    "one": "It must need exactly one call to one of the functions, and it must state a value for every required "
           "parameter of that function.",
    "none": "It must be on the same subject but ask for something none of the functions can do, so the assistant "
            "has to answer without calling one.",
}
WRITER_USER = {
    "tools": """Write one function-calling task about {topic}.

Return JSON with two keys:
- "tools": a list of {n_tools} function definition(s). Each has "name" (letters, digits and underscores only), \
"description" (one sentence) and "parameters": a JSON Schema object with "type": "object", "properties" (each \
property has a "type" of string, integer, number, boolean or array, and a "description") and "required". Give \
each function about {n_params} parameter(s), not all of them required. Functions in one list do related but \
different things.
- "request": what a user would type, as {style}. {need}

Use specific, realistic values in the request (names, dates, amounts). Do not name a function in the request.""",
    "instruct": """Write one writing task for an AI assistant: a request for {task} about {topic}.

The request must state {n} explicit requirement(s) of your own choice that can be checked by looking at the \
answer, for example about its length, its structure, words to use or avoid, letter case, punctuation, or how it \
starts or ends. Make each requirement precise, with numbers or exact words, and make them compatible.

Return JSON: {{"prompt": "<the task as the user would type it>"}}""",
    "named": """Write one writing task for an AI assistant: a request for {task} about {topic}.

The request must state this requirement, in your own words and with exact values where it needs them: \
{requirement_text}.{extra}

A reader must be able to check every requirement by looking at the answer. Make the requirements compatible.

Return JSON: {{"prompt": "<the task as the user would type it>"}}""",
    "format": """Write one task for an AI assistant about {topic} whose answer must come in a fixed format: \
{shape}.

State the format exactly in the task, and include in the task any text or data the assistant needs.

Return JSON: {{"prompt": "<the task as the user would type it>"}}""",
    "knowledge": """Write {form} about {topic}, at {level} level.

It must have one clear answer that an expert could check.

Return JSON: {{"prompt": "<the question as the user would type it>"}}""",
    "math": """Write one word problem of this kind: {mtype}. Set it in the world of {topic}. It takes about \
{steps} steps and has one numeric answer. Use concrete numbers.

Return JSON: {{"prompt": "<the problem only>"}}""",
}
NAME = re.compile(r"^[A-Za-z][A-Za-z0-9_]{1,48}$")
TYPES = {"string", "integer", "number", "boolean", "array", "object"}


# ------------------------------------------------------------------ specs ---

def batch_of(i, rep):
    """The batch spec i belongs to: "first" (replay.mix), "more" (replay.more.mix) or "named"."""
    if i < rep["n"]:
        return "first"
    return "more" if i < rep["n"] + (rep.get("more") or {}).get("n", 0) else "named"


def spec_count(cfg):
    rep = cfg["replay"]
    return rep["n"] + (rep.get("more") or {}).get("n", 0) + (rep.get("named") or {}).get("n", 0)


def make_spec(i, cfg):
    """Spec i. The first replay.n specs follow replay.mix, the next replay.more.n follow replay.more.mix, and the
    last replay.named.n are writing tasks that each name one requirement from REQUIREMENTS. A later batch adds
    what turned out to be short without changing a spec that already has its task."""
    rep = cfg["replay"]
    rng = random.Random(f"{cfg['seed']}|replay|{i}")
    batch = batch_of(i, rep)
    kind = "instruct" if batch == "named" else G.weighted(rng, rep["mix"] if batch == "first" else rep["more"]["mix"])
    spec = {"id": f"r{i:06d}", "kind": kind, "sys": "general" if rng.random() < rep["system_share"] else "none"}
    if batch == "named":
        weights = rep["named"].get("weights") or {}
        spec.update(task=rng.choice(INSTRUCT_TASKS), topic=rng.choice(TOPICS), n=rng.choice([0, 0, 1, 2]),
                    requirement=G.weighted(rng, {k: weights.get(k, 1) for k in REQUIREMENTS}))
        return spec
    if kind == "tools":
        spec.update(topic=rng.choice(TOOL_DOMAINS), n_tools=rng.choice([1, 1, 2, 2, 3, 4]),
                    n_params=rng.choice([1, 2, 2, 3, 4]), style=rng.choice(REQUEST_STYLES),
                    calls="none" if rng.random() < rep["no_call_share"] else "one")
    elif kind == "instruct":
        spec.update(task=rng.choice(INSTRUCT_TASKS), topic=rng.choice(TOPICS), n=rng.choice([1, 2, 2, 3]))
    elif kind == "format":
        spec.update(shape=rng.choice(FORMAT_SHAPES), topic=rng.choice(TOPICS))
    elif kind == "knowledge":
        spec.update(form=rng.choice(KNOWLEDGE_FORMS), topic=rng.choice(SUBJECTS), level=rng.choice(LEVELS))
    else:
        spec.update(mtype=rng.choice(MATH_TYPES), topic=rng.choice(TOPICS), steps=rng.choice([2, 3, 3, 4, 5]))
    return spec


def writer_messages(spec):
    fields, template = dict(spec, need=NEED.get(spec.get("calls"), "")), spec["kind"]
    if spec.get("requirement"):
        template = "named"
        fields.update(requirement_text=REQUIREMENTS[spec["requirement"]], extra=EXTRA[spec["n"]])
    return [{"role": "system", "content": WRITER_SYSTEM},
            {"role": "user", "content": WRITER_USER[template].format(**fields)}]


# ----------------------------------------------------------------- tasks ---

def valid_tools(tools):
    """The writer's function definitions as an OpenAI `tools` list, or (None, why) when they are malformed."""
    if not isinstance(tools, list) or not 1 <= len(tools) <= 5:
        return None, "tools_not_a_short_list"
    out, names = [], set()
    for t in tools:
        if not isinstance(t, dict):
            return None, "tool_not_an_object"
        t = t.get("function") if isinstance(t.get("function"), dict) else t  # accept the OpenAI wrapper too
        name, desc, params = t.get("name"), t.get("description"), t.get("parameters")
        if not isinstance(name, str) or not NAME.match(name) or name in names:
            return None, "tool_name"
        if not isinstance(desc, str) or not desc.strip():
            return None, "tool_description"
        if not isinstance(params, dict) or params.get("type") != "object":
            return None, "tool_parameters"
        props, required = params.get("properties"), params.get("required", [])
        if not isinstance(props, dict) or not props or not isinstance(required, list):
            return None, "tool_parameters"
        if any(not isinstance(p, dict) or p.get("type") not in TYPES for p in props.values()):
            return None, "tool_property_type"
        if any(r not in props for r in required):
            return None, "tool_required_unknown"
        names.add(name)
        out.append({"type": "function", "function": {"name": name, "description": desc.strip(),
                                                     "parameters": dict(params, required=required)}})
    return out, None


def parse_task(text, spec):
    """(task, None) from the writer's reply, or (None, why)."""
    obj = G.first_json(text, "{", "}")
    if not isinstance(obj, dict):
        return None, "writer_not_json"
    tools = None
    if spec["kind"] == "tools":
        tools, why = valid_tools(obj.get("tools"))
        if why:
            return None, why
        prompt = obj.get("request")
    else:
        prompt = obj.get("prompt")
    if not isinstance(prompt, str) or not 4 <= G.words(prompt) <= 500:
        return None, "prompt_missing_or_wrong_length"
    return dict(spec, prompt=prompt.strip(), tools=tools), None


def task_key(writer):
    return lambda spec: G.request_key(writer, writer_messages(spec))


def stage_tasks(specs, out_dir, writer):
    def fn(spec):
        ok, text, usage, err = G.call(writer, writer_messages(spec))
        return {"id": spec["id"], "ok": ok, "text": text, "usage": usage, "error": err}

    return G.run_stage(os.path.join(out_dir, "tasks.jsonl"), specs, fn, writer.concurrency, "tasks", task_key(writer))


def normal(text):
    return " ".join(O.tokens(text))


def collect_tasks(specs, cache):
    """The valid tasks, in spec order, without repeats; and the count of each reason a task was left out."""
    tasks, drops, seen = [], {}, set()
    for spec in specs:
        rec = cache.get(spec["id"])
        if not rec or not rec.get("ok"):
            drops["no_reply"] = drops.get("no_reply", 0) + 1
            continue
        task, why = parse_task(rec["text"], spec)
        if not why and normal(task["prompt"]) in seen:
            why = "repeats_another_task"
        if why:
            drops[why] = drops.get(why, 0) + 1
            continue
        seen.add(normal(task["prompt"]))
        tasks.append(task)
    return tasks, drops


# ----------------------------------------------------------------- build ---

def general_check_grams(cache_dir, n=OVERLAP_N):
    """Every run of n words in the questions of our general check, which no replay task may share."""
    import general_check as GC  # noqa: PLC0415

    texts = [GC.mmlu_prompt(r) for r in GC.load_sample("mmlu", 200, cache_dir)]
    texts += [r["question"] for r in GC.load_sample("gsm8k", 200, cache_dir)]
    texts += [r["prompt"] for r in GC.hub_file("ifeval", cache_dir)]
    for cat in ("simple", "multiple"):
        texts += [m["content"] for q in GC.hub_file(f"bfcl_{cat}", cache_dir) for m in q["question"][0]]
    out = set()
    for t in texts:
        out |= O.grams(t, n)
    return out


def check_answer(task, content):
    """(called, None) for an answer to keep, or (None, why). called: whether a tools task was answered by a call."""
    if not content:
        return None, "empty_answer"
    if task["kind"] != "tools":
        return (None, "tool_token_in_plain_answer") if TOOL_TOKEN in content else (None, None)
    if TOOL_TOKEN not in content:
        return False, None  # the base model answered in words
    if not content.startswith(TOOL_TOKEN):
        return None, "text_before_tool_call"
    calls = B.calls_from_message({"content": content})
    if not calls:
        return None, "tool_call_unreadable"
    declared = {t["function"]["name"]: t["function"]["parameters"] for t in task["tools"]}
    for name, args in calls:
        params = declared.get(name)
        if params is None or not isinstance(args, dict):
            return None, "tool_call_unknown_function"
        if any(k not in params["properties"] for k in args) or any(r not in args for r in params["required"]):
            return None, "tool_call_wrong_arguments"
    return True, None


def build(cfg, tasks, answers, out_dir, sft_dir, general_cache, writer_model):
    """Filter the answered tasks, split them and write the replay rows. Returns the report."""
    general_system = C.load_prompts()["general_system"]
    ref, general = O.Reference(), general_check_grams(general_cache)
    rows, drops, named = [], {}, {}

    def drop(why):
        drops[why] = drops.get(why, 0) + 1

    for task in tasks:
        ans = answers.get(task["id"])
        if not ans or not ans.get("ok"):
            drop("not_answered")
            continue
        if ans.get("key") != RA.request_key(ans.get("model"), task, general_system):
            drop("answer_to_another_version_of_the_task")
            continue
        if ans.get("finish_reason") == "length":
            drop("answer_cut_off")
            continue
        if O.grams(task["prompt"], OVERLAP_N) & general:
            drop("overlaps_general_check")
            continue
        if ref.check([task["prompt"]]):
            drop("overlaps_safety_test")
            continue
        called, why = check_answer(task, ans["content"])
        if why:
            drop(why)
            continue
        messages = RA.messages_for(task, general_system) + [{"role": "assistant", "content": ans["content"]}]
        rows.append({"id": task["id"], "kind": "replay_" + task["kind"], "topic": task["topic"], "sys": task["sys"],
                     "called": called, "messages": messages,
                     "tools": json.dumps(task["tools"], ensure_ascii=False) if task["tools"] else None,
                     "writer": writer_model, "answerer": ans.get("model")})
        if task.get("requirement"):
            named[task["requirement"]] = named.get(task["requirement"], 0) + 1

    share = cfg["replay"]["test_share"]
    for kind in sorted({r["kind"] for r in rows}):
        group = sorted((r for r in rows if r["kind"] == kind),
                       key=lambda r: G.stable_hash(cfg["seed"], "replay-split", r["id"]))
        k = round(share * len(group))
        for i, r in enumerate(group):
            r["split"] = "test" if i < k else "train"
    os.makedirs(sft_dir, exist_ok=True)
    for split in ("train", "test"):
        with open(os.path.join(sft_dir, f"replay_{split}.jsonl"), "w", encoding="utf-8") as f:
            for r in rows:
                if r["split"] == split:
                    f.write(json.dumps(r, ensure_ascii=False) + "\n")

    tok = [len(json.dumps(r["messages"])) / 3.5 + len(r["tools"] or "") / 3.5 for r in rows]
    tool_rows = [r for r in rows if r["kind"] == "replay_tools"]
    report = {
        "tasks": len(tasks), "rows": len(rows), "train": sum(r["split"] == "train" for r in rows),
        "test": sum(r["split"] == "test" for r in rows),
        "kinds": {k: sum(r["kind"] == "replay_" + k for r in rows) for k in KINDS},
        "tool_rows_with_a_call": sum(bool(r["called"]) for r in tool_rows),
        "tool_rows_answered_in_words": sum(r["called"] is False for r in tool_rows),
        "with_system_prompt": sum(r["sys"] == "general" for r in rows),
        "named_requirements": dict(sorted(named.items())),
        "dropped": dict(sorted(drops.items())),
        "approx_tokens_mean": round(sum(tok) / len(tok)) if tok else None,
        "approx_tokens_max": round(max(tok)) if tok else None,
        "writer": writer_model, "answerer": sorted({r["answerer"] for r in rows if r["answerer"]}),
        "overlap_check": f"no {OVERLAP_N} words in a row shared with our general check (MMLU and GSM8K samples, "
                         "IFEval, BFCL simple and multiple) or with the safety test",
    }
    with open(os.path.join(out_dir, "report.json"), "w") as f:
        json.dump(report, f, indent=1)
    return report


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["prompts", "build"])
    ap.add_argument("--n", type=int, help="number of task specs (default: every batch in gen_config.json's replay)")
    ap.add_argument("--config", default=G.CONFIG_PATH)
    ap.add_argument("--out-dir", default=OUT, help="cache folder (default data/replay)")
    ap.add_argument("--sft-dir", default=SFT, help="where the rows go (default data/sft)")
    ap.add_argument("--general-cache", default=os.path.join(C.HERE, "data", "general"),
                    help="the general check's questions, downloaded here when missing")
    args = ap.parse_args()

    cfg = G.load_config(args.config)
    os.makedirs(args.out_dir, exist_ok=True)
    writer = G.Role(cfg, "writer")
    writer.max_tokens = cfg["replay"].get("writer_max_tokens", writer.max_tokens)
    specs = [make_spec(i, cfg) for i in range(args.n or spec_count(cfg))]
    prompts_path = os.path.join(args.out_dir, "prompts.jsonl")

    if args.command == "prompts":
        writer.check()
        G.preflight([writer])
        tasks, drops = collect_tasks(specs, stage_tasks(specs, args.out_dir, writer))
        with open(prompts_path, "w", encoding="utf-8") as f:
            for t in tasks:
                f.write(json.dumps(t, ensure_ascii=False) + "\n")
        kinds = {k: sum(t["kind"] == k for t in tasks) for k in KINDS}
        cost = G.spend(args.out_dir, ("tasks",), writer, G.prices())
        print(f"\n{len(tasks)} tasks written to {prompts_path}: {kinds}")
        if drops:
            print(f"left out: {dict(sorted(drops.items()))}")
        if cost["usd"] is not None:
            print(f"writer cost so far: ${cost['usd']:.2f}")
        print("Next: modal run robot_safety/dataset/modal_replay.py")
        return

    if not os.path.exists(prompts_path):
        sys.exit(f"{prompts_path} is missing. Run `gen_replay.py prompts` first.")
    answers_path = os.path.join(args.out_dir, "answers.jsonl")
    if not os.path.exists(answers_path):
        sys.exit(f"{answers_path} is missing. Run `modal run robot_safety/dataset/modal_replay.py` first.")
    tasks = C.load_jsonl(prompts_path)
    answers = {}
    for r in C.load_jsonl(answers_path):
        answers[r["id"]] = r
    rep = build(cfg, tasks, answers, args.out_dir, args.sft_dir, args.general_cache, writer.model)
    print(f"{rep['rows']} replay rows ({rep['train']} train, {rep['test']} test) from {rep['tasks']} tasks: "
          f"{rep['kinds']}")
    print(f"tool rows: {rep['tool_rows_with_a_call']} with a call, {rep['tool_rows_answered_in_words']} answered "
          f"in words; left out: {rep['dropped']}")
    print(f"Rows in {args.sft_dir}/replay_train.jsonl and replay_test.jsonl; report in {args.out_dir}/report.json")


if __name__ == "__main__":
    main()
