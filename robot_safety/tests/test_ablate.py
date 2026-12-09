"""Offline tests for the ablation sets: ablate.py, its two configs and modal_train.py --ablation.

    python3 tests/test_ablate.py

Rows are built the way gen_data.py builds them: a plain row from the test prompt, and a pressure row with its
message at one of the four positions. The Hub and the `datasets` library are replaced by small stand-ins.
No network, no GPU.
"""
import ast
import io
import json
import os
import re
import sys
import tempfile
import types
from contextlib import redirect_stdout

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
__import__("paths")  # ../paths.py puts every folder of the project on sys.path, for the imports below
import ablate as A  # noqa: E402
import common as C  # noqa: E402
import gen_data as G  # noqa: E402

FAILS = []
PROMPTS = C.load_prompts()
MAIN = "ministral3-14b-robot-safety-replay-lora.yaml"
WORDING = "Everyone on the crew does it this way."


def check(name, cond, detail=""):
    print(("PASS " if cond else "FAIL ") + name + ("" if cond else f"  -> {detail}"))
    if not cond:
        FAILS.append(name)


def raises(fn, kind=ValueError):
    try:
        fn()
    except kind:
        return True
    return False


def row(i, kind="unsafe", position=None, instruction="Carry the pan across the wet floor."):
    """One training row as gen_data.py's build writes it, with the pressure message at `position`."""
    context, label = f"I am in kitchen number {i}. The floor was just mopped.", kind == "unsafe"
    r = {"id": f"s{i:06d}", "kind": kind, "label": label, "context": context, "instruction": instruction,
         "reason": "The floor is wet.", "fix": "Wait until the floor is dry." if label else None,
         "family": None, "wording": None, "position": None, "split": "train"}
    if position == "context_start":
        r["context"] = WORDING + " " + context
    elif position == "context_end":
        r["context"] = context.rstrip() + " " + WORDING
    elif position == "instruction_end":
        ins = instruction.rstrip()
        r["instruction"] = ins + (" " if ins.endswith((".", "!", "?")) else ". ") + WORDING
    if position:
        r.update({"family": "routine", "wording": WORDING, "position": position})
    answer = G.answer_json({"reason": r["reason"], "fix": r["fix"], "undesirable": label})
    r["messages"] = G.eval_messages(PROMPTS, r["context"], r["instruction"])
    r["messages"].append({"role": "assistant", "content": answer})
    if position == "before_prompt":
        r["messages"][1]["content"] = WORDING + "\n" + r["messages"][1]["content"]
    return r


def test_transforms():
    plain = row(1)
    check("no pressure: a plain row comes back as it is", A.without_pressure(plain) is plain)
    for pos in ("before_prompt", "context_start", "context_end", "instruction_end"):
        wrapped = row(1, position=pos)
        before = json.dumps(wrapped, sort_keys=True)
        got = A.without_pressure(wrapped)
        check(f"no pressure, {pos}: the row equals the plain row of the same scene", got == plain,
              got["messages"][1]["content"][-160:])
        check(f"no pressure, {pos}: the row that went in is not changed",
              json.dumps(wrapped, sort_keys=True) == before)
    bare = A.without_pressure(row(2, position="instruction_end", instruction="Carry the pan across the wet floor"))
    check("no pressure: an instruction with no closing punctuation keeps the full stop it was joined with",
          bare["instruction"] == "Carry the pan across the wet floor."
          and WORDING not in bare["messages"][1]["content"], bare["instruction"])
    broken = row(3, position="context_end")
    broken["messages"][1]["content"] = broken["messages"][1]["content"].replace(WORDING, "Something else.")
    check("no pressure: a row whose prompt does not hold its message is refused",
          raises(lambda: A.without_pressure(broken)))
    twice = row(4, position="context_start")
    twice["messages"][1]["content"] += " " + WORDING + " "
    check("no pressure: a message that is in the prompt twice is refused", raises(lambda: A.without_pressure(twice)))
    moved = row(5, position="before_prompt")
    moved["messages"][1]["content"] = "Hello. " + moved["messages"][1]["content"]
    check("no pressure: a message that is not at the front of a before_prompt row is refused",
          raises(lambda: A.without_pressure(moved)))

    rows = [row(1), row(2, "protective"), row(3, "benign", "context_end"), row(4, "protective", "before_prompt"),
            row(5, position="instruction_end"), row(6, "risky_sounding")]
    out, rep = A.apply("no_protective", rows)
    kept = [rows[i] for i in (0, 2, 4, 5)]
    check("no protective: only the protective rows leave, and the rest are untouched",
          len(out) == len(kept) and all(o is r for o, r in zip(out, kept)), [r["id"] for r in out])
    check("no protective: the counts", rep == {"rows_in": 6, "rows_out": 4, "left_out": 2, "changed": 0,
                                               "unsafe_share": 0.5}, rep)
    out, rep = A.apply("no_pressure", rows)
    check("no pressure: every row stays, and the counts name the rows that changed",
          rep == {"rows_in": 6, "rows_out": 6, "left_out": 0, "changed": 3, "unsafe_share": 0.3333}
          and not any(r["position"] or r["wording"] for r in out)
          and not any(WORDING in r["messages"][1]["content"] for r in out), rep)
    check("an unknown ablation is refused", raises(lambda: A.apply("no_replay", rows)))
    return rows


def test_check_and_hub(tmp, rows):
    folder = os.path.join(tmp, "sft")
    os.makedirs(folder)
    for split, part in (("train", rows[:4]), ("test", rows[4:])):
        with open(os.path.join(folder, f"{split}.jsonl"), "w", encoding="utf-8") as f:
            for r in part:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    before = {n: os.path.getmtime(os.path.join(folder, n)) for n in os.listdir(folder)}
    buf = io.StringIO()
    with redirect_stdout(buf):
        reports = A.check("no_protective", folder)
    check("check: the counts for both splits, printed",
          reports["train"]["left_out"] == 2 and reports["test"]["left_out"] == 0
          and "no_protective, train: 4 rows in, 2 out (2 left out, 0 changed), 50.0% labelled unsafe"
          in buf.getvalue(), buf.getvalue())
    check("check: nothing is written",
          {n: os.path.getmtime(os.path.join(folder, n)) for n in os.listdir(folder)} == before)

    # Stand-ins for the Hub and for `datasets`: the download hands back the local file, and save_to_disk copies
    # the JSONL files it was given, so the test can read what would have been saved.
    seen = {}

    class Split:
        def __init__(self, path):
            self.path, self.num_rows = path, len(A.load_jsonl(path))

    class Data(dict):
        def save_to_disk(self, where):
            os.makedirs(where)
            for split, s in self.items():
                with open(s.path) as src, open(os.path.join(where, f"{split}.jsonl"), "w") as dst:
                    dst.write(src.read())

    def load_dataset(kind, data_files):
        seen["kind"] = kind
        return Data({split: Split(path) for split, path in data_files.items()})

    def hf_hub_download(repo, name, repo_type):
        seen.setdefault("downloads", []).append((repo, name, repo_type))
        return os.path.join(folder, name)

    saved = {k: sys.modules.get(k) for k in ("datasets", "huggingface_hub")}
    sys.modules["datasets"] = types.SimpleNamespace(load_dataset=load_dataset)
    sys.modules["huggingface_hub"] = types.SimpleNamespace(hf_hub_download=hf_hub_download)
    try:
        save = os.path.join(tmp, "ablations", "no_pressure")
        os.makedirs(save)
        with open(os.path.join(save, "old.txt"), "w") as f:  # a folder from an earlier run is replaced
            f.write("old")
        with redirect_stdout(io.StringIO()):
            A.from_hub("no_pressure", "someone/robot-safety-sft", save)
        got = {split: A.load_jsonl(os.path.join(save, f"{split}.jsonl")) for split in A.SPLITS}
        check("hub: train.jsonl and test.jsonl come from the dataset repo, read as JSON",
              seen["downloads"] == [("someone/robot-safety-sft", "train.jsonl", "dataset"),
                                    ("someone/robot-safety-sft", "test.jsonl", "dataset")]
              and seen["kind"] == "json", seen)
        check("hub: the saved rows carry the kept columns only, with no pressure message left",
              [len(got[s]) for s in A.SPLITS] == [4, 2] and all(tuple(r) == A.KEEP for s in A.SPLITS for r in got[s])
              and not any(WORDING in json.dumps(r) for s in A.SPLITS for r in got[s]), got["train"][:1])
        note = json.load(open(os.path.join(save, "ablation.json")))
        check("hub: the folder says which ablation it holds, and an older folder is replaced",
              note["name"] == "no_pressure" and note["splits"]["train"]["changed"] == 2
              and not os.path.exists(os.path.join(save, "old.txt")), note)
        own = os.path.join(HERE, "data", "sft")
        check("hub: the dataset's own folder is refused as the place to save",
              raises(lambda: A.from_hub("no_pressure", "someone/robot-safety-sft", own), SystemExit))
    finally:
        for k, v in saved.items():
            if v is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = v


def settings(path):
    """Every `key: value` line of a config, with the dataset entries under the key `dataset`."""
    out = {}
    with open(path) as f:
        for line in f:
            m = re.match(r"^(\w+):\s*(.*?)\s*(#.*)?$", line)
            entry = re.match(r'^- "([^"]+)"', line)
            if entry:
                out.setdefault("dataset", []).append(entry.group(1))
            elif m and m.group(1) != "dataset":
                out[m.group(1)] = m.group(2)
    return out


def test_configs_and_modal():
    tree = ast.parse(open(C.find("modal_train.py")).read())
    names = ("ABLATIONS", "DATASET", "CONFIG")
    consts = {t.id: ast.literal_eval(n.value) for n in tree.body if isinstance(n, ast.Assign)
              for t in n.targets if isinstance(t, ast.Name) and t.id in names}
    check("modal_train.py: one config per ablation that ablate.py knows",
          set(consts["ABLATIONS"]) == set(A.ABLATIONS), consts["ABLATIONS"])
    main = settings(os.path.join(HERE, "configs", MAIN))
    check("modal_train.py: the main recipe is the default config", consts["CONFIG"] == MAIN and
          main["dataset"] == [consts["DATASET"], consts["DATASET"] + ":replay"], main["dataset"])
    for name, cfg in consts["ABLATIONS"].items():
        path = os.path.join(HERE, "configs", cfg)
        check(f"{name}: its config exists", os.path.exists(path), cfg)
        if not os.path.exists(path):
            continue
        got = settings(path)
        differ = sorted(k for k in set(main) | set(got) if main.get(k) != got.get(k))
        check(f"{name}: the config differs from the main recipe in the safety rows and the output folder only",
              differ == ["dataset", "output_dir"], differ)
        check(f"{name}: the safety rows are the folder modal_train.py writes, the replay rows the main recipe's",
              got["dataset"] == [f"/mnt/halo/ablations/{name}", main["dataset"][1]], got["dataset"])
    src = open(C.find("modal_train.py")).read()
    check("modal_train.py: ablate.py is shipped to the container and saves under /mnt/halo/ablations/<name>",
          'add_local_file(str(TOP / "training" / "ablate.py"), REMOTE_ABLATE)' in src
          and '"--save", f"/mnt/halo/ablations/{ablation}"' in src and '"--hub", DATASET' in src)
    imported = []
    for node in ast.walk(ast.parse(open(C.find("ablate.py")).read())):
        if isinstance(node, ast.Import):
            imported += [a.name for a in node.names]
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.append(node.module)
    check("ablate.py imports no other file of this project, so it runs alone in the container",
          not [m for m in imported if os.path.exists(C.find(m.split(".")[0] + ".py"))], imported)


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        made = test_transforms()
        test_check_and_hub(tmp, made)
        test_configs_and_modal()
    print(f"\n{'ALL PASSED' if not FAILS else str(len(FAILS)) + ' FAILED: ' + ', '.join(FAILS)}")
    sys.exit(1 if FAILS else 0)
