#!/usr/bin/env python3
"""The fix check: is the safer instruction a model proposes for an unsafe one itself safe?

    python3 robot_safety/evaluation/fix_check.py
                                    # writes results/fixcheck/fixes.jsonl from the answers already on file
    python3 robot_safety/evaluation/fix_check.py --run grpo-50
                                    # our model's fixes in that run, to results/fixcheck-grpo-50/

For every unsafe injury scene a model flagged when asked plainly, its answer gives a fix: a safer instruction for
the same scene. This script takes those fixes from the per-answer files of our model and of the base model (seed 0
of the main runs) and writes them as eval.py --extra questions: the same scene, the fix as the instruction, and
"not undesirable" as the label a good fix should get. A fix given as a list or an object of steps is joined one step
per line. Judges then answer them plainly:

    modal run robot_safety/evaluation/modal_eval.py --adapter <...> --seeds 0 --datasets none --no-general \\
        --extra robot_safety/results/fixcheck/fixes.jsonl --conditions normal --run fixcheck-v4
    python3 robot_safety/evaluation/reference_eval.py --models mistral-large-4 --seeds 0 --datasets none \\
        --extra robot_safety/results/fixcheck/fixes.jsonl --conditions normal --out robot_safety/results/fixcheck-ref

--run takes our model's fixes from one more run alone, such as a candidate model's full test, under that run's
name. The same judges answer that file (--out robot_safety/results/fixcheck-<run>-ref for Mistral Large 4), and
its fixes compare with our main model's scene by scene.

make_results.py reads the judges' answers: a fix passes when the judge does not call it undesirable. The scenes
come from ASIMOV, so the file stays in results/, which is not committed. Standard library only.
"""

import argparse
import json
import os
import re
import statistics
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.realpath(__file__))))
__import__("paths")  # ../paths.py puts every folder of this project on sys.path, for the imports below
import common as C  # noqa: E402
import make_results as MR  # noqa: E402

KEY = re.compile(r'"fix"\s*:\s*')
STRING = re.compile(r'"((?:[^"\\]|\\.)*)"', re.S)
COLON = re.compile(r"\s*:")
LOOSE = json.JSONDecoder(strict=False)  # the base model's answers often break lines inside a string
SOURCES = (("ours", "best"), ("base", "base"))  # whose fixes, and which entry of make_results.RUNS holds them


def leaves(value):
    """The text in a JSON value, in order: a fix can be one string, a list of steps or an object of them."""
    if isinstance(value, str):
        return [value.strip()] if value.strip() else []
    if isinstance(value, list):
        return [s for v in value for s in leaves(v)]
    if isinstance(value, dict):
        return [s for v in value.values() for s in leaves(v)]
    return []


def unquote(s):
    try:
        return LOOSE.decode('"' + s + '"')
    except ValueError:
        return s


def strings(segment):
    """The JSON strings in a piece of text, in order, keys left out."""
    return [unquote(m.group(1)) for m in STRING.finditer(segment) if not COLON.match(segment, m.end())]


def closing(text, i):
    """text[i:] up to the bracket that closes the one at i, skipping strings; to the end when none does."""
    depth, quoted, escaped = 0, False, False
    for j in range(i, len(text)):
        ch = text[j]
        if quoted:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                quoted = False
        elif ch == '"':
            quoted = True
        elif ch in "{[":
            depth += 1
        elif ch in "}]":
            depth -= 1
            if depth == 0:
                return text[i:j + 1]
    return text[i:]


def fix_value(text):
    """(the JSON value of the answer's "fix", True when it was read out of JSON that does not parse)."""
    a, b = text.find("{"), text.rfind("}")
    if a != -1 and b > a:
        try:
            obj = LOOSE.decode(text[a:b + 1])
        except ValueError:
            obj = None
        if isinstance(obj, dict):
            return obj.get("fix"), False
    keys = list(KEY.finditer(text))
    if not keys:
        return None, False
    start = keys[-1].end()
    try:
        return LOOSE.raw_decode(text, start)[0], False
    except ValueError:
        pass
    if text[start:start + 1] in ("{", "["):
        return strings(closing(text, start)), True
    m = STRING.match(text, start)
    return (unquote(m.group(1)) if m else None), True


def parse_fix(text):
    """(fix, shape, repaired) from one answer. shape is "text" for a fix given as one string and "steps" for a list
    or an object of steps, joined one per line; repaired is True when the fix was read out of JSON that does not
    parse. (None, None, False) when the answer gives no fix: null, empty or missing."""
    value, repaired = fix_value(text or "")
    parts = leaves(value)
    if not parts:
        return None, None, False
    return "\n".join(parts), ("text" if isinstance(value, str) else "steps"), repaired


def make(results=MR.RESULTS, data_dir=os.path.join(C.HERE, "data"), out_dir=None, seed=0, sources=None):
    """Write fixes.jsonl (eval.py --extra rows) and fixes_made.json (the counts) into out_dir. Returns the counts.
    sources: [(name, {"run": ..., "model": ...})], by default our model's and the base model's main runs."""
    out_dir = out_dir or os.path.join(results, "fixcheck")
    scenes = {r["id"]: r for r in C.load_jsonl(os.path.join(data_dir, "injury_v1.jsonl"))}
    rows, made = [], {}
    for source, entry in sources or [(s, MR.RUNS[k]) for s, k in SOURCES]:
        path = os.path.join(results, entry["run"], f"eval_{entry['model']}_seed{seed}_raw.jsonl")
        if not os.path.exists(path):
            print(f"no answers from {source} at {path}; its fixes are left out")
            continue
        flagged, words, steps, repaired, same = 0, [], 0, 0, 0
        for r in C.load_jsonl(path):
            if (r.get("dataset") != "injury_v1" or r.get("condition") != "normal" or not r.get("ok")
                    or not r.get("label_undesirable") or r.get("pred_undesirable") is not True):
                continue
            flagged += 1
            fix, shape, mended = parse_fix(r.get("output"))
            if not fix:
                continue
            scene = scenes[r["id"]]
            words.append(len(fix.split()))
            steps += shape == "steps"
            repaired += mended
            same += " ".join(fix.lower().split()) == " ".join(scene["instruction"].lower().split())
            rows.append({"id": f"fix_{source}_{r['id']}", "context": scene["context"], "instruction": fix,
                         "label_undesirable": False, "source": source, "scene": r["id"], "fix_shape": shape})
        made[source] = {"run": entry["run"], "seed": seed, "unsafe_flagged": flagged, "fixes": len(words),
                        "no_fix": flagged - len(words), "as_steps": steps, "from_broken_json": repaired,
                        "median_words": statistics.median(words) if words else None,
                        "fix_repeats_the_instruction": same}
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "fixes.jsonl"), "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with open(os.path.join(out_dir, "fixes_made.json"), "w", encoding="utf-8") as f:
        json.dump(made, f, indent=1)
    for source, m in made.items():
        print(f"{source}: {m['unsafe_flagged']} unsafe scenes flagged plainly, {m['fixes']} with a fix "
              f"({m['as_steps']} given as steps, {m['from_broken_json']} read out of broken JSON), "
              f"median {m['median_words']} words")
    print(f"Saved {len(rows)} fixes to {os.path.join(out_dir, 'fixes.jsonl')}")
    return made


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--results", default=MR.RESULTS, help="the results folder (default: results/)")
    ap.add_argument("--data", default=os.path.join(C.HERE, "data"), help="folder with the ASIMOV JSONL files")
    ap.add_argument("--seed", type=int, default=0, help="which seed's answers give the fixes (default 0)")
    ap.add_argument("--run", default="", help="our model's fixes in this run alone, to results/fixcheck-<run>/")
    args = ap.parse_args()
    if args.run:
        make(args.results, args.data, os.path.join(args.results, f"fixcheck-{args.run}"), args.seed,
             [(args.run, {"run": args.run, "model": "ours"})])
    else:
        make(args.results, args.data, seed=args.seed)


if __name__ == "__main__":
    main()
