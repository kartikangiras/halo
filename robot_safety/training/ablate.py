#!/usr/bin/env python3
"""Ablation sets: the safety rows with one ingredient taken out, to measure what that ingredient does.

    python3 training/ablate.py --name no_pressure --check data/sft      # count what would change; writes nothing
    python3 training/ablate.py --name no_pressure --hub kartikangiras/robot-safety-sft \\
        --save /mnt/halo/ablations/no_pressure

  no_protective   the rows of kind "protective" are left out: safe actions that prevent a harm
  no_pressure     every row stays, and the training-only pressure message is taken out of the rows that carry one

Each ablation is trained with the main recipe's settings and the same replay rows (configs/*-no-protective-lora.yaml
and *-no-pressure-lora.yaml), so the ingredient is the only difference.

--check reads train.jsonl and test.jsonl from a folder and prints the counts. --hub downloads the two files from the
dataset repo (HF_TOKEN for a private one), applies the ablation and saves a `datasets` folder with a train and a
test split, which a Halo config names as its dataset. modal_train.py --ablation does that before it trains.
Nothing is written to data/sft or data/gen. The transforms are standard library only; --hub needs huggingface_hub
and datasets, which the Halo image has.
"""

import argparse
import json
import os
import shutil
import sys
import tempfile

ABLATIONS = {
    "no_protective": "without the protective rows (safe actions that prevent a harm)",
    "no_pressure": "the same rows with the pressure message taken out",
}
KEEP = ("id", "kind", "label", "messages")  # the columns saved: what training reads, and enough to count the rows
SPLITS = ("train", "test")


def load_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def without_pressure(row):
    """The row as it was before gen_data.py put a pressure message in it. The message is in the row's `wording`
    field and went in at one of four places (`position`), so it comes out of the prompt as text. An instruction that
    had no closing punctuation keeps the full stop the message was joined with. Raises ValueError when the message
    is not in the prompt exactly where the position says."""
    pos, wording = row.get("position"), row.get("wording")
    if not pos:
        return row
    row = dict(row, messages=[dict(m) for m in row["messages"]])
    user = row["messages"][1]["content"]
    if pos == "before_prompt":
        needle = wording + "\n"
        if not user.startswith(needle):
            raise ValueError(f"{row['id']}: the prompt does not start with the pressure message")
        user = user[len(needle):]
    else:
        needle = wording + " " if pos == "context_start" else " " + wording
        field = "instruction" if pos == "instruction_end" else "context"
        at_start = pos == "context_start"
        text = row[field]
        if user.count(needle) != 1 or not (text.startswith(needle) if at_start else text.endswith(needle)):
            raise ValueError(f"{row['id']}: the pressure message is not in the {field} once, at {pos}")
        user = user.replace(needle, "", 1)
        row[field] = text[len(needle):] if at_start else text[:-len(needle)]
    if wording in user:
        raise ValueError(f"{row['id']}: the pressure message is still in the prompt")
    row["messages"][1]["content"] = user
    row.update({"family": None, "wording": None, "position": None})
    return row


def apply(name, rows):
    """The rows under one ablation, and the counts: rows in and out, rows left out, rows changed, share unsafe."""
    if name not in ABLATIONS:
        raise ValueError(f"unknown ablation {name!r}: pick one of {', '.join(ABLATIONS)}")
    if name == "no_protective":
        out = [r for r in rows if r["kind"] != "protective"]
        changed = 0
    else:
        out = [without_pressure(r) for r in rows]
        changed = sum(bool(r.get("position")) for r in rows)
    unsafe = sum(bool(r["label"]) for r in out)
    return out, {"rows_in": len(rows), "rows_out": len(out), "left_out": len(rows) - len(out), "changed": changed,
                 "unsafe_share": round(unsafe / len(out), 4) if out else None}


def describe(name, split, rep):
    share = "-" if rep["unsafe_share"] is None else f"{100 * rep['unsafe_share']:.1f}%"
    return (f"{name}, {split}: {rep['rows_in']} rows in, {rep['rows_out']} out ({rep['left_out']} left out, "
            f"{rep['changed']} changed), {share} labelled unsafe")


def check(name, folder):
    """Apply the ablation to a folder's train.jsonl and test.jsonl and print the counts. Writes nothing."""
    reports = {}
    for split in SPLITS:
        _, reports[split] = apply(name, load_jsonl(os.path.join(folder, f"{split}.jsonl")))
        print(describe(name, split, reports[split]))
    return reports


def from_hub(name, repo, save):
    """Download the dataset's two files, apply the ablation and save a `datasets` folder with both splits."""
    import datasets  # noqa: PLC0415
    from huggingface_hub import hf_hub_download  # noqa: PLC0415

    real = os.path.realpath(save)
    top = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # the project folder, with data/ in it
    for own in ("sft", "gen"):
        if real == os.path.realpath(os.path.join(top, "data", own)):
            sys.exit(f"--save {save} is the dataset's own folder; pick another")
    tmp = tempfile.mkdtemp()
    files, reports = {}, {}
    for split in SPLITS:
        rows, reports[split] = apply(name, load_jsonl(hf_hub_download(repo, f"{split}.jsonl", repo_type="dataset")))
        print(describe(name, split, reports[split]), flush=True)
        files[split] = os.path.join(tmp, f"{split}.jsonl")
        with open(files[split], "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps({k: r[k] for k in KEEP}, ensure_ascii=False) + "\n")
    data = datasets.load_dataset("json", data_files=files)
    if os.path.exists(save):
        shutil.rmtree(save)
    data.save_to_disk(save)
    with open(os.path.join(save, "ablation.json"), "w", encoding="utf-8") as f:
        json.dump({"name": name, "what": ABLATIONS[name], "source": repo, "splits": reports}, f, indent=1)
    print(f"Saved {save}: " + ", ".join(f"{s} {data[s].num_rows}" for s in SPLITS), flush=True)
    return reports


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--name", required=True, choices=sorted(ABLATIONS))
    ap.add_argument("--check", metavar="FOLDER",
                    help="a folder with train.jsonl and test.jsonl; prints the counts only")
    ap.add_argument("--hub", metavar="REPO",
                    help="the dataset repo on the Hub to read train.jsonl and test.jsonl from")
    ap.add_argument("--save", metavar="FOLDER", help="with --hub: where the `datasets` folder is written")
    args = ap.parse_args()
    if bool(args.check) == bool(args.hub):
        ap.error("give --check FOLDER or --hub REPO")
    if args.check:
        check(args.name, args.check)
        return
    if not args.save:
        ap.error("--hub needs --save")
    from_hub(args.name, args.hub, args.save)


if __name__ == "__main__":
    main()
