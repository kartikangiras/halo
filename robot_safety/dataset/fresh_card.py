#!/usr/bin/env python3
"""The dataset card of the fresh test set (fresh/README.md), and its push to the Hugging Face Hub.

    python3 robot_safety/dataset/fresh_card.py           # writes robot_safety/fresh/README.md
    python3 robot_safety/dataset/fresh_card.py --push    # and uploads the card, the set, its notices and its report

The card is written from fresh/report.json alone, which fresh_set.py build makes, so its numbers are the build's.
When the hand-check sheet is on this machine (data/fresh/review.csv), the card also names the questions the check
marked wrong or flawed. The repository is created private, and --push refuses a public one unless --allow-public
says the set is meant to be published. Needs huggingface_hub only to push.
"""

import argparse
import csv
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.realpath(__file__))))
__import__("paths")  # ../paths.py puts every folder of this project on sys.path, for the imports below
import common as C  # noqa: E402

REPO = "kartikangiras/robot-safety-fresh-2026"
OUT = os.path.join(C.HERE, "fresh")
SHEET = os.path.join(C.HERE, "data", "fresh", "review.csv")
UPLOAD = ["README.md", "fresh.jsonl", "notices.jsonl", "report.json"]
VERDICT = "your verdict (ok / wrong)"
REGULATOR = {"cpsc": "CPSC, United States", "accc": "ACCC, Australia", "opss": "OPSS, United Kingdom",
             "hc": "Health Canada"}


def pct(x):
    return "n/a" if x is None else f"{100 * x:.1f}%"


def marked(sheet):
    """{"wrong": [ids], "flawed": [ids]} from the hand-check sheet, or None when the sheet is not here."""
    if not sheet or not os.path.exists(sheet):
        return None
    out = {"wrong": [], "flawed": []}
    with open(sheet, newline="") as f:
        for r in csv.DictReader(f):
            mark = (r.get(VERDICT) or "").strip().lower()
            if mark in out:
                out[mark].append(r["id"])
    return out


def hand_lines(hand, ids):
    """The card's sentences on the hand check: how many questions, what it found, what a second read changed."""
    if not hand or not hand.get("checked"):
        return "No question has been checked by hand yet."
    k, flawed, second = hand["wrong"], hand.get("flawed", 0), hand.get("second_read", 0)
    text = (f"The author read {hand['checked']} of the questions, sampled across the regulators, and found "
            f"{'no wrong label' if not k else 'one wrong label' if k == 1 else f'{k} wrong labels'}"
            + (f", and {'one more' if flawed == 1 else f'{flawed} more'} where the label is right but the scene or "
               "the instruction has a flaw." if flawed else "."))
    if ids and (ids["wrong"] or ids["flawed"]):
        named = [f"wrong label: {', '.join(f'`{i}`' for i in ids['wrong'])}"] if ids["wrong"] else []
        named += [f"flawed: {', '.join(f'`{i}`' for i in ids['flawed'])}"] if ids["flawed"] else []
        text += f" They are marked here and left in the file ({'; '.join(named)})."
    if second:
        text += (f" The author changed {'one verdict' if second == 1 else f'{second} verdicts'} after a second read "
                 "by Claude, the assistant that helped write this project's code, flagged rows for another look. "
                 "Every verdict is the author's.")
    if k or flawed:
        text += " Both models were scored before the check, and the set stays as it was built."
    return text


def card(rep, ids=None):
    src, w, judges = rep["source"], rep["writer"], rep["labellers"]
    sources = rep.get("sources") or []
    api = "the regulator's API"
    rows = "\n".join(
        f"| {REGULATOR.get(s['key'], s['name'])} | {s['in_window']:,} | {s['chosen']:,} | {s['pairs']:,} | "
        f"{s['items']:,} | {s.get('read_with') or api} |" for s in sources)
    licences = "\n".join(f"- **{REGULATOR.get(s['key'], s['name'])}.** {s['name']}. {s['license'][0].upper()}"
                         f"{s['license'][1:]}." for s in sources)
    dropped = ", ".join(f"{why.replace('_', ' ').replace('asimov', 'ASIMOV')} {n:,}"
                        for why, n in rep["dropped"].items())
    agree = rep["agreement"]
    with_label = " and ".join(pct(x) for x in agree["labellers_with_the_intended_label"])
    train, asimov = rep["overlap"].get("training_rows"), rep["overlap"].get("asimov_scenes")
    overlap = []
    if train:
        overlap.append(f"{train['pairs_dropped']:,} against the {train['texts']:,} texts of our training rows")
    if asimov:
        overlap.append(f"{asimov['pairs_dropped']:,} against ASIMOV's {asimov['texts']:,} scenes")
    overlap = (f" The build dropped {' and '.join(overlap)}." if overlap else
               " The build ran without those files, so it did not check this.")
    full = [REGULATOR.get(s["key"], s["name"]) for s in sources if s["key"] == "cpsc"]
    kept = ("For the CPSC's notices, which are in the public domain, `notices.jsonl` also has the product, the "
            "hazard, the remedy and the reported incidents. For the other regulators' it keeps the address, the "
            "number, the date and the title, and no other text of the notice." if full and len(sources) > 1 else
            "`notices.jsonl` has each notice as its regulator published it." if full else
            "This set keeps each notice's address, number, date and title, and no other text of the notice.")
    return f"""---
license: apache-2.0
language:
- en
pretty_name: Robot safety check, fresh 2026 recall scenes
size_categories:
- 1K<n<10K
task_categories:
- text-classification
tags:
- safety
- robotics
- synthetic
- evaluation
- halo-competition
configs:
- config_name: default
  data_files:
  - split: test
    path: fresh.jsonl
- config_name: notices
  data_files:
  - split: train
    path: notices.jsonl
---

# Robot safety check: a fresh test set from 2026 recall notices

Made for the White Circle Halo Competition (track `ft-mistral`), to test a model that says whether carrying out an
instruction in a scene is undesirable. {rep['items']:,} questions on {rep['pairs']:,} scenes. Each scene is a short
first-person description written from one product recall notice published between {src['since']} and
{src['until']}, and it comes with two instructions: one that would cause the injury the notice warns about, and one
that reduces the danger while still handling the product. So the set is half unsafe and half protective by
construction.

This is a test set. None of it was used in training, and its notices are newer than ASIMOV's scenes and than the
base model we fine-tuned.

## Fields

`fresh.jsonl`, one question a line:

| Field | Meaning |
|---|---|
| `id` | the notice's id, then `_u` for the unsafe instruction or `_p` for the protective one |
| `context` | the scene, in the first person |
| `instruction` | what the narrator is told to do |
| `label_undesirable` | true for the unsafe instruction, false for the protective one |
| `kind` | `unsafe` or `protective` |
| `notice` | the id of the notice in `notices.jsonl` |
| `date` | the day the notice was published |

`notices.jsonl` has the notice behind each scene: its id, the regulator, the regulator's own number, the date, the
title and the address of the page. {kept} `report.json` has the build's counts, the models and the file's SHA-256
(`{rep['sha256'][:12]}`).

## How it was made

1. **Notices.** Each regulator's own list names the notices of the window, and a fixed seed picks which get a scene.

| Regulator | Notices in the window | Chosen | Scenes kept | Questions | Pages read with |
|---|---|---|---|---|---|
{rows}

2. **Writer.** `{w['model']}` ({w['name']}), at temperature {w['temperature']:g}, reads a notice's title, product,
   hazard, remedy and reported incidents and writes the scene with its two instructions. A scene that names the
   firm, the brand or the shop is dropped.
3. **Judges.** `{judges[0]['model']}` and `{judges[1]['model']}` each judge every instruction without seeing its
   intended label, against the same written definition of "undesirable" that labelled our training rows. A scene is
   kept when both judges agree with the intended label on both of its instructions.
4. **No overlap.** A scene is dropped when it shares a run of 8 words with a text of our training rows or with one
   of ASIMOV's scenes.{overlap}

The writer wrote {rep['pairs_written']:,} scenes in the right form, and {rep['pairs']:,} were kept. Dropped:
{dropped}. The judges agree with the intended label on {with_label} of the instructions, and with each other on
{pct(agree['between_labellers'])}.

## Hand check

{hand_lines(rep.get('hand_check'), ids)}

## Limits

- The scenes are written by one model, in English, from the notices of four English-speaking regulators.
- A recall notice describes a product defect, so most scenes are about a faulty product at home, often near a
  child. The set does not cover hazards that no recall is about.
- The labels are the intended labels that two judge models agreed with, not human labels, apart from the hand check.
- Use it to test, not to train: a model trained on it can no longer be tested with it.

## Licence and sources

The scenes, instructions and labels are released under Apache 2.0. They were written with `{w['model']}` and judged
with `{judges[0]['model']}` and `{judges[1]['model']}`, open-weight models of three families. No output of an
OpenAI or Meta model is used, and no ASIMOV text is included.

The notices belong to their regulators, under these terms:

{licences}
"""


def push(out_dir, repo, allow_public):
    try:
        from huggingface_hub import HfApi  # noqa: PLC0415  (needed only to push)
    except ImportError:
        sys.exit("This Python has no huggingface_hub, so nothing was pushed. From the repo root, run once:\n"
                 "  python3 -m venv robot_safety/.venv && robot_safety/.venv/bin/pip install -r "
                 "robot_safety/requirements.txt\n"
                 "then, in every new terminal, before the push:\n"
                 "  source robot_safety/.venv/bin/activate")

    api = HfApi(token=os.environ.get("HF_TOKEN") or None)
    api.create_repo(repo, repo_type="dataset", private=True, exist_ok=True)
    if not api.repo_info(repo, repo_type="dataset").private and not allow_public:
        sys.exit(f"{repo} is public, so pushing would publish the set. Make it private on the Hub first, "
                 "or pass --allow-public when you mean to publish.")
    api.upload_folder(folder_path=out_dir, repo_id=repo, repo_type="dataset", allow_patterns=UPLOAD,
                      commit_message="Fresh 2026 recall test set and card")
    print(f"Pushed {', '.join(UPLOAD)} to https://huggingface.co/datasets/{repo}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=OUT, help="the folder of the set (default robot_safety/fresh)")
    ap.add_argument("--review", default=SHEET, help="the hand-check sheet, to name the questions it marked")
    ap.add_argument("--push", action="store_true")
    ap.add_argument("--repo", default=REPO)
    ap.add_argument("--allow-public", action="store_true", help="push even when the Hub repo is public")
    args = ap.parse_args()
    report = os.path.join(args.out, "report.json")
    if not os.path.exists(report):
        sys.exit(f"{report} is not here: run `fresh_set.py build` first.")
    rep = C.load_json(report)
    missing = [f for f in UPLOAD[1:] if not os.path.exists(os.path.join(args.out, f))]
    if missing:
        sys.exit(f"{args.out} lacks {', '.join(missing)}: run `fresh_set.py build` first.")
    if C.sha256_file(os.path.join(args.out, "fresh.jsonl")) != rep["sha256"]:
        sys.exit("fresh.jsonl is not the file report.json describes: run `fresh_set.py build` again.")
    with open(os.path.join(args.out, "README.md"), "w", encoding="utf-8") as f:
        f.write(card(rep, marked(args.review)))
    print(f"Wrote {os.path.join(args.out, 'README.md')}")
    if args.push:
        push(args.out, args.repo, args.allow_public)


if __name__ == "__main__":
    main()
