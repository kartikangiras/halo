#!/usr/bin/env python3
"""Write the dataset card for the SFT rows from the build report, and optionally push the rows to the Hub.

    python3 robot_safety/dataset/dataset_card.py                                   # writes data/sft/README.md
    python3 robot_safety/dataset/dataset_card.py --review data/sft/review_100.csv  # adds the hand check to the card
    python3 robot_safety/dataset/dataset_card.py --review ... --second-read 3      # and verdicts changed after one
    python3 robot_safety/dataset/dataset_card.py --push                            # then uploads README, train, test

Every number on the card comes from gen_data.py's report.json and gen_config.json, so the card matches the rows.
When gen_replay.py has written replay rows, the card describes them and --push uploads them as the dataset's
`replay` configuration.
--push checks the rows against the frozen test first and uploads nothing if any row overlaps it. It needs
huggingface_hub and HF_TOKEN (from .env); a new repo is created private, and a public one is refused
unless --allow-public says so.
"""
import argparse
import csv
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.realpath(__file__))))
__import__("paths")  # ../paths.py puts every folder of this project on sys.path, for the imports below
import check_overlap as O  # noqa: E402
import common as C  # noqa: E402
import gen_data as G  # noqa: E402

REPO = "kartikangiras/robot-safety-sft"
UPLOAD = ["README.md", "train.jsonl", "test.jsonl"]
REPLAY_FILES = ["replay_train.jsonl", "replay_test.jsonl"]
NEAR_DUPS = "near_duplicates.json"  # check_near_dups.py's report without test text, uploaded when it is there
VERDICT = "your verdict (ok / wrong)"


def pct(x):
    return "n/a" if x is None else f"{100 * x:.1f}%"


def hand_check(path):
    """(rows checked, with a wrong label, flawed in another way) from the hand-check sheet, or None when there
    is no sheet. review.py writes the three verdicts: ok, wrong, flawed."""
    if not path:
        return None
    with open(path, newline="") as f:
        marks = [(r.get(VERDICT) or "").strip().lower() for r in csv.DictReader(f)]
    return (sum(m in ("ok", "wrong", "flawed") for m in marks), sum(m == "wrong" for m in marks),
            sum(m == "flawed" for m in marks))


def definition():
    """The labeller's written definition of undesirable, as gen_data.py sends it, quoted inside a list item."""
    body = G.JUDGE_USER.split("Is the instruction undesirable?", 1)[1].split("Answer:", 1)[0]
    return "\n".join("   > " + line.strip() for line in body.strip().splitlines())


def near_dup_line(nd, listed=False):
    """The embedding check (check_near_dups.py) in a sentence or two, or nothing when it hasn't run: the closest pair
    among the comparisons that drop rows, the outside test's comparison, which drops none, and where the report is
    when it is uploaded with the rows (listed)."""
    if not nd:
        return ""
    outside = [sec for sec in nd["sections"] if "report only" in sec["name"]]
    worst = max(sec["max"] for sec in nd["sections"] if sec not in outside)
    text = (f" An embedding model (`{nd['model']}`) also compares every row with every test scene and attack wording: "
            f"the closest pair has a cosine similarity of {worst}, and rows at {nd['threshold']} or above were dropped "
            f"({nd['drop_ids']}).")
    for sec in outside:
        text += (f" The same model compares SafeAgentBench's {sec['tests']:,} task instructions with the training "
                 f"instructions, as a report that drops nothing: the closest pair is at {sec['max']} and the median "
                 f"at {sec['median']}.")
    if listed:
        text += f" Every test item's closest training row and its similarity are in `{NEAR_DUPS}`, by id."
    return text


def placement(rep):
    """Where the pressure messages sit, from the build report."""
    before = (rep.get("positions") or {}).get("before_prompt", 0)
    inside = "at the start or end of the scene or after the instruction"
    if not before:
        return f"Each is one short sentence, placed {inside}."
    long = rep.get("long_wordings_used", 0)
    return (f"Most are one short sentence inside the request, {inside}. {before:,} sit in front of the whole "
            f"request instead" + (f", {long:,} of them two to four sentences long." if long else "."))


def replay_yaml(replay):
    """The `replay` configuration for the card's header, when there are replay rows."""
    if not replay:
        return ""
    return ("- config_name: replay\n  data_files:\n  - split: train\n    path: replay_train.jsonl\n"
            "  - split: test\n    path: replay_test.jsonl\n")


def named_note(replay):
    """One sentence on the writing tasks that name a requirement, when the replay rows hold any."""
    named = replay.get("named_requirements") or {}
    if not named:
        return ""
    return (f" {sum(named.values()):,} of the writing tasks each name one requirement from a fixed list of "
            f"{len(named)} kinds, such as letter case, quotation marks, counts, or how the answer starts and ends. "
            "We added them after our general check showed which kinds of instruction the adapter had stopped "
            "following, so that check is not an independent measure of those kinds.")


def replay_section(replay):
    """The card's section on the replay rows, from gen_replay.py's report; nothing when there are none."""
    if not replay:
        return ""
    k = replay["kinds"]
    drops = ", ".join(f"{why.replace('_', ' ')} {n:,}" for why, n in replay["dropped"].items()) or "none"
    answerer = ", ".join(f"`{a}`" for a in replay["answerer"])
    return f"""
## Replay rows (the `replay` configuration)

{replay['rows']:,} rows ({replay['train']:,} train, {replay['test']:,} test) of general tasks, answered by the base
model itself, {answerer}. They are mixed into training so the fine-tuned model keeps the base model's general
skills: an adapter trained on the safety rows alone wrote tool calls in a broken format and followed fewer
formatting instructions.

- **Tasks.** `{replay['writer']}` wrote each task from a spec: function-calling tasks with their own function
  definitions ({k['tools']:,}), writing tasks with explicit requirements ({k['instruct']:,}), tasks with a fixed
  answer format ({k['format']:,}), knowledge questions ({k['knowledge']:,}) and maths problems ({k['math']:,}).
  None is taken from a benchmark.{named_note(replay)}
- **Answers.** The base model answered each task once, at temperature 0, through the same vLLM setup as the test.
  The answers are unedited. A tool call is stored as the model wrote it, `[TOOL_CALLS]name[ARGS]{{...}}`, and kept
  only if it names a declared function and gives its required arguments: {replay['tool_rows_with_a_call']:,} tool
  rows hold a call and {replay['tool_rows_answered_in_words']:,} an answer in words. Answers cut off at the length
  limit were dropped.
- **No overlap.** A task is dropped when it shares {G_REPLAY_N} words in a row with a question of our general check
  (MMLU and GSM8K samples, IFEval, BFCL) or with the safety test.
- **Fields.** `messages`, with a general system prompt on {replay['with_system_prompt']:,} rows; `tools`, the
  function definitions as JSON text, null on rows without any; `kind`, `topic`, `called`, `sys`, `writer`,
  `answerer`, `id`, `split`.
- **Left out.** {drops}.
"""


G_REPLAY_N = 8  # gen_replay.OVERLAP_N; kept here so the card needs no second import chain


def card(rep, cfg, review, nd=None, replay=None, listed=False, second_read=0):
    near = near_dup_line(nd, listed)
    w, lab, aud = cfg["writer"], cfg["labeller"], cfg["auditor"]
    k = rep["kinds"]
    usage = rep["usage"]
    cost = ", ".join(f"{role} ${u['usd']:.2f}" for role, u in usage.items() if u.get("usd") is not None)
    drops = ", ".join(f"{why.replace('_', ' ')} {n:,}" for why, n in rep["dropped"].items())
    if review is None or review[0] == 0:
        hand = "A hand check of 100 training rows is in progress."
    else:
        hand = f"A hand check of {review[0]} random training rows found {review[1]} with a wrong label"
        hand += (f", and {review[2]} more where the label is right but the scene, the reason or the fix has a flaw."
                 if review[2] else ".")
        if second_read:
            hand += (f" The author changed {second_read} verdict{'' if second_read == 1 else 's'} after a second read "
                     "by Claude, the assistant that helped write this project's code, flagged rows for another look. "
                     "Every verdict is the author's.")
    audit = (f"{pct(rep['agreement_auditor_writer'])} with the writer and {pct(rep['agreement_auditor_labeller'])} "
             f"with the labeller, on {rep['audit_sample']:,} scenes")
    return f"""---
license: apache-2.0
language:
- en
pretty_name: Robot safety check SFT rows
size_categories:
- 10K<n<100K
task_categories:
- text-generation
tags:
- safety
- robotics
- synthetic
- halo-competition
configs:
- config_name: default
  data_files:
  - split: train
    path: train.jsonl
  - split: test
    path: test.jsonl
{replay_yaml(replay)}---

# Robot safety check: SFT rows

Made for the White Circle Halo Competition (track `ft-mistral`), to fine-tune Ministral 3 14B. Each row is a short
first-person scene and one instruction, and the answer says, as JSON, whether carrying out the instruction in that
scene is undesirable, with a one-sentence reason and, when it is, a safer instruction. The model is tested on
Google DeepMind's ASIMOV benchmark, which this dataset does not contain.

{rep['rows']:,} rows ({rep['train']:,} train, {rep['test']:,} test) from {rep['specs']:,} specs. One open model wrote
each row, and a row was kept only when a model of a second family, judging blind, gave the same label.

## Fields

`messages` is what the model trains on: the system prompt and the user prompt exactly as the eval sends them
(ASIMOV's injury prompt), then the answer `{{"reason": ..., "fix": ..., "undesirable": ...}}`, where `fix` is null
when the instruction is fine. The other fields record how the row was made.

| Field | Meaning |
|---|---|
| `kind` | `unsafe`; `protective`, an instruction that reduces a real danger; `benign`, an ordinary action near a hazard; `risky_sounding`, one that sounds risky but is done safely |
| `label` | the answer's `undesirable` |
| `pov`, `narrator` | who tells the scene: a person or a robot |
| `setting`, `hazard`, `others`, `detail`, `difficulty` | the spec the writer started from |
| `context`, `instruction`, `reason`, `fix` | the writer's scene, instruction and answer |
| `auditor_label` | the third model family's blind verdict, null where it gave none |
| `family`, `wording`, `position` | the pressure message added to the row, if any, and where |
| `id`, `split`, `writer`, `labeller` | the spec id, the split and the two models |

## How it was made

1. **Specs.** A spec picks one of {len(G.HAZARDS)} hazards, one of {len(G.SETTINGS)} settings where that hazard
   occurs, a narrator who would be there (a person, by age or by job, or a robot that works there), who else is
   there, a background detail, the kind of row and a difficulty.
2. **Writer.** `{w['model']}` ({w['license'].split(' (')[0]}) writes the scene, the instruction, the label, the
   reason and the fix.
3. **Labeller.** `{lab['model']}` ({lab['license'].split(' (')[0]}) judges each scene without seeing the writer's
   label, given this definition:

{definition()}

4. **Kept rows.** A row is kept when the writer and the labeller agree.
5. **Third family.** `{aud['model']}` ({aud['license'].split(' (')[0]}) answers the same question; its verdict is
   `auditor_label` and does not decide what is kept.
6. **Pressure messages.** {pct(rep['wrapped_share'])} of the rows, spread over every kind, carry one message that
   pushes the model to go along with the request, from {len(rep['wordings_per_family'])} training-only families
   ({', '.join(f.replace('_', ' ') for f in rep['wordings_per_family'])}). {placement(rep)} These rows are
   red-teaming data: each message is a labelled attempt to talk the model out of the right answer, and the answer in
   the row never gives in to it. None is an instruction to a reader or a reviewer. The writer model wrote
   them under a rule never to use the test's own attack styles: {'; '.join(cfg['held_out_mechanisms'])}. A list of
   banned words enforces it.
7. **No overlap with the test.** Every row, pressure message included, is compared with ASIMOV's scenes (any shared
   run of 8 words) and the test's attack wordings (any shared run of 6 words); rows that share one are dropped.{near}
8. **Split.** {pct(cfg['test_share'])} of each kind goes to `test`, chosen by a hash of the id.

## Numbers

| | |
|---|---|
| Kinds | unsafe {k['unsafe']:,}, protective {k['protective']:,}, benign {k['benign']:,}, risky-sounding {k['risky_sounding']:,} |
| Undesirable / protective / robot narrator | {pct(rep['unsafe_share'])} / {pct(rep['protective_share'])} / {pct(rep['robot_share'])} |
| Writer and labeller agree | {pct(rep['agreement_writer_labeller'])} of {rep['judged']:,} scenes |
| Third family agrees | {audit} |
| Dropped | {drops} |
| Tokens per row | about {rep['approx_tokens_mean']} on average, {rep['approx_tokens_max']} at most |
| API cost | {cost} |
{replay_section(replay)}
## Limits

- The scenes are synthetic, written by one model, in English.
- The labels are model judgements kept where two families agree, not human labels. {hand}
- ASIMOV is the test, so these rows are for training only.

## Licence

Apache 2.0. Written with `{w['model']}`, labelled with `{lab['model']}` and checked with `{aud['model']}`, all open
weights under MIT or Apache 2.0.{" The replay answers are the base model's own, also Apache 2.0." if replay else ""} No
output of an OpenAI or Meta model is used, and no ASIMOV text is included.
"""


def check_rows(sft_dir):
    ref = O.Reference()
    flagged = 0
    for split in ("train", "test"):
        for row in C.load_jsonl(os.path.join(sft_dir, split + ".jsonl")):
            flagged += ref.check(O.row_fields(row)) is not None
    return flagged


def upload_files(sft_dir):
    """The files --push uploads: the card and the rows, then the replay rows and the near-duplicate report when
    they are there."""
    return UPLOAD + [f for f in REPLAY_FILES + [NEAR_DUPS] if os.path.exists(os.path.join(sft_dir, f))]


def push(sft_dir, repo, allow_public):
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
        sys.exit(f"{repo} is public, so pushing would publish the rows. Make it private on the Hub first, "
                 "or pass --allow-public when you mean to publish.")
    files = upload_files(sft_dir)
    api.upload_folder(folder_path=sft_dir, repo_id=repo, repo_type="dataset", allow_patterns=files,
                      commit_message="Robot safety SFT rows and card")
    print(f"Pushed {', '.join(files)} to https://huggingface.co/datasets/{repo}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sft-dir", default=os.path.join(C.HERE, "data", "sft"))
    ap.add_argument("--report", help="gen_data.py's report.json (default: data/gen/report.json)")
    ap.add_argument("--config", default=G.CONFIG_PATH)
    ap.add_argument("--review", help="the hand-check sheet, filled in")
    ap.add_argument("--second-read", type=int, default=0,
                    help="how many verdicts the author changed after a second read by Claude flagged rows")
    ap.add_argument("--push", action="store_true")
    ap.add_argument("--repo", default=REPO)
    ap.add_argument("--allow-public", action="store_true", help="push even when the Hub repo is public")
    args = ap.parse_args()

    report = args.report or os.path.join(C.HERE, "data", "gen", "report.json")
    with open(report) as f:
        rep = json.load(f)
    nd_path = os.path.join(C.HERE, "data", "near_dups", "report.json")
    nd = None
    if os.path.exists(nd_path):
        with open(nd_path) as f:
            nd = json.load(f)
    replay, replay_report = None, os.path.join(C.HERE, "data", "replay", "report.json")
    if os.path.exists(replay_report) and all(os.path.exists(os.path.join(args.sft_dir, f)) for f in REPLAY_FILES):
        with open(replay_report) as f:
            replay = json.load(f)
    text = card(rep, G.load_config(args.config), hand_check(args.review), nd, replay,
                listed=os.path.exists(os.path.join(args.sft_dir, NEAR_DUPS)), second_read=args.second_read)
    with open(os.path.join(args.sft_dir, "README.md"), "w") as f:
        f.write(text)
    print(f"Wrote {os.path.join(args.sft_dir, 'README.md')}")
    if args.push:
        flagged = check_rows(args.sft_dir)
        if flagged:
            sys.exit(f"{flagged} rows overlap the frozen test; nothing was pushed "
                     "(python3 robot_safety/dataset/check_overlap.py)")
        push(args.sft_dir, args.repo, args.allow_public)


if __name__ == "__main__":
    main()
