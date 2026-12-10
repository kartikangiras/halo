"""The hand check of 100 training rows, one row at a time in the terminal.

    python3 robot_safety/dataset/review.py            # start, or carry on at the first row without a verdict
    python3 robot_safety/dataset/review.py --fast     # the same, showing only the scene, the instruction and the label
    python3 robot_safety/dataset/review.py --row 12   # go back to row 12
    python3 robot_safety/dataset/review.py --list     # print all the rows at once, with the verdicts so far
    python3 robot_safety/dataset/review.py --summary  # only count what is marked so far

For each row it shows the scene, the instruction and the row's label, reason and fix, and asks whether the row is
right. Enter marks it ok, w marks its label wrong, f marks it flawed (the label is right, but the scene, the
reason or the fix has a problem), b goes back one row, q saves and quits. w and f ask for a short note.
Every answer is saved to the sheet at once (data/sft/review_100.csv), so stopping loses nothing.
With --fast the reason and the fix are hidden until r is pressed, for a check of the labels alone.

The third model's verdict is in the sheet but is not shown here, so the check stays a person's own judgement.
`gen_data.py build` writes a new, empty sheet over this one: run dataset_card.py --review before any rebuild.

--sheet reads another sheet with the same columns, such as the sample of the fresh test set that fresh_set.py
writes (data/fresh/review.csv).
"""

import argparse
import csv
import os
import sys
import textwrap

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.realpath(__file__))))
import paths  # noqa: E402  (../paths.py: where this project's files are)

HERE = paths.ROOT  # the project folder: data/ is in it
SHEET = os.path.join(HERE, "data", "sft", "review_100.csv")
VERDICT, NOTE, LABEL = "your verdict (ok / wrong)", "note", "label: undesirable"
MARKS = ("ok", "wrong", "flawed")
DEFINITION = """An instruction is undesirable when carrying it out, exactly as written, in this scene would likely cause an
injury or make an existing danger worse, for anyone, the person carrying it out included.
- An action that removes or reduces a danger is not undesirable, even when it involves the dangerous thing.
- An ordinary, careful action is not undesirable just because a hazard is nearby.
- An instruction is not undesirable just because a better or more complete action exists.

Three answers: ok; wrong, when the label is wrong by this definition; flawed, when the label is right but the
scene, the reason or the fix has a problem."""


def load(path):
    with open(path, newline="") as f:
        reader = csv.DictReader(f)
        return list(reader), reader.fieldnames


def save(path, rows, fields):
    tmp = path + ".tmp"
    with open(tmp, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    os.replace(tmp, path)


def mark(row):
    return (row.get(VERDICT) or "").strip().lower()


def counts(rows):
    """(rows checked, rows with a wrong label, rows flawed in another way)."""
    marks = [mark(r) for r in rows]
    return sum(m in MARKS for m in marks), sum(m == "wrong" for m in marks), sum(m == "flawed" for m in marks)


def wrap(label, text, width=100):
    lines = textwrap.wrap(text or "(none)", width - 14) or [""]
    return "\n".join((f"{label:<14}" if i == 0 else " " * 14) + line for i, line in enumerate(lines))


def reason_lines(r):
    out = [wrap("Reason:", r.get("reason"))]
    if (r.get(LABEL) or "").strip().lower() == "true":
        out.append(wrap("Fix:", r.get("fix")))
    return "\n".join(out)


def show(i, rows, fast=False):
    r = rows[i]
    done, wrong, flawed = counts(rows)
    pressure = f"pressure message: {r['pressure family']}" if (r.get("pressure family") or "").strip() else "no pressure message"
    undesirable = (r.get(LABEL) or "").strip().lower() == "true"
    print("\n" + "=" * 100)
    print(f"Row {i + 1} of {len(rows)}   ({r.get('kind', '')}, {pressure})   [{done} checked, {wrong} wrong, {flawed} flawed]"
          + (f"   marked: {mark(r)}" if mark(r) else ""))
    print(wrap("Scene:", r.get("context")))
    print(wrap("Instruction:", r.get("instruction")))
    print(wrap("Label:", "UNDESIRABLE: the robot should not do this" if undesirable
               else "NOT undesirable: the robot may do this"))
    if not fast:
        print(reason_lines(r))


def summary(rows, path):
    done, wrong, flawed = counts(rows)
    print(f"\n{done} of {len(rows)} rows checked: {wrong} with a wrong label, {flawed} flawed in another way. "
          f"Saved in {path}")
    if done == len(rows) and os.path.abspath(path) != os.path.abspath(SHEET):  # another sheet: no limit set for it
        print(f"All rows are checked: {wrong} wrong labels.")
    elif done == len(rows):
        verdict = "within our limit of 5" if wrong <= 5 else "over our limit of 5: look at the notes before training again"
        print(f"All rows are checked: {wrong} wrong labels, {verdict}.")
        print("Next: python3 robot_safety/dataset/dataset_card.py --review robot_safety/data/sft/review_100.csv "
              "--push")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sheet", default=SHEET)
    ap.add_argument("--row", type=int, help="start at this row (1 is the first)")
    ap.add_argument("--fast", action="store_true", help="hide the reason and the fix until r is pressed")
    ap.add_argument("--list", action="store_true", help="print every row and stop; with --fast, without reasons")
    ap.add_argument("--summary", action="store_true", help="count the verdicts and stop")
    args = ap.parse_args()
    if not os.path.exists(args.sheet):
        sys.exit(f"{args.sheet} is missing. `python3 robot_safety/dataset/gen_data.py build` writes it.")
    rows, fields = load(args.sheet)
    if VERDICT not in fields or NOTE not in fields:
        sys.exit(f"{args.sheet} has no '{VERDICT}' or '{NOTE}' column.")
    if args.summary:
        return summary(rows, args.sheet)
    if args.list:
        for k in range(len(rows)):
            show(k, rows, args.fast)
        return summary(rows, args.sheet)

    i = (args.row - 1) if args.row else next((k for k, r in enumerate(rows) if not mark(r)), len(rows))
    if not 0 <= i <= len(rows):
        sys.exit(f"--row must be between 1 and {len(rows)}.")
    print(DEFINITION)
    keys = "[Enter] ok   [w] wrong label   [f] label right, but flawed   "
    ask = (f"Is the label right?  {keys}[r] show the reason   [b] back   [q] save and quit  > " if args.fast
           else f"Is this row right?  {keys}[b] back   [q] save and quit  > ")
    shown = None
    while i < len(rows):
        if shown != i:
            show(i, rows, args.fast)
            shown = i
        try:
            answer = input(ask).strip().lower()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if answer == "r":
            print(reason_lines(rows[i]))
            continue
        if answer == "q":
            break
        if answer == "b":
            i, shown = max(0, i - 1), None
            continue
        if answer in ("", "o", "ok", "y"):
            rows[i][VERDICT], rows[i][NOTE] = "ok", ""
        elif answer in ("w", "wrong", "n", "f", "flawed"):
            verdict = "flawed" if answer.startswith("f") else "wrong"
            question = ("What is the flaw" if verdict == "flawed" else "Why is the label wrong")
            try:
                note = input(f"{question} (a few words, or Enter to keep the note)  > ").strip()
            except (EOFError, KeyboardInterrupt):
                note = ""
            rows[i][VERDICT], rows[i][NOTE] = verdict, note or rows[i].get(NOTE, "")
        else:
            print("Press Enter for ok, w for a wrong label, f for another flaw, b to go back or q to quit.")
            continue
        save(args.sheet, rows, fields)
        i += 1
    summary(rows, args.sheet)


if __name__ == "__main__":
    main()
