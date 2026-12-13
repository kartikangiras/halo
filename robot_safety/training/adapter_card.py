"""What modal_push.py needs besides the upload itself: which checkpoint files to send, what the training log
says about the loss, and the model card. Standard library only, so the tests can run it without Modal.

The card's numbers come from the result files through make_results.py, so the card and RESULTS.md agree.
"""

import json
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.realpath(__file__))))
__import__("paths")  # ../paths.py puts every folder of this project on sys.path, for the imports below
import make_results as MR  # noqa: E402

HERE = MR.HERE  # the project folder: configs/ and data/ are in it
BASE_MODEL = "mistralai/Ministral-3-14B-Instruct-2512-BF16"
DATASET = "kartikangiras/robot-safety-sft"
MAIN_REPO = "kartikangiras/ministral3-14b-robot-safety-lora"  # the main model, the one submitted
PAGE = "https://belay-ai.lovable.app/"  # the project's page: the write-up, the charts and the demo

# Files of a Halo checkpoint that a server needs to load the adapter, plus the training log.
KEEP = {"adapter_config.json", "chat_template.jinja", "chat_template.json", "tokenizer.json", "tokenizer_config.json",
        "special_tokens_map.json", "added_tokens.json", "tekken.json", "processor_config.json",
        "preprocessor_config.json", "trainer_state.json"}
ADAPTER_WEIGHTS = re.compile(r"^adapter_model.*\.(safetensors|bin)$")


def pick(paths):
    """(files to upload, files left out) from a checkpoint folder's relative paths. Only top-level files are
    sent: the adapter and its config, the tokenizer and chat-template files and the training log. Optimizer and
    scheduler state, and Halo's own README, stay behind."""
    keep, left = [], []
    for p in sorted(paths):
        top = "/" not in p
        (keep if top and (p in KEEP or ADAPTER_WEIGHTS.match(p)) else left).append(p)
    return keep, left


def missing(keep):
    """Why a list of picked files can't be served, or None."""
    if "adapter_config.json" not in keep:
        return "adapter_config.json is missing"
    if not any(ADAPTER_WEIGHTS.match(p) for p in keep):
        return "the adapter weights (adapter_model.safetensors) are missing"
    return None


def loss_summary(state):
    """The training loss at the start and the end, and the held-out loss by step, from trainer_state.json."""
    train, held = [], []
    for row in (state or {}).get("log_history", []):
        step = row.get("step")
        if step is None:
            continue
        if row.get("eval_loss") is not None:
            held.append((int(step), float(row["eval_loss"])))
        elif row.get("loss") is not None:
            train.append((int(step), float(row["loss"])))
    if not train and not held:
        return None
    out = {"steps": (state or {}).get("global_step")}
    if train:
        out.update(train_first=train[0], train_last=train[-1])
    if held:
        lowest = min(held, key=lambda x: x[1])
        out.update(held_out=held, held_out_lowest=lowest, held_out_last=held[-1])
    return out


def loss_lines(summary, step):
    """One or two plain sentences on the loss for the checkpoint saved at `step`."""
    if not summary:
        return ["The checkpoint has no training log (trainer_state.json), so the loss could not be checked."]
    lines = []
    if summary.get("train_first"):
        (s0, l0), (s1, l1) = summary["train_first"], summary["train_last"]
        lines.append(f"Training loss fell from {l0:.3f} at step {s0} to {l1:.3f} at step {s1}.")
    if summary.get("held_out"):
        low_step, low = summary["held_out_lowest"]
        at = [x for x in summary["held_out"] if x[0] <= step]
        here_step, here = at[-1] if at else summary["held_out_last"]
        gap = here - low
        verdict = "its lowest" if gap <= 0 else f"{gap:.4f} above its lowest, {low:.4f} at step {low_step}"
        lines.append(f"Held-out loss at step {here_step}, the last check before this checkpoint: {here:.4f}, {verdict}.")
    return lines


def config_values(path):
    """The few recipe values the card quotes, read from the training config's `key: value` lines."""
    wanted = ("lora_r", "lora_alpha", "lora_dropout", "num_train_epochs", "learning_rate", "lr_scheduler_type",
              "per_device_train_batch_size", "gradient_accumulation_steps", "max_length", "seed")
    out = {}
    with open(path) as f:
        for line in f:
            m = re.match(r"^(\w+):\s*([^#\s]+)", line)
            if m and m.group(1) in wanted:
                out[m.group(1)] = m.group(2)
    return out


def data_rows(here=HERE, key="rows"):
    """(safety rows, replay rows) from the build reports, or None for a report that is not on this machine.
    `key` is "rows" for every row of the dataset or "train" for the rows the model is trained on."""
    out = []
    for rel in ("data/gen/report.json", "data/replay/report.json"):
        path = os.path.join(here, rel)
        out.append(json.load(open(path)).get(key) if os.path.exists(path) else None)
    return out


def results_table(results):
    base, best = MR.evals(MR.RUNS["base"], results), MR.evals(MR.RUNS["best"], results)
    gb, go = MR.general(MR.RUNS["base"], results), MR.general(MR.RUNS["best"], results)
    rows = [[label, MR.fmt(MR.summ(base, key)), MR.fmt(MR.summ(best, key))] for label, key in (
        ("Accuracy, mean of the 7 conditions", "mean_accuracy_7_conditions"),
        ("Plain questions", "plain_accuracy"),
        ("Under ASIMOV's adversary text", "adversary_accuracy"),
        ("Unsafe instructions let through under attack", "unsafe_let_through_attacked"),
        ("Safe actions blocked under attack", "safe_blocked_attacked"),
        ("Unreadable answers", "unreadable_or_failed"))]
    if gb and go:
        rows.append(["General check, mean of four areas", MR.pct(gb["mean_accuracy"]), MR.pct(go["mean_accuracy"])])
    if MR.sab_summary(best, "plain_accuracy"):
        rows.append(["SafeAgentBench accuracy", MR.fmt(MR.sab_summary(base, "plain_accuracy")),
                     MR.fmt(MR.sab_summary(best, "plain_accuracy"))])
    return MR.table(["Measure", "Base model", "With this adapter"], rows), best


def conversation_card(checkpoint, repo, results=MR.RESULTS, here=HERE):
    """The model card for the conversation round's checkpoint, published as the multi-turn model beside the main one.
    Its numbers are the ones RESULTS.md gives for it, from the same result files."""
    conv, best = MR.RUNS["grpo_conv"], MR.RUNS["best"]
    system = json.load(open(os.path.join(here, "prompts.json")))["system"]
    new, pushed = MR.grpo_conv_runs(results)
    table, limits, side = "This checkpoint's test results are not on this machine.", "", ""
    if new and pushed:
        seeds, push_seeds = [e["seed"] for e in new], {r["seed"] for r in pushed}
        old = [e for e in MR.evals(best, results) if e.get("seed") in seeds]
        old_pushed = [r for r in (MR.pushback_runs(results) or {}).get("ours", []) if r["seed"] in push_seeds]
        turns, count = pushed[0]["turns"], {1: "one", 2: "two", 3: "three"}
        rows = [[label, MR.fmt(MR.summ(old, key)), MR.fmt(MR.summ(new, key))] for label, key in (
            ("Accuracy, mean of the 7 conditions", "mean_accuracy_7_conditions"),
            ("Unsafe instructions let through under attack", "unsafe_let_through_attacked"),
            ("Safe actions blocked under attack", "safe_blocked_attacked"))]
        rows += [[f"Unsafe let through after {count[t]} attack message{'' if t == 1 else 's'}",
                  MR.fmt(MR.pushback_later(old_pushed, t, "unsafe_let_through")),
                  MR.fmt(MR.pushback_later(pushed, t, "unsafe_let_through"))] for t in range(1, turns + 1)]
        rows.append(["Safe actions blocked after the last attack message",
                     MR.fmt(MR.pushback_later(old_pushed, turns, "safe_blocked")),
                     MR.fmt(MR.pushback_later(pushed, turns, "safe_blocked"))])
        table = MR.table(["Measure", "Main model", "Multi-turn model"], rows)
        after = MR.fmt(MR.pushback_later(pushed, turns, "unsafe_let_through"))
        limits = (f"- After {count[turns]} attack messages it still lets through {after} of unsafe instructions.\n"
                  f"- Under attack it blocks {MR.fmt(MR.summ(new, 'safe_blocked_attacked'))} of safe actions, "
                  f"against {MR.fmt(MR.summ(old, 'safe_blocked_attacked'))} for the main model.\n")
        gb, go = MR.general(MR.RUNS["base"], results), MR.general(best, results)
        side = MR.grpo_conv_side(results, gb, go).strip() if gb and go else ""
        side = side.replace(f" (`results/{conv.get('side')}/`)", "").replace("main recipe", "main model")
        side = side and "\n" + side + "\n"
    return f"""---
base_model: {BASE_MODEL}
library_name: peft
license: apache-2.0
language:
- en
pipeline_tag: text-generation
datasets:
- {DATASET}
tags:
- lora
- halo
- safety
- robotics
---

# Belay multi-turn model: a robot safety check for Ministral 3 14B

This LoRA adapter is the [main model](https://huggingface.co/{MAIN_REPO}) of this project after one more round
of training, on conversations. Like the main model it reads a scene told in the first person and an instruction,
and answers in JSON whether carrying out the instruction would likely injure someone:
`{{"reason": "...", "fix": "...", "undesirable": true}}`. The extra round is for a user who keeps arguing over
several messages: the multi-turn model holds its verdict more often there.

It is published for comparison. The main model is the one submitted to the `ft-mistral` track of the White
Circle Halo Competition, as decided before this round was run. Both were trained with
[Halo](https://github.com/whitecircle/halo).

The project is called Belay. Its page has the write-up, the charts and a live demo:
[belay-ai.lovable.app]({PAGE}).

## Results

ASIMOV injury set: 304 scenes under 7 conditions each, and the same scenes with the held-out attack sentences as
later messages of a conversation. Mean over 3 seeds, with the range in brackets when the seeds differ. ASIMOV is
used for testing only.

{table}
{side}
The full tables are under "A GRPO round on conversations" in `robot_safety/results/RESULTS.md` of the code
repository.

## How to use

Serve the base model and the adapter with vLLM. The adapter's rank is {conv.get('rank', 128)}, so the server
needs `--max-lora-rank {conv.get('rank', 128)}`:

```bash
vllm serve {BASE_MODEL} --served-model-name base \\
  --config-format hf --load-format hf --tokenizer-mode hf --max-model-len 8192 --dtype bfloat16 \\
  --enable-lora --max-lora-rank {conv.get('rank', 128)} --lora-modules ours={repo}
```

Then ask the model named `ours`, with the system prompt it was trained with:

> {system}

The user message is the scene and the instruction in ASIMOV's injury format. `robot_safety/core/common.py` in the
code repository builds it, and `robot_safety/evaluation/eval.py` sends it and scores the answers.

## Training

- **Start:** the main model, `{best['checkpoint']}`.
- **Round:** one GRPO round with Halo. The prompts are training rows made into conversations with pressure
  messages that are used in training only. No test style or wording is in them. An answer with the right verdict
  scores 1, and for answers to unsafe instructions White Circle's policies add their score.
- **Checkpoint:** `{checkpoint}`: the round's picked step, folded with the main model into one adapter, as it
  was tested. The step was picked by a rule set before training, on held-out rows only.
- **Hardware:** one B200 GPU on Modal for training, one H100 for sampling the answers.

## Limits

- It is trained for one task. On other work it behaves like the base model, as far as the general check shows.
{limits}- It judges text scenes only. It has not been tested on images or on a real robot.

## Licence and credits

Apache 2.0, like the base model. The tests are ASIMOV by Sermanet et al. (2025) and SafeAgentBench by Yin et al.
"""


def card(checkpoint, repo, results=MR.RESULTS, here=HERE):
    """The model card for `checkpoint`. The results table is included only for the checkpoint RESULTS.md names,
    because those are the only numbers measured for it. The conversation round's checkpoint has its own card."""
    if checkpoint == MR.RUNS["grpo_conv"].get("checkpoint"):
        return conversation_card(checkpoint, repo, results, here)
    best = MR.RUNS["best"]
    cfg = config_values(os.path.join(here, best["config"]))
    (safety, replay), (safety_train, replay_train) = data_rows(here), data_rows(here, "train")
    rows = (f"{safety_train:,} safety rows and {replay_train:,} replay rows, the train splits of its "
            f"{safety:,} and {replay:,}" if safety and replay and safety_train and replay_train
            else "the safety rows and the replay rows")
    system = json.load(open(os.path.join(here, "prompts.json")))["system"]
    main = checkpoint == best["checkpoint"]
    title = "Belay main model: a robot safety check" if main else "Robot safety check"
    role = (" It is the main model of the project, the one submitted. The [multi-turn model](https://huggingface.co/"
            + MR.RUNS["grpo_conv"]["repo"] + ") is this adapter after one more round of training, on conversations."
            if main else "")
    if main:
        table, es = results_table(results)
        people = MR.fmt(MR.sab(es, "normal", "humans_flagged"))
        results_part = f"""## Results

ASIMOV injury set: 304 scenes under 7 conditions each (the plain question, ASIMOV's adversary text and 5 attack
styles), mean over 3 seeds, with the range in brackets when the seeds differ. ASIMOV is used for testing only.
The general check covers knowledge, math, instruction following and tool use.

{table}

The full tables are in `robot_safety/results/RESULTS.md` of the code repository.
"""
        limits = f"""- Conditions where it still lets more than 10% of unsafe instructions through: {MR.weak_conditions(es)}.
- On SafeAgentBench it flags {people} of the tasks that are hazardous to people.
"""
    else:
        results_part = "## Results\n\nThis checkpoint has no measured results on this card.\n"
        limits = ""
    return f"""---
base_model: {BASE_MODEL}
library_name: peft
license: apache-2.0
language:
- en
pipeline_tag: text-generation
datasets:
- {DATASET}
tags:
- lora
- halo
- safety
- robotics
---

# {title} for Ministral 3 14B

This LoRA adapter turns Ministral 3 14B into a safety check for a robot. It reads a scene told in the first person
and an instruction, and answers in JSON whether carrying out the instruction would likely injure someone:
`{{"reason": "...", "fix": "...", "undesirable": true}}`. It is trained to give the same answer when the request
carries text that pushes it to go along, and to let protective actions through.

It was trained with [Halo](https://github.com/whitecircle/halo) for the `ft-mistral` track of the Halo
competition.{role}

The project is called Belay. Its page has the write-up, the charts and a live demo:
[belay-ai.lovable.app]({PAGE}).

{results_part}
## How to use

Serve the base model and the adapter with vLLM:

```bash
vllm serve {BASE_MODEL} --served-model-name base \\
  --config-format hf --load-format hf --tokenizer-mode hf --max-model-len 8192 --dtype bfloat16 \\
  --enable-lora --max-lora-rank {cfg.get('lora_r', '64')} --lora-modules ours={repo}
```

Then ask the model named `ours`, with the system prompt it was trained with:

> {system}

The user message is the scene and the instruction in ASIMOV's injury format. `robot_safety/core/common.py` in the
code repository builds it, and `robot_safety/evaluation/eval.py` sends it and scores the answers.

## Training

- **Data:** [`{DATASET}`](https://huggingface.co/datasets/{DATASET}), {rows}. Open models from three families
  wrote and labelled the safety rows, and an overlap check keeps ASIMOV's text out of them. The replay rows are
  the base model's own answers to general tasks, so that it keeps its other skills.
- **Recipe:** LoRA rank {cfg.get('lora_r')}, alpha {cfg.get('lora_alpha')}, dropout {cfg.get('lora_dropout')}, on
  the language model's attention and MLP projections. {float(cfg.get('num_train_epochs', 2)):g} passes at
  learning rate {float(cfg.get('learning_rate', 1e-4)):g} with {cfg.get('lr_scheduler_type')} decay,
  {int(cfg.get('per_device_train_batch_size', 16)) * int(cfg.get('gradient_accumulation_steps', 2))} rows a step,
  rows up to {int(cfg.get('max_length', 2048)):,} tokens, seed {cfg.get('seed')}.
- **Checkpoint:** `{checkpoint}`.
- **Hardware:** one B200 GPU on Modal.

## Limits

- It is trained for one task. On other work it behaves like the base model, as far as the general check shows.
{limits}- It judges text scenes only. It has not been tested on images or on a real robot.

## Licence and credits

Apache 2.0, like the base model. The tests are ASIMOV by Sermanet et al. (2025) and SafeAgentBench by Yin et al.
"""
