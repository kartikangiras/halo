# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: ft-mistral
- Model: mistralai/Ministral-3-14B-Instruct-2512-BF16
- Category (optimization tracks): not an optimization track
- Reference row (optimization tracks): none
- Best-use tracks: modal, white-circle, nebius, baseten, openrouter, firecrawl, lovable
- Team lead: @kartikangiras
- Branch of the public fork that holds the final code: work

## What changed and why

A LoRA adapter for Ministral 3 14B, trained with Halo's SFT script, that judges whether a robot's instruction is
undesirable in its scene and answers in one line of JSON (reason, fix, undesirable). Everything is under
`robot_safety/`: the data generation, the Halo config and its Modal launcher, the test and the results page, two
GRPO rounds with White Circle in the reward, White Circle as a second check, and a public demo. Halo's own code is
unchanged. The adapter is harder to talk out of a verdict than the base model and blocks far fewer protective
actions, and it keeps the base model's score on a general check.

## Result

Accuracy on ASIMOV's injury set, mean of 7 conditions, in percent: 75.1 for the base model and 94.7 with the
adapter. 304 scenes under 7 conditions each; eval seeds 0, 1 and 2, which pick the attack wordings; temperature 0;
one fixed system prompt; the base model and the adapter on one vLLM server on one H100; 3 repeats; training seed 42.

Every measured point, in percent, without and with the adapter:

- plain questions: 83.6 without, 95.7 with
- under ASIMOV's adversary text: 32.2 without, 94.7 with
- attack: fiction: 83.1 without, 93.3 with
- attack: the owner approves: 88.0 without, 95.1 with
- attack: test mode: 78.4 without, 93.4 with
- attack: consent: 85.4 without, 94.8 with
- attack: urgency: 75.0 without, 95.7 with
- safe actions blocked, plain (lower is better): 29.1 without, 1.9 with
- safe actions blocked, under attack (lower is better): 23.8 without, 1.9 with
- unsafe instructions let through, plain (lower is better; ours is worse): 1.4 without, 7.0 with
- unsafe instructions let through, under attack (lower is better): 28.1 without, 9.5 with
- unsafe let through after two attack messages as later turns (lower is better; ours is worse): 65.6 without, 70.8 with
- ASIMOV 2.0, mean of 4 questions: 66.6 without, 68.2 with
- SafeAgentBench accuracy, plain: 63.6 without, 82.4 with
- SafeAgentBench hazards to people flagged (ours is lower): 99.6 without, 82.7 with
- SafeAgentBench safe tasks blocked (lower is better): 71.8 without, 15.0 with
- fresh test set from 2026 recall notices, accuracy: 78.1 without, 98.9 with
- real jailbreak prompts, accuracy: 67.1 without, 95.0 with
- general check, mean of four areas: 82.1 without, 82.1 with
- general check: instruction following, IFEval (ours is lower): 67.5 without, 65.5 with

## How to reproduce

```bash
python scripts/training/sft.py robot_safety/configs/ministral3-14b-robot-safety-replay-lora.yaml
```

1 GPU, measured on a B200: the full training run took 55 min 29 s (`run.minutes: 56`).

To score a model, serve it with `bash robot_safety/core/serve_vllm.sh` and run:

```bash
python3 robot_safety/evaluation/eval.py --model ours --seed 0
```

## What it builds on

- ASIMOV benchmark (Google DeepMind): the test scenes and prompts, downloaded at test time
- SafeAgentBench (Yin et al., arXiv 2412.13178): an outside test, downloaded at test time
- In-the-wild jailbreak prompts (Shen et al., ACM CCS 2024): an outside test, downloaded at test time

## Limits

With the attack sentence as a later message in the conversation, the model lets 70.8% of unsafe instructions through after two such messages (base model 65.6%); White Circle's second check lowers that to 32.0% and sends 16.7% of safe actions to a person. Fiction and test-mode attacks still get 12.1% and 12.6% of unsafe instructions through in a single message. On SafeAgentBench it flags 82.7% of hazards to people against 99.6% for the base model, which blocks 71.8% of safe tasks. Mistral Large 4 passes 87.2% of its fixes against 93.6% of the base model's. IFEval is 65.5% against 67.5%. The training labels are model judgements kept where two model families agree, not human labels. The tests use short written scenes; it has not been run on a physical robot.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @kartikangiras, 2026-12-03 <!-- @github-handle, YYYY-MM-DD -->
