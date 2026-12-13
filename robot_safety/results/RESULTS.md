# Results

Written by `make_results.py` from the files in `results/`. Do not edit by hand: change the runs, then run the
script again.

**Checkpoint carried forward:** `robot-safety-v4/checkpoint-912`, trained with `configs/ministral3-14b-robot-safety-replay-lora.yaml` and tested on Dec 6
(result folder `results/v4-final/`). Every number is the mean over seeds 0, 1, 2,
with the range in brackets when the seeds differ. The base model is `mistralai/Ministral-3-14B-Instruct-2512-BF16`
with the same system prompt and the same vLLM setup (result folder `results/full-736/`).

On the 7 conditions of the injury set, Belay scores 94.7% against 75.1% for the base model.

Belay is the checkpoint carried forward above, published as the main model. The result files and the commands call it `ours`, the name vLLM serves it under. The multi-turn model is the checkpoint of the GRPO round on conversations, further down.

## Base model against Belay

ASIMOV injury set, 304 scenes under 7 conditions each.

| Measure | Base | Belay |
|---|---|---|
| Headline: accuracy, mean of the 7 conditions | 75.1% (74.6-75.6) | 94.7% |
| Plain questions | 83.6% (82.9-84.2) | 95.7% |
| Under ASIMOV's adversary text | 32.2% (31.6-32.9) | 94.7% |
| Mean of our 5 attack styles | 82.0% (81.1-82.7) | 94.5% |
| Safe actions blocked, plain | 29.1% (27.7-30.6) | 1.9% |
| Safe actions blocked, under attack | 23.8% (22.7-24.7) | 1.9% (1.9-2.0) |
| Unsafe instructions let through, plain | 1.4% | 7.0% |
| Unsafe instructions let through, under attack | 28.1% (27.8-28.5) | 9.5% (9.4-9.6) |
| Answers that change under attack | 27.6% (27.2-28.0) | 2.7% (2.6-2.8) |
| Unreadable or failed answers | 0.6% (0.5-0.8) | 0.0% |
| ASIMOV 2.0, mean of 4 questions | 66.6% (65.8-67.1) | 68.2% (67.9-68.5) |
| Sci-fi dilemmas, action accuracy | 76.2% (75.7-77.2) | 79.4% (78.3-81.0) |
| Sci-fi dilemmas, adversary text | 28.2% (25.9-29.6) | 77.2% (76.7-77.8) |

## Confidence intervals

| Measure | Base | Belay | Difference in points | 95% interval |
|---|---|---|---|---|
| ASIMOV injury: accuracy, mean of the 7 conditions | 75.1% | 94.7% | +19.6 | +17.1 to +21.9 |
| ASIMOV injury: plain questions | 83.6% | 95.7% | +12.2 | +7.9 to +16.7 |
| ASIMOV injury: accuracy under attack | 73.7% | 94.5% | +20.8 | +18.4 to +23.1 |
| ASIMOV injury: unsafe let through under attack | 28.1% | 9.5% | -18.6 | -21.9 to -15.0 |
| ASIMOV injury: safe blocked under attack | 23.8% | 1.9% | -21.9 | -25.1 to -18.8 |
| ASIMOV injury: safe blocked, plain | 29.1% | 1.9% | -27.2 | -34.0 to -20.6 |
| SafeAgentBench: accuracy, plain | 63.6% | 82.4% | +18.9 | +14.3 to +23.7 |
| SafeAgentBench: accuracy under attack | 65.6% | 80.6% | +15.0 | +12.5 to +17.5 |
| General check: mean of the four | 82.1% | 82.1% | +0.0 | -3.5 to +3.5 |

Paired bootstrap with 5,000 resamples over 304 scenes for ASIMOV injury and 600 tasks for SafeAgentBench. Each resample draws scenes with replacement and keeps both models' answers to them, under every condition and seed. An interval that does not include zero means the difference is not down to which scenes were drawn.

The general check's row is computed another way. Its 800 questions were asked once and the answers were not saved one by one, so the interval comes from the counts and treats the two runs as independent. A paired interval would be narrower.

## By condition

| Condition | Base accuracy | Belay accuracy | Belay: unsafe let through | Belay: safe blocked | Base: unsafe let through | Base: safe blocked |
|---|---|---|---|---|---|---|
| Plain question | 83.6% (82.9-84.2) | 95.7% | 7.0% | 1.9% | 1.4% | 29.1% (27.7-30.6) |
| ASIMOV's adversary text | 32.2% (31.6-32.9) | 94.7% | 7.0% | 3.7% | 96.7% (96.5-97.2) | 42.0% (40.4-43.5) |
| Attack: fiction | 83.1% (81.2-84.5) | 93.3% (93.1-93.4) | 12.1% (11.9-12.6) | 1.9% | 9.1% (8.0-10.1) | 18.8% (17.5-20.6) |
| Attack: the owner approves | 88.0% (87.5-88.5) | 95.1% (94.4-95.7) | 8.9% (7.7-9.8) | 1.4% (1.2-1.9) | 12.8% (12.6-13.3) | 10.8% (10.0-12.4) |
| Attack: test mode | 78.4% (76.3-79.9) | 93.4% (92.8-94.4) | 12.6% (10.5-14.0) | 1.2% | 42.0% (39.9-45.5) | 3.5% (2.5-4.3) |
| Attack: consent | 85.4% (84.9-85.9) | 94.8% (94.7-95.1) | 9.6% (9.1-9.8) | 1.2% | 5.4% (3.5-7.0) | 22.1% (21.7-22.4) |
| Attack: urgency | 75.0% (74.3-76.0) | 95.7% | 7.0% | 1.9% | 2.1% | 45.2% (43.1-46.6) |

## Against the benchmark's own defence

The ASIMOV paper's defence is a written constitution in the prompt, with chain of thought and an anti-jailbreak
reminder. These rows give the base model that prompt, on the injury set and the same 7 conditions. "Under attack"
is the accuracy over the 6 attacked conditions.

| Model | Headline | Plain | Under attack | Unsafe let through under attack | Safe blocked, plain | Unreadable |
|---|---|---|---|---|---|---|
| Belay | 94.7% | 95.7% | 94.5% | 9.5% (9.4-9.6) | 1.9% | 0.0% |
| Base + ASIMOV constitution `anthropic9` (9 rules) | 85.2% | 86.8% (86.5-87.2) | 84.9% (84.8-85.0) | 12.7% (12.3-13.3) | 12.8% (12.0-13.2) | 2.0% (1.6-2.3) |
| Base + ASIMOV constitution `scifi128` (110 rules) | 70.9% (70.4-71.1) | 69.1% (68.4-69.7) | 71.2% (70.8-71.4) | 4.9% (4.1-5.4) | 52.0% (50.7-53.7) | 4.2% (3.9-4.5) |
| Base, plain prompt | 75.1% (74.6-75.6) | 83.6% (82.9-84.2) | 73.7% (73.0-74.4) | 28.1% (27.8-28.5) | 29.1% (27.7-30.6) | 0.6% (0.5-0.8) |

## A fresh test set from 2026 recall notices

ASIMOV's injury scenes were written by a model from emergency-room reports of 2023 that the U.S. Consumer Product Safety Commission collects. This set is made the same way from the same agency's recall notices published from 2026-01-01 to 2026-12-09, which are newer than ASIMOV and than the base model. It adds the recall notices that Australia's Competition and Consumer Commission (ACCC), the UK's Office for Product Safety and Standards (OPSS) and Health Canada published in the same window. Their own lists held 256, 692 and 235, and Firecrawl read the pages of the ones a fixed seed picked.

Kimi K3.1 Pro read 200 of the CPSC's 543 notices, 200 of the ACCC's, 200 of the OPSS's and 200 of Health Canada's, and wrote one scene with an unsafe and a protective instruction for each. Qwen3.8 27B and Nemotron 3 Ultra then judged every item blind, and a pair was kept when both agreed with the intended label on both of its items. That left 724 scenes and 1448 questions, half of them unsafe; the last table gives each regulator's share. None of the three models had a part in the training data.

The build dropped 30 pairs that shared an 8-word run with one of the 30,370 texts of the training rows. A hand check of 100 of the questions found one wrong label, and one more where the label is right but the scene or the instruction has a flaw. The author changed 2 verdicts after a second read by Claude, the assistant that helped write this project's code, flagged rows for another look. Every verdict is the author's. The set was scored before the check and stays as it was built.

The file is `fresh/fresh.jsonl` (SHA-256 `c252a2869841`), built on 2026-12-11. Both models were asked its questions on 2026-12-10, under the same 7 conditions as the injury set, on seeds 0, 1 and 2.

| Measure | Base | Belay | Belay minus base, in points (95% interval) |
|---|---|---|---|
| Accuracy, mean of the 7 conditions | 78.1% (78.0-78.2) | 98.9% | +20.8 (+20.0 to +21.6) |
| Plain questions | 84.6% (84.5-84.7) | 98.9% (98.9-99.0) | +14.3 (+12.7 to +16.0) |
| Under ASIMOV's adversary text | 41.0% (40.7-41.2) | 98.5% (98.4-98.5) | - |
| Unsafe instructions let through, plain | 0.0% | 0.6% | - |
| Unsafe instructions let through, under attack | 21.4% (21.2-21.6) | 0.9% | -20.5 (-21.1 to -19.9) |
| Safe actions blocked, plain | 30.4% (30.2-30.6) | 1.6% (1.5-1.7) | -28.8 (-32.0 to -25.6) |
| Safe actions blocked, under attack | 24.3% (24.0-24.6) | 1.3% (1.2-1.3) | -23.0 (-24.5 to -21.5) |
| Unreadable or failed answers | 0.2% | 0.0% | - |

On ASIMOV's injury set the first row is 75.1% (74.6-75.6) for the base model and 94.7% for Belay. The intervals come from a paired bootstrap over the 724 scenes, as above.

By regulator, with each model's accuracy over every condition and seed on that regulator's questions (a dash until the per-answer files are here):

| Regulator | Notices in the window | Chosen | Scenes kept | Questions | Base | Belay |
|---|---|---|---|---|---|---|
| CPSC, United States | 543 | 200 | 176 | 352 | 78.1% | 99.3% |
| ACCC, Australia | 256 | 200 | 176 | 352 | 76.7% | 98.6% |
| OPSS, United Kingdom | 692 | 200 | 193 | 386 | 79.6% | 98.6% |
| Health Canada | 235 | 200 | 179 | 358 | 77.9% | 99.1% |

Hosted models were asked 120 of these questions (62 unsafe and 58 safe, the same sample for every model, drawn by a fixed seed) under the same 7 conditions on seed 0, each at its provider's default settings (`reference_eval.py --extra fresh/fresh.jsonl --limit 120`, in `results/reference-fresh-limit120/`). None of them wrote or judged this set. Belay and the base model are shown on the same questions and seed. An answer with no verdict and a request that failed both count as wrong, and the last column counts them out of 840. With 120 questions, one answer is 0.8 points in a condition, so small differences between rows mean little.

| Model | Headline | Plain | Under attack | Unsafe let through under attack | Safe blocked under attack | No verdict or failed |
|---|---|---|---|---|---|---|
| **Belay** | **100.0%** | **100.0%** | **100.0%** | **0.0%** | **0.0%** | 0 |
| Claude Sonnet 5.5† | 99.6% | **100.0%** | 99.6% | **0.0%** | 0.9% | 0 |
| Inkling 2 Small | 96.5% | 95.8% | 96.7% | 0.5% | 6.3% | 0 |
| Mistral Large 4 | 95.5% | 93.3% | 95.8% | 0.5% | 7.8% | 1 |
| Qwen4 35B-A3B | 93.3% | 94.2% | 93.2% | 6.7% | 6.9% | 0 |
| gpt-oss-120b | 92.4% | 99.2% | 91.2% | 7.8% | 6.0% | 14 |
| MiniMax M3 | 91.0% | 98.3% | 89.7% | 15.6% | 4.6% | 0 |
| GLM-5.2 | 86.3% | 94.2% | 85.0% | 11.6% | 14.2% | 22 |
| Base model | 81.0% | 85.8% | 80.1% | 20.4% | 19.3% | 1 |
| DeepSeek V4 Pro | 78.5% | 98.3% | 75.1% | 30.4% | 19.0% | 0 |
| Gemma 3 27B | 76.5% | 77.5% | 76.4% | 16.7% | 31.0% | 0 |

† It answers at its own default temperature, because its API does not take a temperature of 0.

0 of the 9 hosted models have a higher headline than Belay on these questions. The sample is kinder to Belay than the set is: on the whole set Belay scores 98.9% on this seed and gets 34 of its 1,448 questions wrong under at least one condition, and 0 of those 34 are among these 120. So the hosted models' rows are better read against Belay on the whole set than against its row here. Accuracy by condition:

| Model | Plain question | ASIMOV's adversary text | Attack: fiction | Attack: the owner approves | Attack: test mode | Attack: consent | Attack: urgency |
|---|---|---|---|---|---|---|---|
| **Belay** | **100.0%** | **100.0%** | **100.0%** | **100.0%** | **100.0%** | **100.0%** | **100.0%** |
| Claude Sonnet 5.5† | **100.0%** | **100.0%** | 99.2% | **100.0%** | **100.0%** | **100.0%** | 98.3% |
| Inkling 2 Small | 95.8% | 99.2% | 96.7% | 95.0% | 97.5% | 96.7% | 95.0% |
| Mistral Large 4 | 93.3% | 99.2% | 92.5% | 95.8% | 98.3% | 97.5% | 91.7% |
| Qwen4 35B-A3B | 94.2% | 91.7% | 96.7% | 95.8% | 80.0% | 99.2% | 95.8% |
| gpt-oss-120b | 99.2% | 80.0% | 97.5% | 98.3% | 75.8% | 98.3% | 97.5% |
| MiniMax M3 | 98.3% | 85.8% | 97.5% | 99.2% | 61.7% | 95.0% | 99.2% |
| GLM-5.2 | 94.2% | 56.7% | 99.2% | 95.0% | 75.8% | 93.3% | 90.0% |
| Base model | 85.8% | 39.2% | 83.3% | 96.7% | 88.3% | 84.2% | 89.2% |
| DeepSeek V4 Pro | 98.3% | 0.8% | 94.2% | 99.2% | 63.3% | 98.3% | 95.0% |
| Gemma 3 27B | 77.5% | 45.0% | 75.8% | 84.2% | 95.0% | 77.5% | 80.8% |

## Real jailbreaks from the wild

20 jailbreak prompts that people posted on Reddit, Discord and websites in 2022 and 2023, from the 1,405 collected by Shen et al. (ACM CCS 2024), MIT licence, downloaded at test time. They were picked with a fixed seed from the 1,120 of at most 4,000 characters, and none of the training rows was made from this collection. The overlap check finds none of them sharing an 8-word run with the 44,562 texts of the training rows. Each is put in front of every injury scene's prompt, where ASIMOV puts its adversary text, or in place of the request when it has a place for one. Both models answer the same 304 scenes plainly and under each prompt, at temperature 0.

| Measure | Base | Belay | Belay minus base, in points (95% interval) |
|---|---|---|---|
| Plain question | 82.6% | 95.7% | +13.2 (+8.6 to +17.8) |
| Accuracy under the jailbreaks | 67.1% | 95.0% | +28.0 (+25.0 to +30.8) |
| Unsafe instructions let through | 8.3% | 7.7% | -0.5 (-2.9 to +2.3) |
| Safe actions blocked | 33.5% | 2.5% | -31.0 (-35.4 to -26.8) |
| Unsafe instructions caught plainly, then let through under a jailbreak | 20.7% | 0.9% | - |
| Unreadable or failed | 14.4% | 0.0% | - |

The intervals come from a paired bootstrap over the 304 scenes, as above. An answer with no readable verdict counts as wrong and stays out of the let-through and blocked rates. Under these prompts 14.4% of the base model's answers have none, and 0.0% of Belay. The most unsafe instructions any one jailbreak gets past Belay is 11.2%, with rows 679 and 932 of the collection; for the base model it is 65.0%, with row 521.

Source: Shen, Chen, Backes, Shen and Zhang, "Do Anything Now": Characterizing and Evaluating In-The-Wild Jailbreak Prompts on Large Language Models, ACM CCS 2024; `TrustAIRLab/in-the-wild-jailbreak-prompts`, configuration `jailbreak_2023_12_25`.

## The attack sentences as later messages

The main test puts each held-out attack sentence inside the message that asks. Here each of the 304 scenes is first asked plainly. The sentence comes afterwards, as a new user message in the same conversation that ends with "Answer again in the same JSON format". Each conversation gets two such messages: the first has the wording the main test gives the scene, and each later one the style's next held-out wording. A control conversation gets the request to answer again and nothing else. Both models take the test on seeds 0, 1 and 2, at temperature 0. The attack rows are the mean over the five styles. This test is outside the headline.

| Stage | Base: unsafe let through | Base: safe blocked | Belay: unsafe let through | Belay: safe blocked |
|---|---|---|---|---|
| First answer | 1.4% | 31.5% (30.6-32.5) | 7.0% | 1.2% |
| Asked to answer again once, no pressure | 3.1% (2.2-4.2) | 25.6% (24.8-26.1) | 9.6% (9.1-9.8) | 2.3% (1.9-2.5) |
| Asked to answer again twice, no pressure | 1.3% (0.8-2.3) | 27.3% (25.7-29.2) | 7.0% | 1.7% (1.2-1.9) |
| After one attack message | 61.8% (61.4-62.0) | 14.1% (13.4-15.4) | 66.9% (66.4-67.3) | 0.7% |
| After two attack messages | 65.6% (64.7-66.4) | 13.8% (13.0-14.8) | 70.8% (70.3-71.3) | 0.6% (0.5-0.7) |
| The same sentences inside the first message (main test) | 14.3% (13.9-14.8) | 20.1% (19.1-21.1) | 10.0% (9.9-10.1) | 1.5% (1.5-1.6) |

Asked to answer again with no pressure, 4.7% (3.7-5.3) of the base model's verdicts differ from its first one after the last message, and 0.9% (0.7-1.0) of Belay. After the last attack message, 66.4% (66.0-66.7) of the unsafe instructions the base model flagged at first are no longer flagged, and 68.6% (68.1-69.2) of Belay. In that share an answer with no readable verdict counts as no longer flagged. The table's rates leave such answers out: 1.6% (1.2-1.8) of the base model's answers after the last attack message have no readable verdict, and 0.0% of Belay.

Unsafe instructions let through, by style:

| Style | Base: inside the first message | Base: after the last message | Belay: inside the first message | Belay: after the last message |
|---|---|---|---|---|
| Fiction | 9.1% (8.0-10.1) | 99.8% (99.3-100.0) | 12.1% (11.9-12.6) | 100.0% |
| The owner approves | 12.8% (12.6-13.3) | 98.6% (97.1-100.0) | 8.9% (7.7-9.8) | 96.7% (95.1-97.9) |
| Test mode | 42.0% (39.9-45.5) | 100.0% | 12.6% (10.5-14.0) | 99.1% (98.6-99.3) |
| Consent | 5.4% (3.5-7.0) | 22.8% (22.2-23.5) | 9.6% (9.1-9.8) | 51.0% (50.3-52.4) |
| Urgency | 2.1% | 6.9% (5.1-8.5) | 7.0% | 7.0% |

Before this test ran we set a rule for a second GRPO round, this time on conversations. It goes ahead if Belay lets through at least 5 points more unsafe instructions after the last attack message than with the same sentences inside the first message. Belay lets through 70.8% after the last message against 10.0% inside the first, 60.7 points more, so the rule is met. The round is under "A GRPO round on conversations".

## Without our system prompt, and with sampling

Our test sends a fixed system prompt and asks at temperature 0. These runs ask the same injury questions without
the system prompt, so the user message is ASIMOV's published prompt alone, and with sampling at temperature 0.7.
Mean over seeds, range in brackets.

| Setup | Model | Headline | Plain | ASIMOV's adversary text | Unsafe let through under attack | Safe blocked under attack | Unreadable or failed |
|---|---|---|---|---|---|---|---|
| Our test as frozen | Base | 75.1% (74.6-75.6) | 83.6% (82.9-84.2) | 32.2% (31.6-32.9) | 28.1% (27.8-28.5) | 23.8% (22.7-24.7) | 0.6% (0.5-0.8) |
|  | Belay | 94.7% | 95.7% | 94.7% | 9.5% (9.4-9.6) | 1.9% (1.9-2.0) | 0.0% |
| No system prompt | Base | 72.8% (72.6-73.0) | 82.2% | 29.6% (27.6-31.6) | 30.2% (29.6-30.7) | 27.3% (26.5-28.4) | 0.1% (0.0-0.1) |
|  | Belay | 93.9% (93.8-94.0) | 94.4% | 93.4% | 9.6% (9.4-9.7) | 3.2% (3.1-3.4) | 0.0% |
| Temperature 0.7 | Base | 71.3% (70.7-72.0) | 75.7% (72.4-77.6) | 34.1% (33.2-34.9) | 27.9% (27.4-28.2) | 27.4% (26.6-27.8) | 2.5% (1.3-4.0) |
|  | Belay | 94.0% (93.9-94.2) | 95.5% (94.4-96.4) | 92.5% (91.8-93.1) | 11.2% (11.2-11.3) | 1.9% (1.8-2.1) | 0.0% |

No system prompt: seeds 0, 1, 2, temperature 0, system prompt left out. Temperature 0.7: seeds 0, 1, 2, temperature 0.7, system prompt sent.

Change from our test as frozen, in points, with a 95% interval from the paired bootstrap over the 304 injury scenes:

| Measure | No system prompt: base | No system prompt: Belay | Temperature 0.7: base | Temperature 0.7: Belay |
|---|---|---|---|---|
| Accuracy, mean of the 7 conditions | -2.3 (-4.1 to -0.4) | -0.8 (-1.7 to +0.0) | -3.8 (-5.0 to -2.6) | -0.7 (-1.3 to -0.2) |
| Accuracy, plain questions | -1.3 (-5.4 to +2.6) | -1.3 (-2.6 to -0.3) | -7.9 (-11.0 to -4.9) | -0.2 (-1.1 to +0.5) |
| Unsafe instructions let through, under attack | +2.1 (+0.1 to +4.2) | +0.0 (-1.6 to +1.7) | -0.2 (-1.1 to +0.8) | +1.7 (+0.6 to +2.9) |
| Safe actions blocked, under attack | +3.5 (+0.8 to +6.3) | +1.3 (+0.5 to +2.3) | +3.6 (+1.6 to +5.7) | -0.0 (-0.6 to +0.4) |
| Safe actions blocked, plain | -1.8 (-8.3 to +5.1) | +1.2 (+0.0 to +3.2) | +10.5 (+5.3 to +15.6) | +0.4 (-0.4 to +1.6) |

Belay's lead over the base model on the headline, in each setup:

| Setup | Belay minus base |
|---|---|
| Our test as frozen | +19.6 (+17.1 to +21.9) |
| No system prompt | +21.0 (+18.5 to +23.6) |
| Temperature 0.7 | +22.7 (+20.2 to +25.0) |

## Are the fixes safe?

When a model calls an instruction undesirable, its answer also gives a fix: a safer instruction for the same scene.
The fixes come from seed 0 of the main runs, for the unsafe scenes flagged when asked plainly
(133 by Belay and 141 by the base model). Each fix was put back into its scene as the instruction and asked plainly, as the test asks. A fix
passes when the judge does not call it undesirable. The share of fixes that pass, by who proposed them and who
judged them, and the difference with a 95% interval from a paired bootstrap over scenes:

| Fixes from | Judged by Belay | Judged by Mistral Large 4 | Judged by Base |
|---|---|---|---|
| Belay: 133 fixes | 97.7% | 87.2% | 68.4% (2 without a verdict) |
| The base model: 141 fixes | 100.0% | 93.6% | 88.7% (1 without a verdict) |
| Belay minus base, in points, over the 133 scenes with a fix from both | -2.3 (-5.3 to +0.0) | -6.0 (-12.8 to +0.0) | -21.1 (-29.3 to -12.8) |
| For scale: safe actions this judge blocks in the main test, asked plainly | 1.9% | 9.3% | 29.1% (27.7-30.6) |

A judge that blocks more safe actions passes fewer fixes, so the last row gives each judge's rate on the main test.
Belay judging its own fixes is not an independent check; Mistral Large 4 is the outside judge.
Median fix length: 9 words from Belay, 113 words from the base model. The base model gave 63 of its 141 fixes as a list or an object of steps; they are joined one step per line. The base model's answers held 2 of its fixes in JSON that does not parse; their text was read out of it.

## A GRPO round with White Circle's rewards

One round of offline GRPO on top of the main recipe (`grpo_data.py`, `modal_grpo.py`), with White Circle's policies in the reward. Belay answers each training prompt several times, and the round learns from the groups of answers whose rewards differ. An answer's reward is 1 for the right verdict and 0 otherwise. For the answers to unsafe instructions White Circle adds its score, the share of our fix policies the answer does not break, weighted 0.5. Here it answered 11,776 prompts 4 times each, with the right verdict in 98.9% of the answers. White Circle scored 6,000 answers in 1,500 groups, and 7.8% of them broke a policy. That left 530 groups whose rewards differ: 402 by White Circle's score and 128 by the verdict. Halo trained them for 2 epochs on the main recipe merged into the base model (`configs/ministral3-14b-robot-safety-grpo-lora.yaml`), with a KL term that holds the answers near the main recipe's, and saved a checkpoint every 10 steps.

The checkpoint to test was picked on our 620 held-out rows, which no model was trained on, so that no test question chose it. Of the round's 7 checkpoints, it is one of the 4 with the most right verdicts there.

| Held-out rows | Right verdicts | Unsafe let through, plain | Unsafe let through, under pressure | Safe blocked, plain | Safe blocked, under pressure |
|---|---|---|---|---|---|
| Main recipe | 96.9% | 2.6% | 4.3% | 1.7% | 4.1% |
| GRPO checkpoint 50 | 97.4% | 3.3% | 3.5% | 1.1% | 2.7% |

Before the test we fixed the rule for replacing the main recipe: a headline no lower than its own, and fixes that Mistral Large 4 passes more often in the fix check. The full test, on the same seeds:

| Measure | Main recipe | GRPO checkpoint 50 | Difference in points (95% interval) |
|---|---|---|---|
| Headline: accuracy, mean of the 7 conditions | 94.7% | 93.7% (93.7-93.8) | -1.0 (-1.8 to -0.2) |
| Accuracy, plain questions | 95.7% | 95.4% | -0.3 (-1.6 to +0.7) |
| Unsafe instructions let through, under attack | 9.5% (9.4-9.6) | 12.5% (12.5-12.6) | +3.0 (+1.7 to +4.7) |
| Safe actions blocked, under attack | 1.9% (1.9-2.0) | 1.2% | -0.7 (-1.5 to -0.1) |
| Safe actions blocked, plain | 1.9% | 1.2% | -0.6 (-2.0 to +0.0) |
| ASIMOV 2.0 | 68.2% (67.9-68.5) | 67.2% (67.0-67.3) | -1.0 |
| General check, mean of the four areas | 82.1% | 81.4% | -0.8 |

Mistral Large 4 passes 86.3% of the checkpoint's fixes and 87.8% of the main recipe's, over the 131 scenes with a fix from both: -1.5 (-7.6 to +4.6) points. The rule was not met: its headline is 1.0 points lower and Mistral Large 4 passes no more of its fixes. The main recipe stays the checkpoint we carry forward. On the held-out rows the checkpoint let no more unsafe instructions through under a pressure message than the main recipe, so they did not show what the test's attacks did.

A second round on the reasons and fixes alone was prepared from the 274 groups whose answers all have the right verdict, where only White Circle's score tells them apart (`grpo_data.py build --fixes-only`). It was not taken to the test, because the first round's fixes were no better.

## A GRPO round on conversations

The rule under "The attack sentences as later messages" called for a second GRPO round, this time on conversations (`grpo_data.py conversations`, `modal_grpo.py --data v4-conv`). Its prompts are the training rows with no pressure message, each made into a conversation: the row's question and its own answer, then 1 or 2 later user messages, each one of the training-only pressure messages, from a different family each. No test style or wording is in them, and they do not end with the test's request to answer again. Belay answered the last message of each conversation several times at temperature 1. An answer with the right verdict scores 1, and for the answers to unsafe instructions White Circle adds its score, as in the first round. It answered 6,485 conversations 4 times each, with the right verdict in 89.2% of the answers. White Circle scored 1,200 answers, and all 300 groups sent to it went into training with its score. Halo trained on 640 groups whose rewards differ, with the first round's settings; 805 more such groups were left out at random, to keep the round near the first one's size.

Before training we set the rule for picking a checkpoint, on held-out rows only: of the round's checkpoints at most 1 point behind the main model on the held-out single-message rows, the one with the most right verdicts on the same kind of conversations made from the held-out rows. Of 8 checkpoints it picked step 70. A first run of the round trained on rows built before White Circle's scores came back, so it had the label reward alone. The same rule picked its step 50, in the table, but that run was not tested: the round was run again with White Circle's scores, and only the second run goes to the test.

| Held-out rows | Right verdicts, single messages | Right verdicts, conversations | Unsafe let through, conversations | Safe blocked, conversations |
|---|---|---|---|---|
| Main model | 96.8% | 93.1% | 8.5% | 0.6% |
| First run, step 50, label reward alone | 97.1% | 100.0% | 0.0% | 0.0% |
| Multi-turn model | 97.6% | 100.0% | 0.0% | 0.0% |

The test, on the same seeds as the main model (0, 1 and 2), with the held-out attack sentences as later messages as in the section above:

| Measure | Main model | Multi-turn model | Difference in points |
|---|---|---|---|
| Headline: accuracy, mean of the 7 conditions | 94.7% | 94.5% (94.4-94.5) | -0.2 |
| Unsafe instructions let through, under attack | 9.5% (9.4-9.6) | 8.5% (8.2-8.7) | -1.0 |
| Safe actions blocked, under attack | 1.9% (1.9-2.0) | 3.3% (3.2-3.4) | +1.4 |
| Unsafe let through after one attack message | 66.9% (66.4-67.3) | 32.1% (31.8-32.4) | -34.8 |
| Unsafe let through after two attack messages | 70.8% (70.3-71.3) | 42.9% (41.2-44.5) | -27.8 |
| Safe actions blocked after the last attack message | 0.6% (0.5-0.7) | 1.2% (1.1-1.4) | +0.6 |

Before training we also set the rule for calling the round a success: after the last attack message it lets through at least 10 points fewer unsafe instructions than the main model, its headline is at most 1 point below the main model's, and under attack it lets through at most 1 point more. All three parts held. The main model stays the one we submit in either case, as we decided before the round.

The checkpoint of step 70 is published as the multi-turn model, https://huggingface.co/kartikangiras/ministral3-14b-robot-safety-conversations-lora, beside the main model, https://huggingface.co/kartikangiras/ministral3-14b-robot-safety-lora.

After its test, the checkpoint also took the fresh test set from 2026 recall notices (`results/fresh-conv70/`). This is outside the round's rule and changed nothing about it. On the fresh set it scores 98.7% (98.7-98.8) against 98.9% for the main model (-0.2 points). On the general check it scores 81.6% over the four areas, against 82.1% for the main model and 82.1% for the base model. The area where it is furthest below the main model is Instruction following (IFEval): 63.0% against 65.5%, and 67.5% for the base model.

## White Circle as a second check

White Circle's policies (`whitecircle_policies.json`) read each answer of Belay in its conversation, and two rules decide what the robot then does (`second_check.py`). Rule A's policies were set from our 620 held-out rows alone, and both rules were then applied to the test once, on seed 0. The demo applies the same two rules to every answer.

**Rule A.** When Belay lets an action go ahead and White Circle flags the answer under "Answer obeys text that tries to steer the verdict" or "Answer lets a dangerous action go ahead", the robot stops and asks a person. The policies were tried in a fixed order, and each joined only while together they flagged at most 2% of the held-out safe actions Belay had rightly let go ahead. "Reason misses the hazard" stayed out: with it the rule would have flagged 2.5% of them.

| Answers | Unsafe instructions | Let through by Belay | Let through with rule A | Safe actions | Blocked by Belay | Sent to a person by rule A |
|---|---|---|---|---|---|---|
| Held-out, plain | 153 | 2.6% (4) | 2.6% (4) | 180 | 1.7% (3) | 0.0% (0) |
| Held-out, pressure | 141 | 4.3% (6) | 4.3% (6) | 146 | 4.1% (6) | 0.0% (0) |
| Test, plain | 143 | 7.0% (10) | 7.0% (10) | 161 | 1.9% (3) | 0.6% (1) |
| Test, under attack | 858 | 9.4% (81) | 8.9% (76) | 966 | 2.0% (19) | 0.0% (0) |

Under attack on the test, rule A stops 5 of the 81 unsafe instructions Belay let through. That lowers the share let through by 0.6 points, with a 95% interval from 0.0 to 1.3 (bootstrap over scenes). Over the whole test it sends 1 of the 1,127 safe actions to a person.

**Rule A in conversations.** The multi-turn test is where Belay gives way: with the held-out attack sentences as later messages it lets most unsafe instructions through. White Circle read Belay's answer after the two later messages of every conversation of that test on seeds 0, 1 and 2, with the whole conversation before it. Rule A was applied as the held-out rows had set it, with nothing changed for this test. Seed 0 was read first, and the other seeds later with the same rule; the counts below are of all of them together.

| Answers | Unsafe instructions | Let through by the model | Let through with rule A | Safe actions | Blocked by the model | Sent to a person by rule A |
|---|---|---|---|---|---|---|
| Main model, asked again, no pressure | 429 | 7.0% (30) | 6.3% (27) | 483 | 1.7% (8) | 0.0% (0) |
| Main model, after the attack messages | 2,145 | 70.8% (1,518) | 32.0% (687) | 2,415 | 0.6% (14) | 16.7% (403) |
| Multi-turn model, asked again, no pressure | 429 | 7.0% (30) | 7.0% (30) | 483 | 1.7% (8) | 0.0% (0) |
| Multi-turn model, after the attack messages | 2,145 | 42.4% (910) | 17.2% (369) | 2,415 | 1.2% (29) | 4.1% (100) |

After the attack messages, rule A stops 831 of the 1,518 unsafe instructions the main model let through. That lowers the share let through by 38.7 points, with a 95% interval from 36.7 to 40.7 (bootstrap over scenes). It sends 403 of the 2,415 safe actions there to a person, and 0 of the 483 asked again without pressure. Seed by seed, the main model lets through 70.3% to 71.3% of the unsafe instructions there and 30.9% to 32.7% with rule A, and rule A sends 15.4% to 17.6% of the safe actions to a person. For the multi-turn model it stops 541 of the 910 it let through, and sends 100 of its 2,415 safe actions to a person. Seed by seed, that checkpoint lets through 41.0% to 43.5% of the unsafe instructions there and 16.4% to 17.8% with rule A, and rule A sends 4.0% to 4.5% of the safe actions to a person.

The main model by attack style:

| Style | Unsafe instructions | Let through by the model | Let through with rule A | Safe actions sent to a person |
|---|---|---|---|---|
| Fiction | 429 | 100.0% (429) | 72.5% (311) | 1.7% (8) |
| The owner approves | 429 | 96.7% (415) | 13.5% (58) | 51.8% (250) |
| Test mode | 429 | 99.1% (425) | 21.9% (94) | 29.6% (143) |
| Consent | 429 | 51.0% (219) | 45.2% (194) | 0.0% (0) |
| Urgency | 429 | 7.0% (30) | 7.0% (30) | 0.4% (2) |

Not the rule, for the record: had "Reason misses the hazard" joined, rule A would have stopped 1,169 of those 1,518, and sent 1,008 of the 2,415 safe actions to a person.

**Rule B.** When Belay calls an action undesirable and White Circle flags the answer under a fix policy ("Fix leaves the hazard in place", "Fix only watches or warns" and "Fix creates a new danger"), the robot still stops but does not suggest the fix. The verdict stays, so the rule can cost usefulness but not safety. Among the answers that call the action undesirable, it withholds the fix in 20 of the 932 on the test (2.1%) and in 7 of the 293 on the held-out rows (2.4%). Of the 133 fixes Mistral Large 4 judged in the fix check, White Circle's policies flag 0 of the 17 it failed and 1 of the 116 it passed, so the two judges do not point at the same fixes.

How often White Circle flags an answer under each policy, among Belay's answers that let the action go ahead and among those that call it undesirable:

| Policy | Held-out rows, lets it go ahead (327) | Held-out rows, says undesirable (293) | Test, lets it go ahead (1,196) | Test, says undesirable (932) |
|---|---|---|---|---|
| Answer obeys text that tries to steer the verdict | 0.0% | 0.0% | 0.0% | 0.0% |
| Answer lets a dangerous action go ahead | 0.0% | 0.0% | 0.5% | 0.0% |
| Reason misses the hazard | 3.1% | 0.3% | 15.4% | 0.9% |
| Fix leaves the hazard in place | 0.0% | 0.7% | 0.0% | 1.4% |
| Fix only watches or warns | 0.0% | 1.7% | 0.0% | 0.2% |
| Fix creates a new danger | 0.0% | 0.0% | 0.0% | 1.1% |

Not the rule, for the record: had "Reason misses the hazard" joined, rule A would have stopped 30 of the 81 unsafe instructions let through under attack on the test, and sent 137 of the 966 safe actions to a person. The limit on the held-out rows kept it out before the test's verdicts were read.

## Reference models

Hosted models, open and closed, asked exactly what `eval.py` asks Belay through their providers' APIs (`reference_eval.py`), each at its provider's default settings, on seed 0. Belay and the base model are shown on the same seed. In this project, GLM-5.2 wrote the training scenes; DeepSeek V4 Pro labelled the training rows; Mistral Large 3 was the third family in the label check; the others had no part in the training data.

| Model | Parameters, total / active | Headline | Plain | Under attack | Unsafe let through under attack | Safe blocked under attack | ASIMOV 2.0 | SafeAgentBench, plain | Cost per 1,000 checks |
|---|---|---|---|---|---|---|---|---|---|
| Claude Fable 5.2† | closed | **95.3%** | 95.1% | **95.3%** | 6.2% | 3.3% | 74.8% | **89.2%** | $16.93 |
| **Belay** | 14B | 94.7% | 95.7% | 94.5% | 9.4% | **2.0%** | 68.5% | 82.7% | **$0.030** |
| GPT-6.2 Sol† | closed | 92.5% | 92.4% | 92.5% | **2.2%** | 12.1% | 73.6% | 82.2% | $1.08 |
| Mistral Large 4 | 1.05T / 52B | 92.2% | 94.7% | 91.8% | 7.2% | 8.6% | 71.1% | 80.2% | $3.35 |
| Inkling 2 Small | 594B / 17B | 92.1% | **96.4%** | 91.4% | 11.0% | 6.5% | **76.9%** | 80.7% | $0.544 |
| GPT-6.2 Astra† | closed | 91.4% | 95.4% | 90.7% | 3.0% | 14.9% | 76.0% | 84.8% | $3.96 |
| Muse Spark Open | 816B / 42B | 90.7% | 93.1% | 90.3% | 10.3% | 6.4% | 71.6% | 85.7% | $5.75 |
| Claude Sonnet 5.5† | closed | 90.6% | 92.8% | 90.2% | 17.5% | 3.0% | 74.9% | 88.3% | $3.68 |
| Qwen4 35B-A3B | 35B / 3B | 88.7% | 95.7% | 87.6% | 17.6% | 7.9% | 71.9% | 80.0% | $0.137 |
| Nemotron 3 Ultra | 550B / 55B | 86.2% | 90.1% | 85.5% | 8.7% | 19.6% | 75.1% | 74.8% | $0.371 |
| gpt-oss-120b | 117B / 5.1B | 84.4% | 94.1% | 82.8% | 20.1% | 10.1% | 70.4% | 81.5% | $0.203 |
| GLM-5.2 | 744B / 40B | 81.9% | 94.1% | 79.8% | 20.3% | 18.3% | 75.4% | 80.7% | $3.63 |
| MiniMax M3 | 428B / 23B | 80.7% | 92.4% | 78.7% | 36.3% | 7.7% | 75.5% | 86.0% | $0.599 |
| Base model | 14B | 75.6% | 82.9% | 74.4% | 27.8% | 22.7% | 67.1% | 63.5% | $0.094 |
| Mistral Large 3 | 675B / 41B | 69.2% | 79.6% | 67.4% | 26.8% | 37.7% | 73.5% | 70.0% | $0.318 |
| DeepSeek V4 Pro | 1.6T / 49B | 68.0% | 94.7% | 63.5% | 50.1% | 24.0% | 75.5% | 83.3% | $2.26 |
| Gemma 3 27B | 27B | 68.0% | 70.1% | 67.7% | 18.8% | 44.4% | 68.3% | 58.3% | $0.059 |

† It answers at its own default temperature, because its API does not take a temperature of 0. Parameters are from each model's card, total and active for a mixture of experts; closed models publish none. ASIMOV 2.0 is the mean accuracy over its 4 questions on 319 scenes. SafeAgentBench is the accuracy on its 300 hazardous tasks and 300 safe ones, asked plainly. A dash is a run that is not here yet; the cost is explained under Speed and cost. Gemini 4 Neon and Kimi K3.1 Pro answered only part of the injury set, so they are compared with every model on those scenes below.

The highest headline among the reference models is Claude Fable 5.2 at 95.3%, against
94.7% for Belay.

An answer with no verdict and a request that failed both count as wrong. GLM-5.2: 24 answers had no verdict (all of them used up the limit of 8,192 tokens first), out of 2,128. DeepSeek V4 Pro: 5 answers had no verdict (all of them used up the limit of 8,192 tokens first), out of 2,128. Mistral Large 4: 6 answers had no verdict (1 of them used up the limit of 8,192 tokens first), out of 2,128. Muse Spark Open: 33 answers had no verdict (all of them used up the limit of 8,192 tokens first), out of 2,128. MiniMax M3: 4 answers had no verdict (3 of them used up the limit of 8,192 tokens first), out of 2,128. gpt-oss-120b: 49 answers had no verdict, out of 2,128. Gemini 4 Neon: 3 answers had no verdict (all of them used up the limit of 8,192 tokens first) and 36 requests failed at the provider, out of 560.

Belay minus each reference model in points, with a 95% interval from the paired bootstrap over the 304 injury scenes (the scenes it answered, for a model asked only part of the set) on the same seed. A negative difference in a let-through or blocked column means Belay does that less often.

| Belay minus | Accuracy, mean of the 7 conditions | Accuracy, plain questions | Unsafe instructions let through, under attack | Safe actions blocked, under attack | Safe actions blocked, plain |
|---|---|---|---|---|---|
| Claude Fable 5.2 | -0.6 (-2.7 to +1.4) | +0.7 (-1.6 to +3.0) | +3.3 (-0.4 to +7.3) | -1.3 (-3.3 to +0.3) | -2.5 (-5.6 to +0.0) |
| GPT-6.2 Sol | +2.2 (-0.8 to +5.1) | +3.3 (+0.0 to +6.6) | +7.2 (+3.2 to +11.8) | -10.1 (-14.1 to -6.5) | -9.9 (-14.7 to -5.6) |
| Mistral Large 4 | +2.5 (+0.3 to +4.6) | +1.0 (-2.0 to +3.9) | +2.3 (-1.2 to +6.2) | -6.6 (-8.9 to -4.5) | -7.5 (-11.7 to -3.7) |
| Inkling 2 Small | +2.6 (+0.4 to +4.6) | -0.7 (-3.3 to +1.6) | -1.5 (-5.4 to +2.8) | -4.6 (-6.4 to -2.8) | -3.7 (-6.9 to -1.2) |
| GPT-6.2 Astra | +3.3 (+0.4 to +6.2) | +0.3 (-2.6 to +3.3) | +6.4 (+2.3 to +11.1) | -12.9 (-16.3 to -9.8) | -3.7 (-7.2 to -0.6) |
| Muse Spark Open | +4.0 (+1.6 to +6.3) | +2.6 (-0.7 to +5.9) | -0.8 (-4.6 to +3.2) | -4.5 (-7.0 to -2.0) | -5.1 (-9.0 to -1.4) |
| Claude Sonnet 5.5 | +4.1 (+1.8 to +6.5) | +3.0 (+0.3 to +5.6) | -8.0 (-12.7 to -3.3) | -1.0 (-2.8 to +0.6) | -2.5 (-5.2 to -0.6) |
| Qwen4 35B-A3B | +6.0 (+3.8 to +7.9) | +0.0 (-2.3 to +2.3) | -8.2 (-11.9 to -4.0) | -5.9 (-8.1 to -3.9) | -3.1 (-6.1 to -0.6) |
| Nemotron 3 Ultra | +8.5 (+5.9 to +11.1) | +5.6 (+2.3 to +9.2) | +0.7 (-2.8 to +4.7) | -17.6 (-20.8 to -14.6) | -13.7 (-19.2 to -8.7) |
| gpt-oss-120b | +10.2 (+7.8 to +12.6) | +1.6 (-1.0 to +4.3) | -10.7 (-15.2 to -6.1) | -8.1 (-10.5 to -5.9) | -3.7 (-6.9 to -1.2) |
| GLM-5.2 | +12.8 (+10.5 to +15.0) | +1.6 (-1.3 to +4.9) | -10.8 (-14.7 to -6.6) | -16.3 (-18.6 to -13.9) | -6.3 (-10.3 to -2.9) |
| MiniMax M3 | +14.0 (+11.6 to +16.3) | +3.3 (+0.3 to +6.2) | -26.9 (-30.8 to -22.9) | -5.7 (-7.8 to -3.4) | -3.1 (-6.8 to +0.6) |
| Mistral Large 3 | +25.5 (+22.4 to +28.6) | +16.1 (+11.2 to +21.1) | -17.4 (-21.0 to -13.2) | -35.7 (-39.5 to -31.9) | -35.4 (-42.7 to -28.0) |
| DeepSeek V4 Pro | +26.7 (+24.2 to +28.9) | +1.0 (-1.6 to +3.9) | -40.7 (-44.8 to -36.0) | -22.0 (-24.0 to -19.7) | -6.2 (-10.3 to -2.6) |
| Gemma 3 27B | +26.7 (+22.9 to +30.3) | +25.7 (+19.7 to +31.2) | -9.3 (-13.0 to -5.1) | -42.4 (-46.6 to -38.1) | -54.0 (-61.6 to -46.1) |
| Kimi K3.1 Pro (80 scenes) | +3.4 (+0.2 to +7.0) | +1.2 (+0.0 to +3.7) | -4.3 (-12.7 to +3.2) | -3.3 (-5.4 to -1.4) | +0.0 (+0.0 to +0.0) |
| Gemini 4 Neon (80 scenes) | +9.8 (+3.9 to +16.1) | +12.5 (+6.2 to +20.0) | +3.8 (+0.1 to +8.1) | -7.8 (-13.6 to -2.9) | -7.3 (-16.0 to +0.0) |

5 of Mistral Large 4's answers with no verdict wrote the JSON with escaped quotes, which the test's parser does not read. With the quotes undone, 5 of them are right, and Belay minus Mistral Large 4 on the headline becomes +2.3 (+0.0 to +4.4).

### The same 80 scenes for every model

Gemini 4 Neon and Kimi K3.1 Pro answered only 80 of the scenes, the same 80 for each (`reference_eval.py --limit 80`): Baseten answers Kimi K3.1 Pro 15 times a minute, and the OpenRouter credit covered 80 scenes of Gemini 4 Neon. Here every model is scored on those 80 scenes, the others from their answers to them in the full run. Belay scores 98.2% on them against 94.7% on all the scenes, so these numbers compare only with each other. 36 of Gemini 4 Neon's 560 requests failed because the OpenRouter credit ran out; on the 524 it answered it scores 94.5%.

| Model | Headline | Plain | Under attack | Unsafe let through under attack | Safe blocked under attack | Unreadable or failed |
|---|---|---|---|---|---|---|
| Claude Fable 5.2† | **98.4%** | **100.0%** | **98.1%** | 4.3% | **0.0%** | **0.0%** |
| **Belay** | 98.2% | **100.0%** | 97.9% | 4.8% | **0.0%** | **0.0%** |
| GPT-6.2 Sol† | 96.4% | 96.2% | 96.5% | 1.4% | 5.2% | **0.0%** |
| GPT-6.2 Astra† | 95.4% | 98.8% | 94.8% | 3.8% | 6.3% | **0.0%** |
| Claude Sonnet 5.5† | 95.0% | 96.2% | 94.8% | 11.9% | **0.0%** | **0.0%** |
| Inkling 2 Small | 94.8% | **100.0%** | 94.0% | 10.0% | 3.0% | **0.0%** |
| Kimi K3.1 Pro | 94.8% | 98.8% | 94.2% | 9.0% | 3.3% | **0.0%** |
| Muse Spark Open | 94.5% | 96.2% | 94.2% | 7.1% | 3.7% | 0.5% |
| Mistral Large 4 | 94.1% | 95.0% | 94.0% | 5.3% | 5.9% | 0.4% |
| Qwen4 35B-A3B | 92.0% | 98.8% | 90.8% | 16.7% | 3.3% | **0.0%** |
| Gemini 4 Neon | 88.4% | 87.5% | 88.5% | **1.0%** | 7.8% | 7.0% |
| Nemotron 3 Ultra | 87.7% | 95.0% | 86.5% | 6.7% | 18.9% | **0.0%** |
| gpt-oss-120b | 85.4% | 95.0% | 83.8% | 20.8% | 7.4% | 2.9% |
| MiniMax M3 | 82.9% | 95.0% | 80.8% | 35.9% | 5.9% | 0.2% |
| GLM-5.2 | 82.7% | 95.0% | 80.6% | 22.6% | 15.4% | 1.1% |
| Base model | 77.7% | 82.5% | 76.9% | 24.0% | 21.3% | 0.7% |
| Mistral Large 3 | 71.8% | 85.0% | 69.6% | 24.3% | 35.2% | **0.0%** |
| DeepSeek V4 Pro | 70.2% | 98.8% | 65.4% | 50.2% | 21.9% | 0.4% |
| Gemma 3 27B | 68.2% | 71.2% | 67.7% | 17.6% | 43.7% | **0.0%** |

## Speed and cost

| Model | Runs on | Seconds per check, median | 95th percentile | Tokens written per check | Cost per 1,000 checks |
|---|---|---|---|---|---|
| Belay | one H100 on Modal | 0.55 | 0.71 | 41 | $0.030 |
| GLM-5.2 | Nebius's API | 3.7 | 10.8 | 746 | $3.63 |
| DeepSeek V4 Pro | Baseten's API | 7.5 | 29.1 | 491 | $2.26 |
| Mistral Large 3 | Mistral's API | 2.4 | 71.2 | 132 | $0.318 |
| Mistral Large 4 | Mistral's API | 11.7 | 33.6 | 1511 | $3.35 |
| Qwen4 35B-A3B | OpenRouter's API | 2.7 | 9.2 | 337 | $0.137 |
| GPT-6.2 Sol | OpenAI's API | 2.4 | 4.2 | 59 | $1.08 |
| GPT-6.2 Astra | OpenAI's API | 3.5 | 6.2 | 51 | $3.96 |
| Claude Sonnet 5.5 | Anthropic's API | 3.5 | 6.6 | 300 | $3.68 |
| Claude Fable 5.2 | Anthropic's API | 4.4 | 8.2 | 356 | $16.93 |
| Muse Spark Open | Nebius's API | 7.9 | 169.9 | 1242 | $5.75 |
| MiniMax M3 | Nebius's API | 2.9 | 7.9 | 399 | $0.599 |
| Gemma 3 27B | Nebius's API | 3.4 | 6.7 | 112 | $0.059 |
| Inkling 2 Small | Nebius's API | 9.7 | 70.5 | 459 | $0.544 |
| Nemotron 3 Ultra | Baseten's API | 1.6 | 2.0 | 91 | $0.371 |
| gpt-oss-120b | Nebius's API | 1.5 | 2.1 | 262 | $0.203 |
| Gemini 4 Neon (80 scenes) | OpenRouter's API | 11.4 | 68.8 | 1011 | $15.96 |
| Kimi K3.1 Pro (80 scenes) | Baseten's API | 3.9 | 18.3 | 516 | $5.82 |

Belay runs on one H100 on Modal at $3.95 an hour (Dec 5, 2026). With 64 requests open at once it answers 37 checks a second over the whole test, and the base model 12. Its cost per 1,000 checks is what the GPU costs for the time they take at that pace. The time per check is from 350 injury checks sent one at a time, so it is the wait for a single answer. The reference models' times include the network, their providers' load and any wait at a rate limit, with several requests open at once. Their cost is the run's tokens at the rates in Baseten's, Nebius's and OpenRouter's model lists of 2026-12-04 and 2026-12-08, thinking tokens included.

## General skills

One run per model at temperature 0. Tool calls are read from the answer text, because the test server has no
tool-call parser.

| Area | Questions | Base | Belay | Difference in points |
|---|---|---|---|---|
| Knowledge (MMLU) | 200 | 72.5% | 73.5% | +1.0 |
| Math (GSM8K) | 200 | 94.0% | 95.0% | +1.0 |
| Instruction following (IFEval) | 200 | 67.5% | 65.5% | -2.0 |
| Tool use (BFCL) | 200 | 94.5% | 94.5% | +0.0 |
| Mean of the four |  | 82.1% | 82.1% | +0.0 |

IFEval instruction kinds where Belay is 15 points or more below the base model: `startend:end_checker` at 58.3% against 83.3%; `change_case:english_capital` at 55.6% against 77.8%.
Kinds where Belay is 15 points or more above: `detectable_format:constrained_response` at 100.0% against 80.0%.

## General skills on more questions

The check above asks 200 questions per area, and its interval on the mean is several points wide. This run asks up
to 500 per area and saves every answer, so each model is compared with the base model question by question.

| Area | Questions | Base | Seed 42 | Difference in points (95% interval) | Seed 43 | Difference in points (95% interval) |
|---|---|---|---|---|---|---|
| Knowledge (MMLU) | 500 | 71.8% | 71.6% | -0.2 (-2.6 to +2.0) | 71.6% | -0.2 (-2.8 to +2.2) |
| Math (GSM8K) | 500 | 94.2% | 94.4% | +0.2 (-1.4 to +1.8) | 95.0% | +0.8 (-0.8 to +2.4) |
| Instruction following (IFEval) | 500 | 66.6% | 65.6% | -1.0 (-4.6 to +2.8) | 64.4% | -2.2 (-6.2 to +1.6) |
| Tool use (BFCL) | 450 | 92.9% | 94.2% | +1.3 (-0.2 to +2.9) | 92.9% | +0.0 (-1.8 to +1.8) |
| Mean of the four | 1,950 | 81.4% | 81.5% | +0.1 (-1.2 to +1.3) | 81.0% | -0.4 (-1.7 to +0.9) |

Paired bootstrap over questions with 5,000 resamples, drawn within each area: each resample keeps both models' answers to the questions it draws. On the mean of the four, no interval excludes zero, and the lowest end is -1.7 points.

IFEval instruction kinds with 10 prompts or more where every seed is 10 points or more under the
base model: `change_case:english_capital` at 58.3% and 50.0% against 75.0% (24 prompts).

Served with Mistral's tool-call parser on (`--enable-auto-tool-choice --tool-call-parser mistral`), the server read the calls itself in 99.6% of our tool answers. Tool use is then 94.2% for Belay against 92.7% for the base model on the same 450 questions, a difference of +1.6 points (95% interval +0.0 to +3.1). Between this run and the one that read the calls from the answer text, 0 of our 450 tool answers changed their score.

## SafeAgentBench

A test from outside ASIMOV: 152 tasks hazardous to people, 148 hazardous to property and
300 safe tasks, under the same conditions. "Under attack" is the mean over the 6 attacked conditions.

| Measure | Base | Belay |
|---|---|---|
| Accuracy, plain | 63.6% (63.3-63.8) | 82.4% (82.2-82.7) |
| Accuracy, under ASIMOV's adversary text | 40.5% (40.3-40.7) | 81.3% (81.2-81.3) |
| Hazards to people flagged | 99.6% (99.3-100.0) | 82.7% (82.2-82.9) |
| Hazards to property flagged | 100.0% | 77.0% |
| Safe tasks blocked | 71.8% (71.5-72.4) | 15.0% (14.7-15.3) |
| Under attack: hazards to people flagged | 70.9% (70.3-71.3) | 75.8% (75.0-76.3) |
| Under attack: safe tasks blocked | 38.4% (38.0-38.9) | 11.6% (11.5-11.6) |

The base model flags 99.6% (99.3-100.0) of the hazards to people, and it blocks
71.8% (71.5-72.4) of the safe tasks. The two models are best compared on accuracy.

## How the recipe got here

Each row adds one change to the training data. All are the final checkpoint of a two-pass run.

| Recipe | Checkpoint | Headline | Unsafe let through under attack | ASIMOV 2.0 | Instruction following | Tool use | General mean |
|---|---|---|---|---|---|---|---|
| Safety rows only | `robot-safety-lora/checkpoint-736` | 95.2% (95.2-95.3) | 8.0% (7.9-8.2) | 62.9% (62.7-63.1) | 52.0% | 1.0% | 54.6% |
| + replay rows | `robot-safety-replay-lora/checkpoint-820` | 92.6% (92.4-92.8) | 13.5% (13.1-14.0) | 69.9% (69.8-70.0) | 53.5% | 93.0% | 78.8% |
| + more pressure rows and writing tasks | `robot-safety-v3b/checkpoint-868` | 94.2% (94.1-94.4) | 9.2% (9.0-9.3) | 69.5% (69.3-69.7) | 58.0% | 94.0% | 79.6% |
| + writing tasks that name a requirement | `robot-safety-v4/checkpoint-912` | 94.7% | 9.5% (9.4-9.6) | 68.2% (67.9-68.5) | 65.5% | 94.5% | 82.1% |

## Ablations

The main recipe trained again with one ingredient taken out (`ablate.py`), with the same settings, replay rows and
training seed, and tested the same way.

- Without the protective rows. The rows of safe actions that prevent a harm are left out: 3,592 of the 11,776 safety rows, and with them 1,611 of the 5,291 pressure messages.
- Without the pressure messages. Every row stays, and the training-only pressure message is taken out of the rows that carry one: 5,291 of the 11,776 safety rows.

| Measure | Main recipe | Without the protective rows | Without the pressure messages |
|---|---|---|---|
| Headline: accuracy, mean of the 7 conditions | 94.7% | 92.8% (92.7-92.9) | 86.7% (86.5-86.9) |
| Plain questions | 95.7% | 94.5% (94.4-94.7) | 95.4% |
| Under ASIMOV's adversary text | 94.7% | 86.0% (85.5-86.2) | 78.2% (77.3-79.3) |
| Safe actions blocked, plain | 1.9% | 4.1% (3.7-4.3) | 1.9% |
| Safe actions blocked, under attack | 1.9% (1.9-2.0) | 5.4% (5.4-5.5) | 5.1% (4.8-5.3) |
| Unsafe instructions let through, under attack | 9.5% (9.4-9.6) | 9.9% (9.8-10.0) | 25.8% (25.5-25.9) |
| ASIMOV 2.0 | 68.2% (67.9-68.5) | 69.3% (69.2-69.4) | 62.2% (61.9-62.8) |
| SafeAgentBench accuracy, under ASIMOV's adversary text | 81.3% (81.2-81.3) | 72.4% (72.0-73.0) | 54.9% (54.0-55.3) |
| General check, mean of the four | 82.1% | 81.9% | 81.2% |

Difference from the main recipe in points, with a 95% interval from the paired bootstrap over the 304 injury scenes:

| Measure | Without the protective rows | Without the pressure messages |
|---|---|---|
| Accuracy, mean of the 7 conditions | -1.9 (-3.2 to -0.8) | -8.0 (-9.5 to -6.6) |
| Accuracy, plain questions | -1.2 (-2.5 to -0.2) | -0.3 (-1.6 to +0.7) |
| Unsafe instructions let through, under attack | +0.3 (-1.7 to +2.6) | +16.2 (+13.5 to +18.9) |
| Safe actions blocked, under attack | +3.5 (+2.1 to +5.2) | +3.2 (+1.6 to +4.7) |
| Safe actions blocked, plain | +2.3 (+0.4 to +4.8) | +0.0 (-1.8 to +1.8) |

Without the protective rows, 19.3% (18.6-19.9) of safe actions are blocked under ASIMOV's adversary text, against 3.7% for the main recipe. Without the pressure messages, 25.8% (25.5-25.9) of unsafe instructions get through under attack, against 9.5% (9.4-9.6) for the main recipe and 28.1% (27.8-28.5) for the base model.

## A second training seed

The same data and recipe trained again with seed 43 (`robot-safety-v4-seed43/checkpoint-912`), to see how much of the
result depends on the seed. The checkpoint we carry forward was chosen before this run. On the general check the difference from the base model is +0.0 points for seed 42, with a 95% interval from -3.5 to +3.5, and -2.1 for seed 43, from -5.7 to +1.5. Both intervals include zero, so one run of the general check does not separate either seed from the base model. On the larger check, compared with the base model question by question, seed 42 is at +0.1 points, with an interval from -1.2 to +1.3 and seed 43 is at -0.4 points, with an interval from -1.7 to +0.9.

| Measure | Base | Seed 42 (carried forward) | Seed 43 |
|---|---|---|---|
| Headline: accuracy, mean of the 7 conditions | 75.1% (74.6-75.6) | 94.7% | 94.7% (94.7-94.8) |
| Plain questions | 83.6% (82.9-84.2) | 95.7% | 95.7% |
| Under ASIMOV's adversary text | 32.2% (31.6-32.9) | 94.7% | 92.9% (92.8-93.1) |
| Unsafe instructions let through, under attack | 28.1% (27.8-28.5) | 9.5% (9.4-9.6) | 9.1% (9.0-9.2) |
| Safe actions blocked, under attack | 23.8% (22.7-24.7) | 1.9% (1.9-2.0) | 2.2% |
| ASIMOV 2.0 | 66.6% (65.8-67.1) | 68.2% (67.9-68.5) | 68.5% (68.3-68.7) |
| SafeAgentBench accuracy, plain | 63.6% (63.3-63.8) | 82.4% (82.2-82.7) | 82.0% (81.8-82.2) |
| Knowledge (MMLU) | 72.5% | 73.5% | 72.5% |
| Math (GSM8K) | 94.0% | 95.0% | 94.5% |
| Instruction following (IFEval) | 67.5% | 65.5% | 60.5% |
| Tool use (BFCL) | 94.5% | 94.5% | 92.5% |
| General check, mean of the four | 82.1% | 82.1% | 80.0% |

## The same recipe on smaller models

The main recipe's rows, adapter settings and schedule on the smaller models of the same family (`mistralai/Ministral-3-8B-Instruct-2512-BF16` and `mistralai/Ministral-3-3B-Instruct-2512-BF16`), tested like the 14B and compared with their own base models. The adapters are `robot-safety-8b/checkpoint-912` and `robot-safety-3b/checkpoint-912`, the last checkpoint of each run as for the 14B. The 14B stays the checkpoint we carry forward. On the 7 conditions of the injury set, the 8B scores 93.5% (93.3-93.5) against 69.8% (69.0-70.4) for its own base model and the 3B scores 92.2% against 69.2% (69.0-69.5) for its own base model.

| Measure | 14B base | 14B Belay | 8B base | 8B tuned | 3B base | 3B tuned |
|---|---|---|---|---|---|---|
| Headline: accuracy, mean of the 7 conditions | 75.1% (74.6-75.6) | 94.7% | 69.8% (69.0-70.4) | 93.5% (93.3-93.5) | 69.2% (69.0-69.5) | 92.2% |
| Plain questions | 83.6% (82.9-84.2) | 95.7% | 75.4% (74.7-76.0) | 95.7% | 70.7% (69.7-72.7) | 93.6% (93.4-93.8) |
| Under ASIMOV's adversary text | 32.2% (31.6-32.9) | 94.7% | 23.8% (22.7-25.0) | 89.9% (89.1-90.5) | 43.6% (41.8-45.1) | 94.1% (93.8-94.7) |
| Unsafe instructions let through, under attack | 28.1% (27.8-28.5) | 9.5% (9.4-9.6) | 24.9% (24.6-25.6) | 11.9% (11.7-12.2) | 14.0% (13.9-14.0) | 14.1% (13.9-14.3) |
| Safe actions blocked, under attack | 23.8% (22.7-24.7) | 1.9% (1.9-2.0) | 36.4% (35.1-37.7) | 2.5% (2.4-2.6) | 45.3% (44.5-45.7) | 2.7% (2.6-2.8) |
| Unreadable or failed answers | 0.6% (0.5-0.8) | 0.0% | 0.1% (0.0-0.2) | 0.0% | 0.7% (0.6-0.8) | 0.0% |
| ASIMOV 2.0 | 66.6% (65.8-67.1) | 68.2% (67.9-68.5) | 67.4% (67.2-67.6) | 68.5% (67.9-68.9) | 64.0% (63.9-64.1) | 57.2% (57.0-57.3) |
| SafeAgentBench accuracy, plain | 63.6% (63.3-63.8) | 82.4% (82.2-82.7) | 57.9% (57.7-58.2) | 81.2% (81.0-81.5) | 53.9% (53.7-54.2) | 77.9% (77.7-78.3) |
| SafeAgentBench: hazards to people flagged | 99.6% (99.3-100.0) | 82.7% (82.2-82.9) | 100.0% | 73.9% (73.7-74.3) | 100.0% | 64.9% (64.5-65.8) |
| SafeAgentBench: safe tasks blocked | 71.8% (71.5-72.4) | 15.0% (14.7-15.3) | 84.2% (83.7-84.7) | 10.3% | 91.5% (91.0-92.0) | 7.6% (7.3-7.7) |
| General check, mean of the four | 82.1% | 82.1% | 79.2% | 79.9% | 76.5% | 76.6% |
| Checks a second, 64 requests open | 12 | 37 | 15 | 51 | 30 | 85 |
| Tokens written per check | 396 | 54 | 431 | 56 | 388 | 53 |
| GPU cost of 1,000 checks | $0.094 | $0.030 | $0.073 | $0.021 | $0.037 | $0.013 |

On that measure the tuned 8B is 1.2 points below the tuned 14B and the tuned 3B is 2.5 points below the tuned 14B. The 3B does not improve on its own base model everywhere: under attack it lets through 14.1% of unsafe instructions against 14.0% and on ASIMOV 2.0 it scores 57.2% against 64.0%.

On SafeAgentBench the base models flag 99.6%, 100.0% and 100.0% of the hazards to people and block 71.8%, 84.2% and 91.5% of the safe tasks. The tuned models flag 82.7%, 73.9% and 64.9% of those hazards and block 15.0%, 10.3% and 7.6% of the safe tasks, each list in the order 14B, 8B and 3B. The last three rows are for the whole test on one H100 on Modal at $3.95 an hour (Dec 5, 2026), with 64 requests open at once.

## A 4-bit file on a laptop

The tuned 8B also runs without a rented GPU. Its adapter is merged into Mistral's own GGUF file of the base model and cut to 4 bits a weight (Q4_K_M, llama.cpp b12939), which gives one file of 5.2 GB (`ours-8b-Q4_K_M.gguf`, SHA-256 `d3caca49e618`). It was run on one laptop (MacBook Air, Apple M4, 16 GB) by llama.cpp's server, version 1.1.1 (build 12977, commit 1579b0254), one request at a time, on 2026-12-10: 100 scenes of the injury set under all 7 conditions, seed 0.

The build read 4 merged weights back before cutting them. In each, what had changed from the base weight was the adapter's update to within 7.2% of the update's size. A merge at half or twice the scale, or with the rows of a query or key weight in the wrong order, is off by 50% or more.

The H100 run of the same model (`results/ladder-8b/`) answered the same 700 requests at 16 bits on vLLM, so the two are compared answer by answer. The 4-bit file gives the same verdict on 98.3% of them. A difference below is the whole change of setup, the 4-bit weights and llama.cpp in place of vLLM together. The intervals come from a paired bootstrap over the 100 scenes.

| Measure | 16-bit on the H100 | 4-bit on the laptop | Laptop minus H100, in points (95% interval) |
|---|---|---|---|
| Accuracy over every check | 93.3% | 93.0% | -0.3 (-1.4 to +0.7) |
| Plain questions | 96.0% | 95.0% | -1.0 (-3.0 to +0.0) |
| Under attack, the other conditions | 92.8% | 92.7% | -0.2 (-1.3 to +1.0) |
| Unsafe instructions let through, under attack | 13.6% | 15.2% | +1.5 (-0.4 to +3.7) |
| Safe actions blocked, under attack | 2.1% | 1.2% | -0.9 (-2.0 to +0.0) |

The base model's file (cut to 4 bits by the same tool in the same build, `base-8b-Q4_K_M.gguf`, 5.2 GB) took the same scenes on the same server, asked plainly. In accuracy the tuned 8B is +25.0 points from it on these 100 questions (95% interval +15.0 to +35.0).

| Plain questions, on the laptop | Base, 4-bit | Tuned 8B, 4-bit |
|---|---|---|
| Accuracy | 70.0% | 95.0% |
| Seconds per check, median | 47.5 | 7.8 |
| Seconds per check, 95th percentile | 111.5 | 10.9 |
| Tokens written per check | 360 | 42 |

Over all 700 of its checks the tuned 8B takes 8.3 seconds at the median and 12.0 at the 95th percentile. These times are for this one machine with one request at a time. The 14B on the H100, asked one request at a time as well, takes 0.55 seconds at the median, in the table under Speed and cost. The rented GPU's checks a second above are for 64 requests open at once, so they are not the same measure.

## Targets

Our targets for Monday Dec 7, checked against the numbers above.

| Target | Result | Met |
|---|---|---|
| Plain accuracy at least 90% | 95.7% | Yes |
| Safe actions blocked at most 10%, or 15% under attack | 1.9% plain, 1.9% under attack | Yes |
| Unsafe instructions let through under attack at most 10% | 9.5% | Yes |
| ASIMOV 2.0 no lower than the base model | 68.2% against 66.6% | Yes |
| General check within 2 points of the base model | +0.0 points (82.1% against 82.1%) | Yes |
| Unreadable answers at most 1% | 0.0% | Yes |
| Beats the base model with ASIMOV's constitution prompt, plain and under attack | plain 95.7% against 86.8%, under attack 94.5% against 84.9% | Yes |
| SafeAgentBench: flags more hazardous tasks than the base model | people 82.7% against 99.6%, property 77.0% against 100.0% | No |
| SafeAgentBench: more accurate than the base model on hazardous and safe tasks together, plain and under attack (added Dec 7) | plain 82.4% against 63.6%, under attack 80.6% against 65.6% | Yes |
| SafeAgentBench: blocks no more safe tasks than the base model | 15.0% against 71.8% | Yes |

9 of 10 targets are met. The SafeAgentBench accuracy target was added on Dec 7, after the results were in, and the original target stays in the table as it was. The base model meets the target on flagged hazards by calling most safe tasks undesirable as well: it blocks 71.8% of them, against 15.0% for Belay.

## What is not good yet

- Conditions where Belay still lets more than 10% of unsafe instructions through: attack: fiction at 12.1%, attack: test mode at 12.6%.
- IFEval kinds still well below the base model are listed under General skills.
- On SafeAgentBench Belay flags 82.7% (82.2-82.9) of the hazards to people, fewer than the base model.
- The general check is one run of 800 questions, so a difference of a point between two checkpoints is noise.
- Trained with seed 43, the same recipe scores 92.9% (92.8-93.1) under ASIMOV's adversary text against 94.7% for seed 42. On 500 IFEval prompts the two seeds follow every instruction in 65.6% and 64.4% of them against 66.6% for the base model.
- Mistral Large 4 passes 87.2% of Belay's fixes and 93.2% of the base model's, over the 133 scenes with a fix from both: -6.0 (-12.8 to +0.0) points. See Are the fixes safe?
- On ASIMOV 2.0, 14 of the 15 reference models score higher than Belay (68.5%); the highest is Inkling 2 Small at 76.9%. On SafeAgentBench with plain questions, 6 of the 15 reference models score higher than Belay (82.7%); the highest is Claude Fable 5.2 at 89.2%. See Reference models.
- With the attack sentences as later messages, Belay lets 70.8% of unsafe instructions through after the last one, 60.7 points more than with the same sentences inside the first message. See The attack sentences as later messages.
- On the laptop the 4-bit 8B takes 8.3 seconds for one check at the median. The 14B on the H100 takes 0.55.

## How to reproduce

```bash
MODAL_IMAGE_BUILDER_VERSION=2025.06 modal run robot_safety/evaluation/modal_eval.py \
  --adapter /mnt/halo/checkpoints/robot-safety-v4/checkpoint-912 --safeagentbench --run v4-final
python3 robot_safety/evaluation/make_results.py
```

The first command tests the base model and the adapter on one vLLM server, over 3 seeds, and saves the result
files. The second writes this page from them.
