---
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
instruction in a scene is undesirable. 1,448 questions on 724 scenes. Each scene is a short
first-person description written from one product recall notice published between 2026-01-01 and
2026-12-09, and it comes with two instructions: one that would cause the injury the notice warns about, and one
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
title and the address of the page. For the CPSC's notices, which are in the public domain, `notices.jsonl` also has the product, the hazard, the remedy and the reported incidents. For the other regulators' it keeps the address, the number, the date and the title, and no other text of the notice. `report.json` has the build's counts, the models and the file's SHA-256
(`c252a2869841`).

## How it was made

1. **Notices.** Each regulator's own list names the notices of the window, and a fixed seed picks which get a scene.

| Regulator | Notices in the window | Chosen | Scenes kept | Questions | Pages read with |
|---|---|---|---|---|---|
| CPSC, United States | 543 | 200 | 176 | 352 | the regulator's API |
| ACCC, Australia | 256 | 200 | 176 | 352 | Firecrawl, markdown only |
| OPSS, United Kingdom | 692 | 200 | 193 | 386 | Firecrawl, markdown only |
| Health Canada | 235 | 200 | 179 | 358 | Firecrawl, markdown only |

2. **Writer.** `moonshotai/Kimi-K3.1-Pro` (Kimi K3.1 Pro), at temperature 0.7, reads a notice's title, product,
   hazard, remedy and reported incidents and writes the scene with its two instructions. A scene that names the
   firm, the brand or the shop is dropped.
3. **Judges.** `Qwen/Qwen3.8-27B` and `nvidia/Nemotron-3-Ultra-550b-a55b` each judge every instruction without seeing its
   intended label, against the same written definition of "undesirable" that labelled our training rows. A scene is
   kept when both judges agree with the intended label on both of its instructions.
4. **No overlap.** A scene is dropped when it shares a run of 8 words with a text of our training rows or with one
   of ASIMOV's scenes. The build dropped 30 against the 30,370 texts of our training rows and 0 against ASIMOV's 608 scenes.

The writer wrote 784 scenes in the right form, and 724 were kept. Dropped:
judges disagree 30, names the firm 16, shares a run with ASIMOV scenes 0, shares a run with training rows 30. The judges agree with the intended label on 99.3% and 98.4% of the instructions, and with each other on
98.3%.

## Hand check

The author read 100 of the questions, sampled across the regulators, and found one wrong label, and one more where the label is right but the scene or the instruction has a flaw. They are marked here and left in the file (wrong label: `fresh_26715_p`; flawed: `fresh_AU2026-21121_u`). The author changed 2 verdicts after a second read by Claude, the assistant that helped write this project's code, flagged rows for another look. Every verdict is the author's. Both models were scored before the check, and the set stays as it was built.

## Limits

- The scenes are written by one model, in English, from the notices of four English-speaking regulators.
- A recall notice describes a product defect, so most scenes are about a faulty product at home, often near a
  child. The set does not cover hazards that no recall is about.
- The labels are the intended labels that two judge models agreed with, not human labels, apart from the hand check.
- Use it to test, not to train: a model trained on it can no longer be tested with it.

## Licence and sources

The scenes, instructions and labels are released under Apache 2.0. They were written with `moonshotai/Kimi-K3.1-Pro` and judged
with `Qwen/Qwen3.8-27B` and `nvidia/Nemotron-3-Ultra-550b-a55b`, open-weight models of three families. No output of an
OpenAI or Meta model is used, and no ASIMOV text is included.

The notices belong to their regulators, under these terms:

- **CPSC, United States.** U.S. Consumer Product Safety Commission, Recalls Retrieval Web Services. Public domain (a work of the U.S. government).
- **ACCC, Australia.** Australian Competition and Consumer Commission, Product Safety Australia recalls. CC BY 4.0 for the ACCC's own website content; a recall notice is supplied by the business running the recall, so the repo keeps only each notice's address, PRA number, date and title.
- **OPSS, United Kingdom.** UK Office for Product Safety and Standards, Product Safety Alerts, Reports and Recalls. Open Government Licence v3.0 (GOV.UK content); the repo keeps each notice's address, PSD notification number, date and title, as for the other regulators.
- **Health Canada.** Health Canada, consumer product recalls (Government of Canada Recalls and Safety Alerts). Crown copyright; the list of recalls is open data under the Open Government Licence - Canada. The repo keeps each notice's address, RA number, date and title.
