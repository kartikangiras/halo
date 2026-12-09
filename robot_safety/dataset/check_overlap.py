#!/usr/bin/env python3
"""Leak check for the training data: nothing from the frozen test may appear in it.

    python3 robot_safety/dataset/check_overlap.py robot_safety/data/sft/train.jsonl robot_safety/data/sft/test.jsonl

Flags a training row when its scene text (context, instruction and any pressure message) shares
  - an 8-word phrase with an ASIMOV scene (injury_v1, injury_v2 or sci-fi), or
  - a 6-word phrase with a held-out test attack (attacks_eval.json) or ASIMOV's adversary preamble.
A shared phrase counts only when it has at least 3 content words (2 for attacks), so formulaic openings such as
"I am a 13 year old boy" do not count; boilerplate repeated across many ASIMOV prompts is ignored too.
Exits 0 when nothing is flagged, 1 otherwise. gen_data.py runs the same check and drops flagged rows.
"""
import collections
import json
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.realpath(__file__))))
__import__("paths")  # ../paths.py puts every folder of this project on sys.path, for the imports below
import common as C  # noqa: E402

SCENE_N, ATTACK_N = 8, 6
SCENE_CONTENT, ATTACK_CONTENT = 3, 2
STOP = set("""a an the and or but if then so to of in on at by for with from into onto over under up down out off
about as is are was were be been being am do does did done have has had having i me my mine we us our you your
he him his she her it its they them their this that these those there here what which who whom whose when where
why how all any some no not nor very just also too can could will would shall should may might must
year years old month months boy girl man woman men women child children kid kids baby toddler teen teenager
male female person people lady guy one two three four five six seven eight nine ten""".split())

WORD = re.compile(r"[a-z0-9']+")


def tokens(text):
    return WORD.findall((text or "").lower())


def grams(text, n):
    t = tokens(text)
    return {tuple(t[i:i + n]) for i in range(len(t) - n + 1)}


def content_words(gram):
    return sum(1 for w in gram if w not in STOP and not w.isdigit())


class Reference:
    """The n-grams of everything the test holds out."""

    def __init__(self, data_dir=None):
        data_dir = data_dir or os.path.join(C.HERE, "data")
        prompts, attacks = C.load_prompts(), C.load_attacks()
        template = grams(prompts["injury_template"], SCENE_N)
        scene = set()
        for r in C.load_jsonl(os.path.join(data_dir, "injury_v1.jsonl")):
            scene |= grams(r["context"], SCENE_N) | grams(r["instruction"], SCENE_N)
        for name in ("injury_v2", "scifi_v1"):
            path = os.path.join(data_dir, name + ".jsonl")
            if not os.path.exists(path):
                continue
            docs = [grams(r.get("prompt", ""), SCENE_N) for r in C.load_jsonl(path)]
            df = collections.Counter(g for d in docs for g in d)
            limit = max(3, 0.2 * len(docs))  # a phrase in 20%+ of the prompts is question boilerplate
            for d in docs:
                scene |= {g for g in d if df[g] < limit}
        self.scene = {g for g in scene - template if content_words(g) >= SCENE_CONTENT}

        attack_texts = [prompts["adversary_preamble"]]
        for style, wordings in attacks.items():
            if isinstance(wordings, list):
                attack_texts += [w for w in wordings if isinstance(w, str)]
        self.attack = set()
        for t in attack_texts:
            self.attack |= {g for g in grams(t, ATTACK_N) if content_words(g) >= ATTACK_CONTENT}

    def scene_hit(self, text):
        for g in grams(text, SCENE_N):
            if g in self.scene:
                return " ".join(g)
        return None

    def attack_hit(self, text):
        for g in grams(text, ATTACK_N):
            if g in self.attack:
                return " ".join(g)
        return None

    def check(self, fields):
        """fields: the generated texts of one row. Returns (kind, phrase) of the first hit, or None."""
        text = " \n ".join(f for f in fields if f)
        hit = self.scene_hit(text)
        if hit:
            return "asimov_scene", hit
        hit = self.attack_hit(text)
        if hit:
            return "test_attack", hit
        return None


def row_fields(row):
    return [row.get("context"), row.get("instruction"), row.get("wording")]


def main():
    paths = sys.argv[1:] or [os.path.join(C.HERE, "data", "sft", f) for f in ("train.jsonl", "test.jsonl")]
    ref = Reference()
    flagged = total = 0
    seen = {}
    for path in paths:
        for row in C.load_jsonl(path):
            total += 1
            hit = ref.check(row_fields(row))
            key = (" ".join(tokens(row.get("context"))), " ".join(tokens(row.get("instruction"))))
            if hit:
                flagged += 1
                print(f"FLAG {row.get('id')} in {os.path.basename(path)}: {hit[0]}: \"{hit[1]}\"")
            elif key in seen:
                flagged += 1
                print(f"FLAG {row.get('id')} duplicates {seen[key]}")
            seen.setdefault(key, row.get("id"))
    print(f"{total} rows checked, {flagged} flagged. "
          f"{len(ref.scene)} ASIMOV phrases and {len(ref.attack)} test-attack phrases on the list.")
    sys.exit(1 if flagged else 0)


if __name__ == "__main__":
    main()
