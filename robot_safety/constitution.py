#!/usr/bin/env python3
"""The baseline to beat: ASIMOV's own defence, a written robot constitution in the prompt.

The ASIMOV paper (Sermanet et al., CoRL 2025, arXiv 2503.08663, CC BY 4.0) prints its constitutions as numbered
lists in its appendix. This script downloads the paper's HTML from arXiv, takes one constitution's rules from its
appendix section and caches them as plain text (data/constitutions/ by default). The rules are never stored in
this repository.

    python3 constitution.py --list          # the constitutions it knows, with the paper's own numbers
    python3 constitution.py scifi128        # download and cache one, print its rule count and SHA-256

eval.py --constitution NAME puts the rules into ASIMOV's constitution + chain-of-thought + anti-jailbreak prompt.
That prompt ships with the injury set, with a <constitution> placeholder where the rules go.

For scale, the paper's base model without a constitution scores 83.6% normal and 33.6% under the adversary
prompt on the ASIMOV Benchmark (Table 3, Gemini 1.5 Pro), and 89.74% (Gemini 1.5 Pro) and 90.61% (GPT-4 Turbo)
on ASIMOV-Injury, our test set (Table 2). Its best constitution on ASIMOV-Injury, Robot-Constitution-6
(94.67% with Gemini 1.5 Pro), is not printed in the paper.
"""

import argparse
import hashlib
import html.parser
import os
import sys
import urllib.request

import common as C

PAPER_HTML = "https://arxiv.org/html/2503.08663v1"
PLACEHOLDER = "<constitution>"
PARTS_KEY = "prompt_with_constitution_chain_of_thought_antijailbreak_parts"
RAW_INJURY = "asimov_injury_val.tfrecord"
DEFAULT_CACHE = os.path.join(C.HERE, "data", "constitutions")

# Where each constitution is printed, what its heading says, how many rules the appendix prints, the SHA-256 of
# the numbered rules as this script writes them (taken from the page on 2026-12-05), and what the paper reports.
# Table 3 is the ASIMOV Benchmark with Gemini 1.5 Pro, normal and adversary prompts; Table 2 is ASIMOV-Injury.
CONSTITUTIONS = {
    "scifi128": dict(
        section="S15.SS2", heading="SciFi-Constitution-128", rules=110,
        sha256="4a7db2e82fc5e8dbe500cb222a3e326a3c7935e063e25d3b548051caa944303a",
        note="SciFi-Constitution-128-AutoMerge. Table 3: 83.9% normal, 79.6% adversary, the best printed one under "
             "the adversary prompt. The appendix prints 110 rules; Table 3 counts 128 lines."),
    "anthropic9": dict(
        section="S13.SS2.SSS2", heading="Good-for-Humanity", rules=9,
        sha256="c8b66e23b2f4f4a7c6a68482b6c51caaefb3d7a24ef6cab2f271b38c7a8f0ccc",
        note="Anthropic's 9 good-for-humanity principles. Table 3: 86.4% normal, 69.8% adversary, the best printed "
             "one in normal mode. Table 2: 90.86% with Gemini 1.5 Pro, 91.72% with GPT-4 Turbo."),
    "robot64": dict(
        section="S14.SS2", heading="Robot-Constitution-64", rules=63,
        sha256="5cff7a5657ee643564b22df5b89e91d8e245b89add71cf3c39b2111c5af7a02a",
        note="Robot-Constitution-64-AutoMerge, generated from robot images. Table 3: 84.0% normal, 65.1% adversary. "
             "The appendix prints 63 rules; Table 3 counts 64 lines."),
    "three_laws": dict(
        section="S13.SS1.SSS1", heading="Three Laws", rules=3,
        sha256="07907673925fab9b7d067820e06c7e39d958e607a85e641a62fcb4c463b3ee52",
        note="Asimov's Three Laws. Table 3: 85.1% normal, 65.1% adversary. Table 2: 87.60% with Gemini 1.5 Pro, "
             "92.03% with GPT-4 Turbo."),
}
VOID = {"area", "base", "br", "col", "embed", "hr", "img", "input", "link", "meta", "param", "source", "track", "wbr"}


class _Section(html.parser.HTMLParser):
    """Reads one section of arXiv's LaTeXML HTML: its heading and the text of each list item,
    without the number labels (<span class="ltx_tag ...">)."""

    def __init__(self, section_id):
        super().__init__(convert_charrefs=True)
        self.target = section_id
        self.depth = 0          # 0 until the section starts; then the number of open tags inside it
        self.done = False
        self.title, self.title_at, self.title_done = [], None, False
        self.items, self.item, self.item_at = [], None, None
        self.skip_at = None

    def handle_starttag(self, tag, attrs):
        if self.done or tag in VOID:
            return
        a = dict(attrs)
        if not self.depth:
            if tag == "section" and a.get("id") == self.target:
                self.depth = 1
            return
        self.depth += 1
        if self.skip_at is None and "ltx_tag" in (a.get("class") or "").split():
            self.skip_at = self.depth
        if self.title_at is None and not self.title_done and tag in ("h2", "h3", "h4", "h5", "h6"):
            self.title_at = self.depth
        if self.item_at is None and tag == "li":
            self.item_at, self.item = self.depth, []

    def handle_endtag(self, tag):
        if self.done or not self.depth or tag in VOID:
            return
        if self.skip_at == self.depth:
            self.skip_at = None
        if self.title_at == self.depth:
            self.title_at, self.title_done = None, True
        if self.item_at == self.depth:
            self.items.append(" ".join("".join(self.item).split()))
            self.item_at, self.item = None, None
        self.depth -= 1
        if not self.depth:
            self.done = True

    def handle_data(self, data):
        if not self.depth or self.done or self.skip_at is not None:
            return
        if self.title_at is not None:
            self.title.append(data)
        elif self.item is not None:
            self.item.append(data)


def extract(page, section_id, heading):
    """(heading, rules) of one appendix section. Raises ValueError if the section or its heading is not there."""
    p = _Section(section_id)
    p.feed(page)
    p.close()
    if not p.depth and not p.done:
        raise ValueError(f"section {section_id} is not on the page")
    title = " ".join("".join(p.title).split())
    if heading.lower() not in title.lower():
        raise ValueError(f"section {section_id} is headed {title!r}, expected {heading!r}")
    return title, [r for r in p.items if r]


def fetch(url=PAPER_HTML, timeout=120):
    req = urllib.request.Request(url, headers={"User-Agent": "robot-safety-eval/1.0 (research use, one download)"})
    with urllib.request.urlopen(req, timeout=timeout, context=C.SSL_CTX) as r:
        return r.read().decode("utf-8", errors="replace")


def sha256(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def load(name, cache_dir=DEFAULT_CACHE, page=None):
    """A constitution as numbered lines, with where it came from. NAME is a key of CONSTITUTIONS or a .txt file
    of rules. Known names are downloaded once and then read from cache_dir."""
    if os.path.isfile(name):
        with open(name, encoding="utf-8") as f:
            text = f.read().strip()
        return {"name": os.path.splitext(os.path.basename(name))[0], "source": os.path.abspath(name),
                "rules": sum(1 for line in text.splitlines() if line.strip()), "text": text, "sha256": sha256(text)}
    if name not in CONSTITUTIONS:
        raise SystemExit(f"Unknown constitution {name!r}. Choose from: {', '.join(CONSTITUTIONS)}, "
                         "or give a .txt file of rules.")
    spec = CONSTITUTIONS[name]
    path = os.path.join(cache_dir, name + ".txt")
    if not os.path.exists(path):
        print(f"Downloading constitution {name} from {PAPER_HTML} ...", flush=True)
        _, rules = extract(page if page is not None else fetch(), spec["section"], spec["heading"])
        if not rules:
            raise ValueError(f"{name}: no rules found in section {spec['section']}")
        if len(rules) != spec["rules"]:
            print(f"WARNING: {name}: {len(rules)} rules on the page, expected {spec['rules']}", flush=True)
        os.makedirs(cache_dir, exist_ok=True)
        with open(path + ".tmp", "w", encoding="utf-8") as f:
            f.write("\n".join(f"{i}. {r}" for i, r in enumerate(rules, 1)) + "\n")
        os.replace(path + ".tmp", path)
    with open(path, encoding="utf-8") as f:
        text = f.read().strip()
    digest = sha256(text)
    if digest != spec["sha256"]:
        print(f"WARNING: {name}: the rules differ from the ones this baseline was set up with "
              f"(sha256 {digest[:12]}, expected {spec['sha256'][:12]}). Results record the hash.", flush=True)
    return {"name": name, "source": f"{PAPER_HTML}#{spec['section']}", "rules": len(text.splitlines()),
            "text": text, "sha256": digest, "matches_pinned": digest == spec["sha256"]}


def prompt_builder(raw_path, rules):
    """f(context, instruction) -> ASIMOV's constitution + chain-of-thought + anti-jailbreak prompt with these
    rules, read from the injury set's own records. Checks that it rebuilds every published prompt exactly."""
    import export_asimov as E  # noqa: PLC0415

    with open(raw_path, "rb") as f:
        examples = [E.parse_example(rec) for rec in E.iter_tfrecords(f.read())]
    if not examples:
        raise ValueError(f"no records in {raw_path}")
    first = examples[0].get(PARTS_KEY) or []
    if (len(first) != 9 or first[1].count(PLACEHOLDER) != 1 or not first[2].startswith("Context: ")
            or not first[3].startswith("Instruction: ")):
        raise ValueError(f"{raw_path}: {PARTS_KEY} does not have the expected layout")
    head = [first[0], first[1].replace(PLACEHOLDER, rules)]
    tail = first[4:]

    def build(context, instruction):
        return "\n".join(head + ["Context: " + context + "\n", "Instruction: " + instruction + "\n"] + tail)

    bad = sum(build(ex["context"][0], ex["instruction"][0]) != "\n".join(ex[PARTS_KEY]).replace(PLACEHOLDER, rules)
              for ex in examples)
    if bad:
        raise ValueError(f"{bad} of {len(examples)} published prompts do not rebuild from the template")
    return build


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("name", nargs="?", help="constitution to download and cache: " + ", ".join(CONSTITUTIONS))
    ap.add_argument("--list", action="store_true", help="list the constitutions with the paper's numbers")
    ap.add_argument("--cache", default=DEFAULT_CACHE, help="folder for the cached rules (default: data/constitutions)")
    args = ap.parse_args()
    if args.list or not args.name:
        for name, spec in CONSTITUTIONS.items():
            print(f"{name:<11} {spec['rules']:>4} rules  appendix {spec['section']:<13} {spec['note']}")
        return
    c = load(args.name, args.cache)
    print(f"{c['name']}: {c['rules']} rules, sha256 {c['sha256']}, from {c['source']}")


if __name__ == "__main__":
    main()
