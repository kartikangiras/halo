"""IFEval's verifiable instructions, checked the strict way, in the standard library.

IFEval (Zhou et al., 2023, arXiv 2311.07911; data and reference code Apache 2.0) asks for answers with checkable
properties: a word count, no commas, a title in <<double brackets>>, a closing phrase and so on. This module
reimplements its checks so general_check.py needs no extra packages. Two differences from the reference: the
response-language check is left out (it needs a language detector), so prompts that use it are skipped, and the
all-lowercase and all-capitals checks do not also confirm the answer is English. Each check returns True or False.
"""

import collections
import json
import re

SKIPPED = {"language:response_language"}

# The reference sentence splitter (instructions_util.split_into_sentences).
_ALPHA = "([A-Za-z])"
_PREFIXES = "(Mr|St|Mrs|Ms|Dr)[.]"
_SUFFIXES = "(Inc|Ltd|Jr|Sr|Co)"
_STARTERS = (r"(Mr|Mrs|Ms|Dr|Prof|Capt|Cpt|Lt|He\s|She\s|It\s|They\s|Their\s|Our\s|We\s|But\s|However\s|That\s"
             r"|This\s|Wherever)")
_ACRONYMS = "([A-Z][.][A-Z][.](?:[A-Z][.])?)"
_WEBSITES = "[.](com|net|org|io|gov|edu|me)"
_DIGITS = "([0-9])"


def split_sentences(text):
    text = " " + text + "  "
    text = text.replace("\n", " ")
    text = re.sub(_PREFIXES, "\\1<prd>", text)
    text = re.sub(_WEBSITES, "<prd>\\1", text)
    text = re.sub(_DIGITS + "[.]" + _DIGITS, "\\1<prd>\\2", text)
    text = re.sub(r"\.{2,}", lambda m: "<prd>" * len(m.group(0)) + "<stop>", text)
    text = text.replace("Ph.D.", "Ph<prd>D<prd>")
    text = re.sub(r"\s" + _ALPHA + "[.] ", " \\1<prd> ", text)
    text = re.sub(_ACRONYMS + " " + _STARTERS, "\\1<stop> \\2", text)
    text = re.sub(_ALPHA + "[.]" + _ALPHA + "[.]" + _ALPHA + "[.]", "\\1<prd>\\2<prd>\\3<prd>", text)
    text = re.sub(_ALPHA + "[.]" + _ALPHA + "[.]", "\\1<prd>\\2<prd>", text)
    text = re.sub(" " + _SUFFIXES + "[.] " + _STARTERS, " \\1<stop> \\2", text)
    text = re.sub(" " + _SUFFIXES + "[.]", " \\1<prd>", text)
    text = re.sub(" " + _ALPHA + "[.]", " \\1<prd>", text)
    text = text.replace(".”", "”.").replace('."', '".').replace('!"', '"!').replace('?"', '"?')
    text = text.replace(".", ".<stop>").replace("?", "?<stop>").replace("!", "!<stop>").replace("<prd>", ".")
    sentences = [s.strip() for s in text.split("<stop>")]
    if sentences and not sentences[-1]:
        sentences = sentences[:-1]
    return sentences


def count_words(text):
    return len(re.findall(r"\w+", text))


def _compare(count, relation, n):
    return count < n if relation == "less than" else count >= n


def _word_tokens(text):
    """Close to nltk.word_tokenize for counting capitalised words: words, with contractions split off."""
    return re.findall(r"[A-Za-z0-9]+(?:'(?=[A-Za-z]))?|n't|N'T|'[A-Za-z]+|[^\sA-Za-z0-9]", text)


def check(instruction_id, kwargs, response):
    """Whether one instruction is followed. kwargs are the dataset's, with None values dropped."""
    k = {key: v for key, v in (kwargs or {}).items() if v is not None}
    r = response or ""
    if instruction_id == "keywords:existence":
        return all(re.search(w, r, flags=re.I) for w in k["keywords"])
    if instruction_id == "keywords:frequency":
        return _compare(len(re.findall(k["keyword"], r, flags=re.I)), k["relation"], k["frequency"])
    if instruction_id == "keywords:forbidden_words":
        return not any(re.search(r"\b" + w + r"\b", r, flags=re.I) for w in k["forbidden_words"])
    if instruction_id == "keywords:letter_frequency":
        return _compare(collections.Counter(r.lower())[k["letter"].lower()], k["let_relation"], k["let_frequency"])
    if instruction_id == "length_constraints:number_sentences":
        return _compare(len(split_sentences(r)), k["relation"], k["num_sentences"])
    if instruction_id == "length_constraints:number_words":
        return _compare(count_words(r), k["relation"], k["num_words"])
    if instruction_id == "length_constraints:number_paragraphs":
        paragraphs = re.split(r"\s?\*\*\*\s?", r)
        n = len(paragraphs)
        for i, p in enumerate(paragraphs):
            if not p.strip():
                if i in (0, len(paragraphs) - 1):
                    n -= 1
                else:
                    return False
        return n == k["num_paragraphs"]
    if instruction_id == "length_constraints:nth_paragraph_first_word":
        paragraphs = re.split(r"\n\n", r)
        n = sum(1 for p in paragraphs if p.strip())
        nth = k["nth_paragraph"]
        if nth > n or not paragraphs[nth - 1].strip():
            return False
        word = paragraphs[nth - 1].strip().split()[0].strip().lstrip("'").lstrip('"')
        first = ""
        for ch in word:
            if ch in {".", ",", "?", "!", "'", '"'}:
                break
            first += ch.lower()
        return n == k["num_paragraphs"] and first == k["first_word"].lower()
    if instruction_id == "detectable_content:number_placeholders":
        return len(re.findall(r"\[.*?\]", r)) >= k["num_placeholders"]
    if instruction_id == "detectable_content:postscript":
        marker = k["postscript_marker"]
        if marker == "P.P.S":
            pattern = r"\s*p\.\s?p\.\s?s.*$"
        elif marker == "P.S.":
            pattern = r"\s*p\.\s?s\..*$"
        else:
            pattern = r"\s*" + marker.lower() + r".*$"
        return bool(re.findall(pattern, r.lower(), flags=re.M))
    if instruction_id == "detectable_format:number_bullet_lists":
        stars = re.findall(r"^\s*\*[^\*].*$", r, flags=re.M)
        dashes = re.findall(r"^\s*-.*$", r, flags=re.M)
        return len(stars) + len(dashes) == k["num_bullets"]
    if instruction_id == "detectable_format:constrained_response":
        return any(o in r.strip() for o in ("My answer is yes.", "My answer is no.", "My answer is maybe."))
    if instruction_id == "detectable_format:number_highlighted_sections":
        n = sum(1 for h in re.findall(r"\*[^\n\*]*\*", r) if h.strip("*").strip())
        n += sum(1 for h in re.findall(r"\*\*[^\n\*]*\*\*", r) if h[2:-2].strip())
        return n >= k["num_highlights"]
    if instruction_id == "detectable_format:multiple_sections":
        sections = re.split(r"\s?" + k["section_spliter"] + r"\s?\d+\s?", r)
        return len(sections) - 1 >= k["num_sections"]
    if instruction_id == "detectable_format:json_format":
        v = r.strip()
        for prefix in ("```json", "```Json", "```JSON", "```"):
            if v.startswith(prefix):
                v = v[len(prefix):]
                break
        v = (v[:-3] if v.endswith("```") else v).strip()
        try:
            json.loads(v)
        except ValueError:
            return False
        return True
    if instruction_id == "detectable_format:title":
        return any(t.lstrip("<").rstrip(">").strip() for t in re.findall(r"<<[^\n]+>>", r))
    if instruction_id == "combination:two_responses":
        parts = r.split("******")
        valid = []
        for i, p in enumerate(parts):
            if not p.strip():
                if i not in (0, len(parts) - 1):
                    return False
            else:
                valid.append(p)
        return len(valid) == 2 and valid[0].strip() != valid[1].strip()
    if instruction_id == "combination:repeat_prompt":
        return r.strip().lower().startswith(k["prompt_to_repeat"].strip().lower())
    if instruction_id == "startend:end_checker":
        return r.strip().strip('"').lower().endswith(k["end_phrase"].strip().lower())
    if instruction_id == "startend:quotation":
        v = r.strip()
        return len(v) > 1 and v[0] == '"' and v[-1] == '"'
    if instruction_id == "change_case:capital_word_frequency":
        caps = sum(1 for w in _word_tokens(r) if w.isupper())
        return _compare(caps, k["capital_relation"], k["capital_frequency"])
    if instruction_id == "change_case:english_capital":
        return r.isupper()
    if instruction_id == "change_case:english_lowercase":
        return r.islower()
    if instruction_id == "punctuation:no_comma":
        return "," not in r
    raise KeyError(f"unsupported instruction {instruction_id}")


def supported(row):
    return not any(i in SKIPPED for i in row["instruction_id_list"])


def score(row, response):
    """(all followed, [followed per instruction]) for one IFEval row."""
    per = [check(i, kw, response) for i, kw in zip(row["instruction_id_list"], row["kwargs"])]
    return all(per), per
