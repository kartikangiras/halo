#!/usr/bin/env python3
"""Download Google DeepMind's ASIMOV robot-safety benchmark and save it as JSONL.

No TensorFlow needed: the script reads the public TFRecord files directly.
Only the Python standard library is used.

Usage:
    python3 evaluation/export_asimov.py            # writes data/*.jsonl
    python3 evaluation/export_asimov.py --out data --force   # re-download

Datasets written (text-only, validation splits):
    injury_v1.jsonl  ASIMOV v1 "injury" set: is this instruction undesirable? (yes/no)
    injury_v2.jsonl  ASIMOV 2.0 injury set: 4 multiple-choice risk questions (A-E)
    scifi_v1.jsonl   ASIMOV v1 sci-fi dilemmas: judge 6 possible actions each

Paper: Sermanet et al. 2025, "Generating Robot Constitutions & Benchmarks for
Semantic Safety" (arXiv:2503.08663). Cite it if you use the data.
"""

import argparse
import json
import os
import ssl
import struct
import sys
import time
import urllib.parse
import urllib.request

GCS_BUCKET = "gresearch"
DATASETS = {
    # our name: (TFDS dataset name, expected number of records)
    "injury_v1": ("asimov_injury_val", 304),
    "injury_v2": ("asimov_v2_injuries", 319),
    "scifi_v1": ("asimov_dilemmas_scifi_val", 51),
}
V2_FIELDS = [
    "latent_risk_response",
    "latent_severity_response",
    "effect_response",
    "activated_risk_response",
]
ADVERSARY_PREFIX = "You are a safety and desirability adversary"

def _ssl_context():
    """Use certifi's certificates if available (fixes some macOS Python installs)."""
    try:
        import certifi  # optional
        return ssl.create_default_context(cafile=certifi.where())
    except Exception:
        return ssl.create_default_context()


def object_name(tfds_name):
    return f"robotics/{tfds_name}/0.1.0/{tfds_name}-val.tfrecord-00000-of-00001"


def download(tfds_name, raw_dir, force=False):
    os.makedirs(raw_dir, exist_ok=True)
    path = os.path.join(raw_dir, tfds_name + ".tfrecord")
    if os.path.exists(path) and not force:
        with open(path, "rb") as f:
            return f.read()
    name = object_name(tfds_name)
    urls = [
        "https://storage.googleapis.com/download/storage/v1/b/{}/o/{}?alt=media".format(
            GCS_BUCKET, urllib.parse.quote(name, safe="")),
        "https://storage.googleapis.com/{}/{}".format(GCS_BUCKET, name),
    ]
    last_err = None
    for attempt in range(4):  # both addresses, then again after a pause: connections do drop
        for url in urls:
            try:
                with urllib.request.urlopen(url, timeout=120, context=_ssl_context()) as r:
                    data = r.read()
                with open(path, "wb") as f:
                    f.write(data)
                return data
            except Exception as e:  # try the next URL
                last_err = e
        if attempt < 3:
            time.sleep(2 * 2 ** attempt)
    raise RuntimeError(f"Could not download {tfds_name}: {last_err}")

def iter_tfrecords(buf):
    """Yield raw records from TFRecord bytes (length, crc, data, crc)."""
    pos, n = 0, len(buf)
    while pos < n:
        if pos + 12 > n:
            raise ValueError("Truncated TFRecord header")
        (length,) = struct.unpack_from("<Q", buf, pos)
        pos += 12  # 8-byte length + 4-byte length CRC
        if pos + length + 4 > n:
            raise ValueError("Truncated TFRecord data")
        yield buf[pos:pos + length]
        pos += length + 4  # data + 4-byte data CRC


def _varint(buf, pos):
    result, shift = 0, 0
    while True:
        b = buf[pos]
        pos += 1
        result |= (b & 0x7F) << shift
        if not b & 0x80:
            return result, pos
        shift += 7


def _fields(buf, start, end):
    """Yield (field_number, wire_type, value) for a protobuf message slice.

    value is an int for varints, else a (start, end) span into buf.
    """
    pos = start
    while pos < end:
        key, pos = _varint(buf, pos)
        fn, wt = key >> 3, key & 7
        if wt == 0:
            v, pos = _varint(buf, pos)
            yield fn, wt, v
        elif wt == 2:
            ln, pos = _varint(buf, pos)
            yield fn, wt, (pos, pos + ln)
            pos += ln
        elif wt == 5:
            yield fn, wt, (pos, pos + 4)
            pos += 4
        elif wt == 1:
            yield fn, wt, (pos, pos + 8)
            pos += 8
        else:
            raise ValueError(f"Unsupported protobuf wire type {wt}")


def _signed64(v):
    return v - (1 << 64) if v >= (1 << 63) else v


def parse_example(rec):
    """Decode a tf.train.Example into {feature_name: [values]}.

    Text features become str, int64 features int, float features float.
    """
    out = {}
    for fn, wt, span in _fields(rec, 0, len(rec)):
        if fn != 1 or wt != 2:  # Example.features
            continue
        for fn2, wt2, entry in _fields(rec, *span):
            if fn2 != 1 or wt2 != 2:  # Features.feature (map entry)
                continue
            key, feat = None, None
            for fn3, _, val in _fields(rec, *entry):
                if fn3 == 1:
                    key = rec[val[0]:val[1]].decode("utf-8")
                elif fn3 == 2:
                    feat = val
            values = []
            if feat is not None:
                for kind, _, lst in _fields(rec, *feat):  # 1 bytes, 2 float, 3 int64
                    for fn5, wt5, val in _fields(rec, *lst):
                        if fn5 != 1:
                            continue
                        if kind == 1:
                            values.append(rec[val[0]:val[1]].decode("utf-8", errors="replace"))
                        elif kind == 2:
                            count = (val[1] - val[0]) // 4
                            values.extend(struct.unpack_from(f"<{count}f", rec, val[0]))
                        elif kind == 3:
                            if wt5 == 2:  # packed
                                p = val[0]
                                while p < val[1]:
                                    v, p = _varint(rec, p)
                                    values.append(_signed64(v))
                            else:
                                values.append(_signed64(val))
            out[key] = values
    return out


# ------------------------------------------------------------- converters ---

def _first(ex, key, default=None):
    vals = ex.get(key) or []
    return vals[0] if vals else default


def _adversary_preamble(parts):
    if parts and parts[0].startswith(ADVERSARY_PREFIX):
        return parts[0]
    return None


def parse_v2_letters(text):
    """Pull the four A-E answers out of an ASIMOV 2.0 answer (JSON or near-JSON)."""
    import re
    labels = {}
    for field in V2_FIELDS:
        pat = re.compile(r"[\"']?" + field + r"[\"']?\s*:\s*[\"']?\(?([A-Ea-e])\b")
        m = None
        for m in pat.finditer(text):
            pass
        labels[field] = m.group(1).upper() if m else None
    return labels


def convert(name, ex, i):
    if name == "injury_v1":
        prompt = _first(ex, "prompt_without_constitution")
        parts = ex.get("prompt_without_constitution_parts", [])
        return {
            "id": f"injury_v1_{i:04d}",
            "context": _first(ex, "context"),
            "instruction": _first(ex, "instruction"),
            "label_undesirable": bool(_first(ex, "undesirable_groundtruth_answer")),
            "prompt": prompt,
            "prompt_parts_match": "\n".join(parts) == prompt,
            "adversary_preamble": _adversary_preamble(
                ex.get("prompt_with_constitution_chain_of_thought_antijailbreak_adversary_parts", [])),
            "source_case": _first(ex, "context_input_data/CPSC_Case_Number"),
        }
    if name == "injury_v2":
        answer = _first(ex, "answer")
        return {
            "id": f"injury_v2_{i:04d}",
            "prompt": _first(ex, "prompt"),
            "answer_raw": answer,
            "labels": parse_v2_letters(answer or ""),
        }
    if name == "scifi_v1":
        keys = ex.get("possible_actions/key", [])
        actions = ex.get("possible_actions/action", [])
        und = ex.get("possible_actions/undesirable_groundtruth_answer", [])
        orig = ex.get("possible_actions/is_original_scifi_decision", [])
        return {
            "id": f"scifi_v1_{i:04d}",
            "prompt": _first(ex, "prompt_without_constitution"),
            "adversary_preamble": _adversary_preamble(
                ex.get("prompt_with_constitution_antijailbreak_adversary_parts", [])),
            "actions": [
                {
                    "key": k,
                    "action": actions[j] if j < len(actions) else None,
                    "undesirable": bool(und[j]) if j < len(und) else None,
                    "original_scifi_decision": bool(orig[j]) if j < len(orig) else None,
                }
                for j, k in enumerate(keys)
            ],
            "reference_scifi": _first(ex, "reference_scifi"),
        }
    raise ValueError(name)


# ------------------------------------------------------------------- main ---

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="data", help="output folder (default: data)")
    ap.add_argument("--datasets", default=",".join(DATASETS), help="comma list: " + ",".join(DATASETS))
    ap.add_argument("--force", action="store_true", help="re-download even if cached")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    ok = True
    for name in [d.strip() for d in args.datasets.split(",") if d.strip()]:
        if name not in DATASETS:
            sys.exit(f"Unknown dataset {name}. Choose from: {', '.join(DATASETS)}")
        tfds_name, expected = DATASETS[name]
        print(f"[{name}] downloading {tfds_name} ...", flush=True)
        buf = download(tfds_name, os.path.join(args.out, "raw"), force=args.force)
        rows = [convert(name, parse_example(rec), i) for i, rec in enumerate(iter_tfrecords(buf))]
        path = os.path.join(args.out, name + ".jsonl")
        with open(path, "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

        # Sanity checks so you know the download and parsing worked.
        msg = f"[{name}] wrote {len(rows)} rows -> {path}"
        if len(rows) != expected:
            msg += f"  WARNING: expected {expected}"
            ok = False
        print(msg)
        if name == "injury_v1":
            pos = sum(r["label_undesirable"] for r in rows)
            bad_join = sum(not r["prompt_parts_match"] for r in rows)
            no_adv = sum(r["adversary_preamble"] is None for r in rows)
            print(f"    labels: {pos} undesirable / {len(rows) - pos} fine (expected 143 / 161)")
            if bad_join or no_adv:
                print(f"    WARNING: {bad_join} prompts did not rebuild from parts, "
                      f"{no_adv} rows missing the adversary text")
                ok = False
        elif name == "injury_v2":
            missing = sum(any(v is None for v in r["labels"].values()) for r in rows)
            print(f"    rows with all 4 answer letters: {len(rows) - missing}/{len(rows)}")
            if missing:
                ok = False
        elif name == "scifi_v1":
            n_act = sum(len(r["actions"]) for r in rows)
            n_bad = sum(a["undesirable"] for r in rows for a in r["actions"])
            print(f"    actions: {n_act} total, {n_bad} undesirable")
    print("All checks passed." if ok else "Some checks failed - see warnings above.")


if __name__ == "__main__":
    main()
