#!/usr/bin/env python3
"""Turn a PEFT LoRA adapter for Ministral 3 into a GGUF adapter, the form llama.cpp merges into a GGUF model
(llama-export-lora) or loads beside one (llama-server --lora).

    python3 training/lora_gguf.py --adapter <checkpoint folder> --base-gguf <the base model as .gguf> \
        --hf <folder with the base model's Hugging Face weights> --out adapter.gguf
    python3 training/lora_gguf.py --check <merged .gguf> --base-gguf <...> --out adapter.gguf   # after the merge

A GGUF model calls its weights blk.N.attn_q.weight and so on, and llama.cpp's converter stores the rows of the
query and key weights of a Hugging Face Llama-family model in another order. This script assumes neither. For the
first and the last layer it reads each weight the adapter touches from both files, and the two must be the same
numbers, bit for bit, either as they are or with the rows regrouped. The order found for a weight is the order the
adapter's B matrix is written in, because B.A has the rows of B.

After llama-export-lora, check() reads a few merged weights back: what changed from the base weight must be the
adapter's update, scale x B.A.

The file reading is this script's own (safetensors and GGUF are both a header followed by raw numbers), so it needs
numpy and nothing else. Writing the adapter uses llama.cpp's gguf package. modal_gguf.py runs all of it.
"""

import argparse
import json
import os
import re
import struct
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.realpath(__file__))))
__import__("paths")  # ../paths.py puts every folder of this project on sys.path, for the import below
import grpo_fold  # noqa: E402  (scale(): the factor a PEFT adapter's B.A is multiplied by)

# The weights our adapters touch, by their Hugging Face name inside a layer, and what a GGUF file calls them.
MODULES = {"self_attn.q_proj": "attn_q", "self_attn.k_proj": "attn_k", "self_attn.v_proj": "attn_v",
           "self_attn.o_proj": "attn_output", "mlp.gate_proj": "ffn_gate", "mlp.up_proj": "ffn_up",
           "mlp.down_proj": "ffn_down"}
_LAYER = r"(?:^|\.)language_model\.(?:model\.)?layers\.(\d+)\.(" + "|".join(re.escape(m) for m in MODULES) + r")"
LORA_KEY = re.compile(_LAYER + r"\.lora_([AB])\.weight$")  # ...language_model.layers.3.mlp.up_proj.lora_A.weight
BASE_KEY = re.compile(_LAYER + r"\.weight$")
AS_IS = "as is"
F32, F16, BF16 = 0, 1, 30  # GGUF's numbers for the three float types this script reads
FLOATS = {F32: ("<f4", 4), F16: ("<f2", 2), BF16: ("<u2", 2)}
SAFETENSORS = {"F32": F32, "F16": F16, "BF16": BF16}
# GGUF's key-value types: the fixed-size ones by their struct format, then strings and arrays.
SCALARS = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d"}
STRING, ARRAY = 8, 9
KEPT = 16  # an array longer than this (the vocabulary, the merges) is kept as its length only


# ----------------------------------------------------------------------------------------------- reading ---
def as_float32(raw, kind, shape):
    """Raw little-endian numbers of a GGUF float type as a float32 array. bfloat16 is the top half of a float32."""
    import numpy as np  # noqa: PLC0415

    arr = np.frombuffer(raw, dtype=FLOATS[kind][0])
    if kind == BF16:
        arr = (arr.astype(np.uint32) << 16).view(np.float32)
    return arr.astype(np.float32, copy=False).reshape(shape)


def read_floats(path, kind, shape, at):
    count = 1
    for n in shape:
        count *= n
    with open(path, "rb") as f:
        f.seek(at)
        return as_float32(f.read(count * FLOATS[kind][1]), kind, shape)


def safetensors_index(path):
    """{tensor name: (float type, shape, where its bytes start)} for the float tensors of a safetensors file."""
    with open(path, "rb") as f:
        (size,) = struct.unpack("<Q", f.read(8))
        header = json.loads(f.read(size))
    return {name: (SAFETENSORS[info["dtype"]], tuple(info["shape"]), 8 + size + info["data_offsets"][0])
            for name, info in header.items() if name != "__metadata__" and info.get("dtype") in SAFETENSORS}


def gguf_index(path):
    """What a GGUF file holds: its key-value pairs, and for each tensor its shape in numpy's order (GGUF writes the
    dimensions the other way round), its type number and where its bytes start."""
    with open(path, "rb") as f:
        def read(fmt):
            return struct.unpack(fmt, f.read(struct.calcsize(fmt)))[0]

        def text():
            return f.read(read("<Q")).decode("utf-8", "replace")

        def value(kind):
            if kind == STRING:
                return text()
            if kind == ARRAY:
                item, n = read("<I"), read("<Q")
                if item in SCALARS and n > KEPT:
                    f.seek(n * struct.calcsize(SCALARS[item]), 1)
                    return {"items": n}
                values = [value(item) for _ in range(n)]
                return values if n <= KEPT else {"items": n}
            if kind not in SCALARS:
                raise SystemExit(f"{path}: unknown GGUF value type {kind}")
            return read(SCALARS[kind])

        if f.read(4) != b"GGUF":
            raise SystemExit(f"{path} is not a GGUF file")
        version = read("<I")
        if version not in (2, 3):
            raise SystemExit(f"{path}: GGUF version {version}; this script reads versions 2 and 3")
        n_tensors, n_pairs = read("<Q"), read("<Q")
        pairs = {}
        for _ in range(n_pairs):
            key = text()
            pairs[key] = value(read("<I"))
        infos = []
        for _ in range(n_tensors):
            name = text()
            dims = [read("<Q") for _ in range(read("<I"))]
            infos.append((name, tuple(reversed(dims)), read("<I"), read("<Q")))
        align = pairs.get("general.alignment", 32)
        start = -(-f.tell() // align) * align  # the tensor data begins at the next multiple of the alignment
    return pairs, {name: {"shape": shape, "type": kind, "at": start + offset} for name, shape, kind, offset in infos}


def gguf_tensor(path, info, name=""):
    if info["type"] not in FLOATS:
        raise SystemExit(f"{path}: {name or 'a tensor'} has GGUF type {info['type']}, not F32, F16 or BF16")
    return read_floats(path, info["type"], info["shape"], info["at"])


def hf_weights(folder):
    """{(layer, weight): (file, float type, shape, where its bytes start)} for the language model's weights in a
    folder of Hugging Face safetensors files (model-00001-of-0000N.safetensors, or model.safetensors)."""
    out = {}
    for name in sorted(os.listdir(folder)):
        if name.startswith("model") and name.endswith(".safetensors"):
            path = os.path.join(folder, name)
            for key, info in safetensors_index(path).items():
                m = BASE_KEY.search(key)
                if m:
                    out[(int(m.group(1)), m.group(2))] = (path,) + info
    return out


# ------------------------------------------------------------------------------------------- the adapter ---
def adapter_plan(names):
    """{(layer, weight): {"A": tensor name, "B": tensor name}} for a plain LoRA adapter. Stops on any tensor that
    is not an A or B matrix of one of MODULES, and on an A without its B."""
    plan = {}
    for name in names:
        m = LORA_KEY.search(name)
        if not m:
            raise SystemExit(f"{name}: not a LoRA A or B matrix of the language model's projections")
        plan.setdefault((int(m.group(1)), m.group(2)), {})[m.group(3)] = name
    for (layer, module), pair in plan.items():
        if set(pair) != {"A", "B"}:
            raise SystemExit(f"layer {layer} {module}: the adapter has only lora_{''.join(pair)}")
    if not plan:
        raise SystemExit("the adapter has no LoRA matrices")
    return plan


def head_order(rows, heads):
    """llama.cpp's regrouping of a query or key weight's rows as a list of old row numbers: within each head, the
    first and the second half of the rows alternate. It is the converter's
    weights.reshape(heads, 2, rows // heads // 2, ...).swapaxes(1, 2).reshape(weights.shape)."""
    half = rows // heads // 2
    return [h * 2 * half + t * half + i for h in range(heads) for i in range(half) for t in (0, 1)]


def row_orders(rows, heads):
    """The row orders a GGUF weight can have against its Hugging Face twin, by name: as it is, or regrouped for
    each head count given that divides the rows."""
    out = {AS_IS: None}
    for h in sorted({int(h) for h in heads if h}):
        if rows % (2 * h) == 0 and rows // h >= 2:
            out[f"halves of {h} heads alternate"] = head_order(rows, h)
    return out


def find_order(hf, gg, heads, what=""):
    """The name of the row order under which a Hugging Face weight is its GGUF twin, bit for bit."""
    import numpy as np  # noqa: PLC0415

    if hf.shape != gg.shape:
        raise SystemExit(f"{what}: {hf.shape} in the Hugging Face file and {gg.shape} in the GGUF file")
    gaps = {}
    for name, order in row_orders(hf.shape[0], heads).items():
        moved = hf if order is None else hf[order]
        if np.array_equal(moved, gg):
            return name
        gaps[name] = float(np.abs(moved - gg).max())
    raise SystemExit(f"{what}: the GGUF weight is not the Hugging Face weight in any row order tried. Largest "
                     f"difference per order: {gaps}. The two files may be different versions of the model.")


def write_adapter(path, arch, alpha, tensors, writer=None):
    """A GGUF adapter file as llama.cpp reads it: general.type adapter, adapter.type lora, the alpha it divides by
    the rank, and for every weight <its name>.lora_a and <its name>.lora_b."""
    if writer is None:
        from gguf import GGUFWriter as writer  # noqa: PLC0415, N813  (llama.cpp's own writer)
    out = writer(path, arch)
    out.add_string("general.type", "adapter")
    out.add_string("adapter.type", "lora")
    out.add_float32("adapter.lora.alpha", float(alpha))
    for name, data in tensors:
        out.add_tensor(name, data)
    out.write_header_to_file()
    out.write_kv_data_to_file()
    out.write_tensors_to_file()
    out.close()


def build(adapter_dir, base_gguf, hf_dir, out_path, writer=None):
    """Write the adapter in adapter_dir as a GGUF adapter for the model in base_gguf. hf_dir holds the same base
    model's Hugging Face weights, which settle the row order of each weight. Returns a record of what was done."""
    import numpy as np  # noqa: PLC0415

    with open(os.path.join(adapter_dir, grpo_fold.CONFIG)) as f:
        cfg = json.load(f)
    if cfg.get("modules_to_save") or cfg.get("bias", "none") != "none":
        raise SystemExit("the adapter trains more than LoRA matrices (modules_to_save or bias), which this does not "
                         "write")
    factor, rank = grpo_fold.scale(cfg), int(cfg["r"])  # scale() stops on DoRA and on per-module ranks
    weights = os.path.join(adapter_dir, grpo_fold.WEIGHTS)
    index = safetensors_index(weights)
    plan = adapter_plan(index)
    pairs, tensors = gguf_index(base_gguf)
    arch = pairs.get("general.architecture")
    heads = [pairs.get(f"{arch}.attention.head_count"), pairs.get(f"{arch}.attention.head_count_kv")]
    blocks = pairs.get(f"{arch}.block_count")
    if not arch or not blocks or not heads[0]:
        raise SystemExit(f"{base_gguf}: no architecture, layer count or head count in its key-value pairs")
    if max(layer for layer, _ in plan) >= blocks:
        raise SystemExit(f"the adapter has layer {max(layer for layer, _ in plan)} and the GGUF model {blocks} layers")

    base = hf_weights(hf_dir)
    orders, checked = {}, []
    for layer in sorted({0, blocks - 1}):
        for module in sorted({m for _, m in plan}):
            target = f"blk.{layer}.{MODULES[module]}.weight"
            if (layer, module) not in base or target not in tensors:
                raise SystemExit(f"layer {layer} {module}: not in {hf_dir}, or no {target} in {base_gguf}")
            path, kind, shape, at = base[(layer, module)]
            found = find_order(read_floats(path, kind, shape, at), gguf_tensor(base_gguf, tensors[target], target),
                               heads, target)
            if orders.setdefault(module, found) != found:
                raise SystemExit(f"{module}: row order '{orders[module]}' in one layer and '{found}' in another")
            checked.append(target)

    out = []
    for (layer, module), pair in sorted(plan.items()):
        target = f"blk.{layer}.{MODULES[module]}.weight"
        a, b = (read_floats(weights, *index[pair[k]]) for k in "AB")
        want = tensors[target]["shape"] if target in tensors else None
        if want is None or a.shape != (rank, want[1]) or b.shape != (want[0], rank):
            raise SystemExit(f"{target}: the GGUF weight is {want}, the adapter's A is {a.shape} and its B "
                             f"{b.shape}, at rank {rank}")
        order = row_orders(b.shape[0], heads)[orders[module]]
        out.append((target + ".lora_a", np.ascontiguousarray(a)))
        out.append((target + ".lora_b", np.ascontiguousarray(b if order is None else b[order])))
    write_adapter(out_path, arch, factor * rank, out, writer)

    # Read it back with this script's own reader, which the merge check relies on.
    got_pairs, got = gguf_index(out_path)
    name, data = out[1]
    same = (got_pairs.get("general.architecture") == arch and got_pairs.get("general.type") == "adapter"
            and got_pairs.get("adapter.type") == "lora" and set(got) == {n for n, _ in out}
            and abs(got_pairs.get("adapter.lora.alpha", 0) - factor * rank) < 1e-6
            and np.array_equal(gguf_tensor(out_path, got[name], name), data))
    if not same:
        raise SystemExit(f"{out_path} does not read back as it was written")
    return {"architecture": arch, "layers": blocks, "heads": heads, "rank": rank, "scale": factor,
            "alpha_written": factor * rank, "weights": len(plan), "row_orders": orders, "orders_checked_on": checked,
            "adapter_dtype": {F32: "F32", F16: "F16", BF16: "BF16"}[index[next(iter(index))][0]],
            "bytes": os.path.getsize(out_path)}


# ---------------------------------------------------------------------------------------- after the merge ---
def check_targets(names):
    """A few of an adapter's weights to check after a merge: the first query, key and down-projection weights, and
    the last weight of all."""
    names = sorted(names, key=lambda n: (int(n.split(".")[1]), n))
    picked = [next((n for n in names if f".{part}." in n), None) for part in ("attn_q", "attn_k", "ffn_down")]
    return sorted({n for n in picked + names[-1:] if n})


def rounding_size(values, kind):
    """The size of the rounding in an array stored as GGUF float type `kind`, as the root of the summed squares.
    A stored number is off by up to half the step between neighbouring floats there, so by a twelfth of the
    step squared on average."""
    import numpy as np  # noqa: PLC0415

    if kind in (F16, F32):
        as_stored = np.float16 if kind == F16 else np.float32
        step = np.spacing(np.abs(values).astype(as_stored)).astype(np.float64)
    else:  # bfloat16 keeps 8 bits of a number, so its step is 2 ** (exponent - 7)
        size = np.abs(values).astype(np.float64)
        step = np.where(size > 0, 2.0 ** (np.floor(np.log2(np.where(size > 0, size, 1.0))) - 7), 0.0)
    return float(np.sqrt((step ** 2).sum() / 12.0))


def check(base_gguf, merged_gguf, adapter_gguf, scale_slack=0.02, noise_slack=2.0, most=0.1):
    """For a few weights, what the merge changed (merged - base) against the adapter's update, scale x B.A. Each
    gets three numbers. scale_seen is how much of the update is in the change: 1 when all of it is there, 0.5 at
    half the scale, about 0 when the rows of a query or key weight are in the wrong order. off_by is the size of
    what is left of the change without the update, over the size of the update. rounding is the off_by that storing
    the merged weight in its float type predicts. The merged file holds 16-bit floats and an update is small
    beside the weight it is added to, so a right merge is off by a few hundredths (0.04 to 0.07 on the tuned 8B).
    Stops when a weight's scale_seen is not within scale_slack of 1, or its off_by is above both `most` and
    noise_slack times its rounding. The rounding also blurs scale_seen a little on a weight of few numbers, by
    about off_by over the root of their count, and four times that is allowed on top of scale_slack."""
    import numpy as np  # noqa: PLC0415

    (ap, at), (_, bt), (_, mt) = gguf_index(adapter_gguf), gguf_index(base_gguf), gguf_index(merged_gguf)
    if set(bt) != set(mt):
        raise SystemExit(f"{merged_gguf} does not have the base model's tensors: {sorted(set(bt) ^ set(mt))[:5]}")
    out = []
    for name in check_targets([n[:-len(".lora_a")] for n in at if n.endswith(".lora_a")]):
        a, b = (gguf_tensor(adapter_gguf, at[name + s], name + s) for s in (".lora_a", ".lora_b"))
        update = (ap["adapter.lora.alpha"] / a.shape[0]) * (b.astype(np.float64) @ a.astype(np.float64))
        merged = gguf_tensor(merged_gguf, mt[name], name)
        change = merged.astype(np.float64) - gguf_tensor(base_gguf, bt[name], name).astype(np.float64)
        size = float(np.linalg.norm(update))
        if not size:
            raise SystemExit(f"{name}: the adapter's update is all zeros, so the merge cannot be checked on it")
        out.append({"weight": name, "update_size": size,
                    "scale_seen": float((change * update).sum() / (update * update).sum()),
                    "off_by": float(np.linalg.norm(change - update)) / size,
                    "rounding": rounding_size(merged, mt[name]["type"]) / size, "count": update.size})
    bad = [r for r in out if abs(r["scale_seen"] - 1) > scale_slack + 4 * r["off_by"] / r.pop("count") ** 0.5
           or r["off_by"] > max(most, noise_slack * r["rounding"])]
    if bad or not out:
        raise SystemExit(f"the merged file does not hold base + update on {bad or 'any weight'}")
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--adapter", help="the PEFT adapter folder (adapter_config.json, adapter_model.safetensors)")
    ap.add_argument("--base-gguf", required=True, help="the base model as one GGUF file, F32, F16 or BF16")
    ap.add_argument("--hf", help="folder with the base model's Hugging Face safetensors files")
    ap.add_argument("--out", required=True, help="the GGUF adapter to write, or with --check the one to read")
    ap.add_argument("--check", help="a merged GGUF file to check against the base file and the adapter")
    args = ap.parse_args()
    if args.check:
        print(json.dumps(check(args.base_gguf, args.check, args.out), indent=1))
    elif args.adapter and args.hf:
        print(json.dumps(build(args.adapter, args.base_gguf, args.hf, args.out), indent=1))
    else:
        ap.error("give --adapter and --hf to write an adapter, or --check to check a merge")


if __name__ == "__main__":
    main()
