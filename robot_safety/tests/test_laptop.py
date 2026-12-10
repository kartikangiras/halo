"""Offline tests for the 4-bit laptop build: lora_gguf.py, install_llama.sh, modal_gguf.py's own functions,
laptop_eval.py and the page's section.

    python3 tests/test_laptop.py

The adapter conversion runs on a made-up model of two layers: its Hugging Face files, a GGUF base file written
the way llama.cpp's converter writes one (query and key rows regrouped), and a PEFT adapter. fake_llama_tools.py
stands in for llama.cpp's gguf package and for llama-export-lora and llama-quantize, and the whole build runs on
them. laptop_eval.py runs against fake_llama_server.py, which answers like mock_openai.py. install_llama.sh runs
with stand-ins for curl, git and cmake. No network, no GPU, no llama.cpp.
"""
import contextlib
import io
import json
import os
import runpy
import socket
import stat
import struct
import subprocess
import sys
import tarfile
import tempfile
from unittest import mock

import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "tests"))
__import__("paths")  # ../paths.py puts every folder of the project on sys.path, for the imports below
import common as C  # noqa: E402
import laptop_eval as LE  # noqa: E402
import lora_gguf as LG  # noqa: E402
import make_results as MR  # noqa: E402
from fake_llama_tools import Writer, bf16, to_bf16, write_safetensors  # noqa: E402

FAILS = []
LAYERS, HEADS, KV_HEADS, HEAD_DIM, WIDE, RANK, ALPHA = 2, 4, 2, 4, 24, 2, 4
HIDDEN, KV = HEADS * HEAD_DIM, KV_HEADS * HEAD_DIM
SHAPES = {"self_attn.q_proj": (HIDDEN, HIDDEN), "self_attn.k_proj": (KV, HIDDEN), "self_attn.v_proj": (KV, HIDDEN),
          "self_attn.o_proj": (HIDDEN, HIDDEN), "mlp.gate_proj": (WIDE, HIDDEN), "mlp.up_proj": (WIDE, HIDDEN),
          "mlp.down_proj": (HIDDEN, WIDE)}  # (out, in) of each weight the adapter touches


def check(name, cond, detail=""):
    print(("PASS " if cond else "FAIL ") + name + ("" if cond else f"  -> {detail}"))
    if not cond:
        FAILS.append(name)


def read(path):
    """A text file's content, or "" when it is not there."""
    if not os.path.exists(path):
        return ""
    with open(path) as f:
        return f.read()


def stops(fn):
    """The message a function stops with (SystemExit), or None when it returns."""
    try:
        fn()
    except SystemExit as e:
        return str(e) or "stopped"
    return None


# ------------------------------------------------------------------------------- made-up files on disk ---
def converter_permute(weights, n_head, n_head_kv):
    """llama.cpp's LlamaModel.permute, as its converter applies it to q_proj (n_head, n_head) and k_proj
    (n_head, n_kv_head)."""
    if n_head_kv is not None and n_head != n_head_kv:
        n_head = n_head_kv
    return (weights.reshape(n_head, 2, weights.shape[0] // n_head // 2, *weights.shape[1:])
            .swapaxes(1, 2).reshape(weights.shape))


def as_gguf(module, w):
    """A Hugging Face weight the way the converter stores it."""
    if module == "self_attn.q_proj":
        return converter_permute(w, HEADS, HEADS)
    if module == "self_attn.k_proj":
        return converter_permute(w, HEADS, KV_HEADS)
    return w


def make_model(folder, seed=0, plain_rows=False, weight_size=0.05, lora_size=0.1):
    """The made-up model on disk. Returns its Hugging Face weights and the adapter's matrices. plain_rows writes
    the GGUF base file with no rows regrouped, as a converter that does not regroup would. weight_size and
    lora_size are the spread of the weights and of the adapter's matrices."""
    rng = np.random.default_rng(seed)
    os.makedirs(os.path.join(folder, "hf"), exist_ok=True)
    os.makedirs(os.path.join(folder, "adapter"), exist_ok=True)
    weights = {(i, m): bf16(rng.normal(0, weight_size, shape).astype(np.float32))
               for i in range(LAYERS) for m, shape in SHAPES.items()}
    lora = {(i, m): (bf16(rng.normal(0, lora_size, (RANK, shape[1])).astype(np.float32)),
                     bf16(rng.normal(0, lora_size, (shape[0], RANK)).astype(np.float32)))
            for i in range(LAYERS) for m, shape in SHAPES.items()}
    embed = bf16(rng.normal(0, 0.05, (40, HIDDEN)).astype(np.float32))
    for i in range(LAYERS):  # one shard per layer, in the layout Mistral's Hugging Face repo has on disk
        shard = {f"language_model.model.layers.{i}.{m}.weight": weights[(i, m)] for m in SHAPES}
        shard[f"vision_tower.transformer.layers.{i}.attention.q_proj.weight"] = embed[:4]
        if i == 0:
            shard["language_model.model.embed_tokens.weight"] = embed
        write_safetensors(os.path.join(folder, "hf", f"model-0000{i + 1}-of-0000{LAYERS}.safetensors"), shard)
    write_safetensors(os.path.join(folder, "hf", "consolidated.safetensors"),
                      {"layers.0.attention.wq.weight": weights[(0, "self_attn.q_proj")]})

    base = Writer(os.path.join(folder, "base.gguf"), "mistral3")
    base.add_uint32("mistral3.block_count", LAYERS)
    base.add_uint32("mistral3.attention.head_count", HEADS)
    base.add_uint32("mistral3.attention.head_count_kv", KV_HEADS)
    base.add_float32("mistral3.rope.freq_base", 1000000.0)
    base.add_array("tokenizer.ggml.tokens", LG.STRING, [f"tok{i}" for i in range(40)])
    base.add_array("tokenizer.ggml.token_type", 5, list(range(40)))
    base.add_array("tokenizer.ggml.few", 4, [1, 2, 3])
    base.add_string("tokenizer.chat_template", "{{ bos_token }}{% for m in messages %}...{% endfor %}")
    base.add_tensor("token_embd.weight", to_bf16(embed), LG.BF16)
    for i in range(LAYERS):
        base.add_tensor(f"blk.{i}.attn_norm.weight", np.ones(HIDDEN, dtype=np.float32))
        for m in SHAPES:
            w = weights[(i, m)] if plain_rows else as_gguf(m, weights[(i, m)])
            base.add_tensor(f"blk.{i}.{LG.MODULES[m]}.weight", to_bf16(w), LG.BF16)
    base.close()

    write_safetensors(os.path.join(folder, "adapter", LG.grpo_fold.WEIGHTS), {
        f"base_model.model.model.language_model.layers.{i}.{m}.lora_{k}.weight": ab[j]
        for (i, m), ab in lora.items() for j, k in enumerate("AB")})
    with open(os.path.join(folder, "adapter", LG.grpo_fold.CONFIG), "w") as f:
        json.dump({"r": RANK, "lora_alpha": ALPHA, "use_rslora": False, "use_dora": False, "bias": "none",
                   "modules_to_save": None, "rank_pattern": {}, "alpha_pattern": {},
                   "base_model_name_or_path": "made-up/model"}, f)
    return weights, lora


def write_merged(folder, weights, lora, name="merged.gguf", wrong=None):
    """What llama-export-lora leaves: the base file with every adapted weight replaced by base + update as 16-bit
    floats, computed from the Hugging Face side and converted. wrong="order" adds the update without regrouping
    its rows, wrong="scale" adds half of it."""
    scale = ALPHA / RANK
    out = Writer(os.path.join(folder, name), "mistral3")
    out.add_tensor("token_embd.weight", np.zeros((40, HIDDEN), dtype=np.uint16), LG.BF16)
    for i in range(LAYERS):
        out.add_tensor(f"blk.{i}.attn_norm.weight", np.ones(HIDDEN, dtype=np.float32))
        for m in SHAPES:
            a, b = lora[(i, m)]
            update = scale * (b.astype(np.float64) @ a.astype(np.float64))
            if wrong == "order":
                merged = as_gguf(m, weights[(i, m)]).astype(np.float64) + update
            else:
                merged = as_gguf(m, weights[(i, m)].astype(np.float64) + update * (0.5 if wrong == "scale" else 1))
            out.add_tensor(f"blk.{i}.{LG.MODULES[m]}.weight", merged.astype(np.float16))
    out.close()
    return out.path


# -------------------------------------------------------------------------------------------- lora_gguf.py ---
def test_reading(tmp):
    check("bfloat16: 1.0, -2.5 and 0.15625 read back from their 16 bits",
          LG.as_float32(struct.pack("<3H", 0x3F80, 0xC020, 0x3E20), LG.BF16, (3,)).tolist() == [1.0, -2.5, 0.15625])
    check("float16 and float32 are read as they are",
          LG.as_float32(np.array([0.5, -3.0], dtype="<f2").tobytes(), LG.F16, (2,)).tolist() == [0.5, -3.0]
          and LG.as_float32(np.array([[0.1, 2.0]], dtype="<f4").tobytes(), LG.F32, (1, 2)).shape == (1, 2))
    path = os.path.join(tmp, "one.safetensors")
    data = bf16(np.arange(15, dtype=np.float32).reshape(3, 5) / 7)
    write_safetensors(path, {"first": data[:1], "second": data})
    index = LG.safetensors_index(path)
    check("safetensors: every tensor's type, shape and place, and the numbers at that place",
          set(index) == {"first", "second"} and index["second"][:2] == (LG.BF16, (3, 5))
          and np.array_equal(LG.read_floats(path, *index["second"]), data)
          and np.array_equal(LG.read_floats(path, *index["first"]), data[:1]), index)

    gguf = os.path.join(tmp, "one.gguf")
    w = Writer(gguf, "mistral3")
    w.add_uint32("mistral3.block_count", 7)
    w.add_float32("adapter.lora.alpha", 128.0)
    w.add_array("tokens", LG.STRING, [f"t{i}" for i in range(40)])
    w.add_array("types", 5, list(range(40)))
    w.add_array("few", 4, [1, 2, 3])
    w.add_string("after", "the arrays")
    w.add_tensor("a.weight", data)
    w.add_tensor("b.weight", to_bf16(data.T), LG.BF16)
    w.add_tensor("c.weight", data[0].astype(np.float16))
    w.close()
    pairs, tensors = LG.gguf_index(gguf)
    check("GGUF: the key-value pairs, with a long array kept as its length and a short one as it is",
          pairs["general.architecture"] == "mistral3" and pairs["mistral3.block_count"] == 7
          and pairs["adapter.lora.alpha"] == 128.0 and pairs["tokens"] == {"items": 40}
          and pairs["types"] == {"items": 40} and pairs["few"] == [1, 2, 3] and pairs["after"] == "the arrays", pairs)
    check("GGUF: each tensor's shape in numpy's order, its type and its numbers",
          tensors["a.weight"]["shape"] == (3, 5) and tensors["b.weight"]["shape"] == (5, 3)
          and tensors["b.weight"]["type"] == LG.BF16
          and np.array_equal(LG.gguf_tensor(gguf, tensors["a.weight"]), data)
          and np.array_equal(LG.gguf_tensor(gguf, tensors["b.weight"]), data.T)
          and np.array_equal(LG.gguf_tensor(gguf, tensors["c.weight"]), data[0].astype(np.float16)),
          {k: (v["shape"], v["type"]) for k, v in tensors.items()})
    check("GGUF: the tensor data starts on a multiple of 32 bytes, and each tensor too",
          all(t["at"] % 32 == 0 for t in tensors.values())
          and tensors["a.weight"]["at"] < tensors["b.weight"]["at"] < tensors["c.weight"]["at"])
    with open(os.path.join(tmp, "not.gguf"), "wb") as f:
        f.write(b"GGML" + b"\0" * 64)
    check("GGUF: another kind of file is refused", "is not a GGUF file" in (stops(
        lambda: LG.gguf_index(os.path.join(tmp, "not.gguf"))) or ""))
    q4 = dict(tensors["a.weight"], type=12)
    check("GGUF: a 4-bit tensor is refused rather than read as floats",
          "not F32, F16 or BF16" in (stops(lambda: LG.gguf_tensor(gguf, q4, "x")) or ""))


def test_orders():
    ok = True
    for rows, heads, kv in ((16, 4, 4), (8, 4, 2), (4096, 32, 32), (1024, 32, 8), (24, 3, 3)):
        w = np.arange(rows * 3, dtype=np.float32).reshape(rows, 3)
        ok = ok and np.array_equal(w[LG.head_order(rows, kv)], converter_permute(w, heads, kv))
    check("head_order: the row order of llama.cpp's regrouping, for query and key weights of several sizes", ok)
    names = list(LG.row_orders(1024, [32, 8]))
    check("row_orders: as it is, and one regrouping per head count that divides the rows",
          names == [LG.AS_IS, "halves of 8 heads alternate", "halves of 32 heads alternate"]
          and list(LG.row_orders(6, [4, None])) == [LG.AS_IS] and list(LG.row_orders(16, [4, 4])) == names[:1] + [
              "halves of 4 heads alternate"], names)
    w = np.random.default_rng(1).normal(size=(16, 5)).astype(np.float32)
    check("find_order: a weight is found as it is, and regrouped by the head count that was used",
          LG.find_order(w, w.copy(), [4, 2]) == LG.AS_IS
          and LG.find_order(w, converter_permute(w, 4, 4), [4, 2]) == "halves of 4 heads alternate"
          and LG.find_order(w, converter_permute(w, 4, 2), [4, 2]) == "halves of 2 heads alternate")
    other = w.copy()
    other[3, 2] += 0.5
    said = stops(lambda: LG.find_order(w, other, [4, 2], "blk.0.attn_q.weight")) or ""
    check("find_order: a weight that differs in one number stops the build, naming the weight and the gap",
          "blk.0.attn_q.weight" in said and "not the Hugging Face weight in any row order" in said and "0.5" in said,
          said)
    check("find_order: another shape stops the build",
          "(16, 5) in the Hugging Face file and (5, 16)" in (stops(lambda: LG.find_order(w, w.T, [4])) or ""))

    keys = [f"base_model.model.model.language_model.layers.{i}.{m}.lora_{k}.weight"
            for i in (0, 11) for m in ("self_attn.q_proj", "mlp.down_proj") for k in "AB"]
    plan = LG.adapter_plan(keys)
    check("adapter_plan: A and B of each weight, by layer, in the layout PEFT saves with today's transformers",
          set(plan) == {(0, "self_attn.q_proj"), (0, "mlp.down_proj"), (11, "self_attn.q_proj"),
                        (11, "mlp.down_proj")}
          and plan[(11, "mlp.down_proj")] == {"A": keys[6], "B": keys[7]}, plan)
    old = "base_model.model.language_model.model.layers.2.self_attn.k_proj.lora_A.weight"
    check("adapter_plan: the older layout, language_model.model.layers, is read too",
          list(LG.adapter_plan([old, old.replace("lora_A", "lora_B")])) == [(2, "self_attn.k_proj")])
    check("adapter_plan: a matrix on another module, a lone A, and an empty adapter each stop the build",
          "not a LoRA A or B matrix" in (stops(lambda: LG.adapter_plan(
              keys + ["base_model.model.model.vision_tower.transformer.layers.0.attention.q_proj.lora_A.weight"]))
              or "")
          and "only lora_A" in (stops(lambda: LG.adapter_plan(keys[:1])) or "")
          and "no LoRA matrices" in (stops(lambda: LG.adapter_plan([])) or ""))
    names = [f"blk.{i}.{m}.weight" for i in (0, 1, 10) for m in LG.MODULES.values()]
    check("check_targets: the first query, key and down-projection weights and the last weight of all",
          LG.check_targets(names) == ["blk.0.attn_k.weight", "blk.0.attn_q.weight", "blk.0.ffn_down.weight",
                                      "blk.10.ffn_up.weight"], LG.check_targets(names))


def test_build(tmp):
    folder = os.path.join(tmp, "model")
    weights, lora = make_model(folder)
    paths = [os.path.join(folder, p) for p in ("adapter", "base.gguf", "hf", "adapter.gguf")]
    made = LG.build(*paths, writer=Writer)
    check("build: every weight of the adapter is written, at its rank and scale",
          made["weights"] == LAYERS * len(SHAPES) and made["rank"] == RANK and made["scale"] == ALPHA / RANK
          and made["alpha_written"] == ALPHA and made["architecture"] == "mistral3" and made["layers"] == LAYERS
          and made["adapter_dtype"] == "BF16" and made["bytes"] == os.path.getsize(paths[3]), made)
    check("build: the query rows are found regrouped by the heads, the key rows by the key heads, the rest as "
          "they are, each on the first and the last layer",
          made["row_orders"] == {"self_attn.q_proj": "halves of 4 heads alternate",
                                 "self_attn.k_proj": "halves of 2 heads alternate",
                                 **{m: LG.AS_IS for m in SHAPES if m.split(".")[1] not in ("q_proj", "k_proj")}}
          and len(made["orders_checked_on"]) == 2 * len(SHAPES)
          and {n.split(".")[1] for n in made["orders_checked_on"]} == {"0", str(LAYERS - 1)}, made["row_orders"])
    pairs, tensors = LG.gguf_index(paths[3])
    check("build: the file is an adapter as llama.cpp reads one, for the base file's architecture",
          pairs == {"general.architecture": "mistral3", "general.type": "adapter", "adapter.type": "lora",
                    "adapter.lora.alpha": float(ALPHA)}
          and set(tensors) == {f"blk.{i}.{g}.weight.lora_{k}" for i in range(LAYERS) for g in LG.MODULES.values()
                               for k in "ab"}, pairs)
    a, b = lora[(1, "self_attn.q_proj")]
    got_a, got_b = (LG.gguf_tensor(paths[3], tensors[f"blk.1.attn_q.weight.lora_{k}"]) for k in "ab")
    down = LG.gguf_tensor(paths[3], tensors["blk.0.ffn_down.weight.lora_b"])
    check("build: A is written as it is, a query weight's B with its rows regrouped, a down-projection's B as it is",
          np.array_equal(got_a, a) and np.array_equal(got_b, converter_permute(b, HEADS, HEADS))
          and not np.array_equal(got_b, b) and np.array_equal(down, lora[(0, "mlp.down_proj")][1])
          and all(t["type"] == LG.F32 for t in tensors.values()))
    _, base = LG.gguf_index(paths[1])
    worst = 0.0
    for (i, m), (a, b) in lora.items():  # merging in the GGUF file's order is converting the merged weight
        name = f"blk.{i}.{LG.MODULES[m]}.weight"
        la, lb = (LG.gguf_tensor(paths[3], tensors[name + s]).astype(np.float64) for s in (".lora_a", ".lora_b"))
        in_gguf = LG.gguf_tensor(paths[1], base[name]).astype(np.float64) + ALPHA / RANK * (lb @ la)
        want = as_gguf(m, weights[(i, m)].astype(np.float64) + ALPHA / RANK * (b.astype(np.float64)
                                                                              @ a.astype(np.float64)))
        worst = max(worst, float(np.abs(in_gguf - want).max()))
    check("build: for every weight, base + update in the GGUF file is the converted (base + update) of the "
          "Hugging Face side", worst < 1e-12, worst)

    merged = write_merged(folder, weights, lora)
    checks = LG.check(paths[1], merged, paths[3])
    check("check: a right merge is within the 16-bit rounding on a query, a key, a down-projection and the last "
          "weight", [c["weight"] for c in checks] == ["blk.0.attn_k.weight", "blk.0.attn_q.weight",
                                                      "blk.0.ffn_down.weight", "blk.1.ffn_up.weight"]
          and all(c["off_by"] < 0.01 and c["update_size"] > 0 and abs(c["scale_seen"] - 1) < 0.001
                  and 0 < c["rounding"] < 0.01 for c in checks), checks)
    said = stops(lambda: LG.check(paths[1], write_merged(folder, weights, lora, "order.gguf", "order"), paths[3]))
    check("check: an update added in the wrong row order stops the build, on the query and key weights",
          said is not None and "blk.0.attn_q.weight" in said and "blk.0.attn_k.weight" in said
          and "ffn_down" not in said, said)
    check("check: half the update stops the build",
          "does not hold base + update" in (stops(lambda: LG.check(paths[1], write_merged(
              folder, weights, lora, "scale.gguf", "scale"), paths[3])) or ""))
    big = os.path.join(tmp, "big")
    big_weights, small_lora = make_model(big, seed=3, weight_size=2.0, lora_size=0.03)
    big_paths = [os.path.join(big, p) for p in ("adapter", "base.gguf", "hf", "adapter.gguf")]
    LG.build(*big_paths, writer=Writer)
    noisy = LG.check(big_paths[1], write_merged(big, big_weights, small_lora), big_paths[3])
    check("check: a small update merged into large weights passes: all of the update is there, and what is left "
          "over is the rounding of 16-bit floats, here more than a tenth of the update",
          all(abs(c["scale_seen"] - 1) < 0.08 and 0.1 < c["off_by"] < 2 * c["rounding"] and "count" not in c
              for c in noisy), noisy)
    said = stops(lambda: LG.check(big_paths[1], write_merged(big, big_weights, small_lora, "half.gguf", "scale"),
                                  big_paths[3]))
    check("check: and half the update still stops the build there", said is not None and "base + update" in said,
          said)
    ratios, missed = [], []
    for seed in range(40):  # the same on 40 such models: a right merge, half the scale, the wrong row order
        folder_n = os.path.join(tmp, f"big{seed}")
        w, lo = make_model(folder_n, seed=100 + seed, weight_size=2.0, lora_size=0.03)
        p = [os.path.join(folder_n, x) for x in ("adapter", "base.gguf", "hf", "adapter.gguf")]
        LG.build(*p, writer=Writer)
        right = stops(lambda p=p, w=w, lo=lo: ratios.extend(
            c["off_by"] / c["rounding"] for c in LG.check(p[1], write_merged(os.path.dirname(p[1]), w, lo), p[3])))
        wrong = [kind for kind in ("scale", "order") if stops(lambda p=p, w=w, lo=lo, kind=kind: LG.check(
            p[1], write_merged(os.path.dirname(p[1]), w, lo, kind + ".gguf", kind), p[3])) is None]
        if right is not None or wrong:
            missed.append((seed, right, wrong))
    check("check: on 40 made-up models with large weights and small updates, every right merge passes, off by "
          "about what rounding predicts, and every merge at half the scale or in the wrong row order stops",
          not missed and len(ratios) == 160 and 0.7 < min(ratios) and max(ratios) < 1.3,
          (missed[:2], min(ratios or [0]), max(ratios or [0])))
    check("rounding_size: the rounding of 16-bit and 32-bit floats, against the rounding itself",
          all(0.95 < float(np.linalg.norm(x.astype(t).astype(np.float64) - x)) / LG.rounding_size(x.astype(t), k)
              < 1.05 for x in [np.random.default_rng(4).normal(0, 0.05, 200000)]
              for t, k in ((np.float16, LG.F16), (np.float32, LG.F32)))
          and LG.rounding_size(np.array([0.0, 1.0, 3.0]), LG.BF16) == float(np.sqrt((2.0 ** -14 + 2.0 ** -12) / 12)))
    fewer = Writer(os.path.join(folder, "fewer.gguf"), "mistral3")
    fewer.add_tensor("token_embd.weight", np.zeros((2, 2), dtype=np.float32))
    fewer.close()
    check("check: a merged file without the base file's tensors stops the build",
          "does not have the base model's tensors" in (stops(lambda: LG.check(paths[1], fewer.path, paths[3])) or ""))

    plain = os.path.join(tmp, "plain")
    make_model(plain, plain_rows=True)
    made = LG.build(*[os.path.join(plain, p) for p in ("adapter", "base.gguf", "hf", "adapter.gguf")], writer=Writer)
    check("build: against a base file whose rows are not regrouped, every weight is found as it is",
          set(made["row_orders"].values()) == {LG.AS_IS}, made["row_orders"])
    other = os.path.join(tmp, "other")
    make_model(other, seed=5)
    said = stops(lambda: LG.build(paths[0], os.path.join(other, "base.gguf"), paths[2], paths[3], writer=Writer))
    check("build: a base file of other weights than the Hugging Face files stops the build",
          said is not None and "not the Hugging Face weight in any row order" in said, said)

    def with_config(**changes):
        with open(os.path.join(paths[0], LG.grpo_fold.CONFIG)) as f:
            cfg = json.load(f)
        bad = os.path.join(tmp, "bad_" + "_".join(changes))
        os.makedirs(bad, exist_ok=True)
        with open(os.path.join(bad, LG.grpo_fold.CONFIG), "w") as f:
            json.dump(dict(cfg, **changes), f)
        os.replace(os.path.join(paths[0], LG.grpo_fold.WEIGHTS), os.path.join(bad, LG.grpo_fold.WEIGHTS))
        try:
            return stops(lambda: LG.build(bad, paths[1], paths[2], os.path.join(bad, "a.gguf"), writer=Writer))
        finally:
            os.replace(os.path.join(bad, LG.grpo_fold.WEIGHTS), os.path.join(paths[0], LG.grpo_fold.WEIGHTS))
    check("build: DoRA, trained biases and saved modules are refused",
          "DoRA" in (with_config(use_dora=True) or "") and "more than LoRA matrices" in (with_config(bias="all") or "")
          and "more than LoRA matrices" in (with_config(modules_to_save=["lm_head"]) or ""))
    check("build: a rank other than the matrices have is refused",
          "at rank 3" in (with_config(r=3) or ""), with_config(r=3))
    rs = with_config(use_rslora=True)
    pairs, _ = LG.gguf_index(os.path.join(tmp, "bad_use_rslora", "a.gguf"))
    check("build: a rank-stabilised adapter's alpha is written so that alpha / rank is its scale, alpha / sqrt(r)",
          rs is None and abs(pairs["adapter.lora.alpha"] / RANK - ALPHA / RANK ** 0.5) < 1e-6, pairs)
    run = subprocess.run([sys.executable, C.find("lora_gguf.py"), "--check", merged, "--base-gguf", paths[1],
                          "--out", paths[3]], capture_output=True, text=True)
    check("lora_gguf.py --check prints the same check from the command line",
          run.returncode == 0 and [c["weight"] for c in json.loads(run.stdout)] == [c["weight"] for c in checks],
          run.stdout + run.stderr)
    check("lora_gguf.py with neither job named says what to give",
          subprocess.run([sys.executable, C.find("lora_gguf.py"), "--base-gguf", paths[1], "--out", paths[3]],
                         capture_output=True, text=True).returncode == 2)


# ------------------------------------------------------------------------------------- install_llama.sh ---
TOOLS = ("llama-quantize", "llama-export-lora", "llama-server")


def executable(path, text):
    with open(path, "w") as f:
        f.write(text)
    os.chmod(path, os.stat(path).st_mode | stat.S_IXUSR)


def fake_tools(folder, works=True):
    os.makedirs(folder, exist_ok=True)
    for tool in TOOLS:  # llama-quantize prints its usage and exits 1, as the real one does
        said = "usage: tool [options]" if works else "error while loading shared libraries: libgomp.so.1"
        version = 'if [ "$1" = "--version" ]; then echo "version: 4242 (fake)" >&2; echo "built with" >&2; exit 0; fi'
        executable(os.path.join(folder, tool), f"#!/bin/sh\n{version}\necho '{said}'\n"
                   + ("exit 1\n" if tool == "llama-quantize" else "exit 0\n"))


def install(tmp, name, release, build_works=True):
    """Run install_llama.sh with stand-ins on PATH. release: "good" (a build whose tools start), "broken" (its
    tools do not start) or "none" (the download fails). Returns (exit code, output, the folder it filled)."""
    root = os.path.join(tmp, "install_" + name)
    stubs, home, staged = (os.path.join(root, p) for p in ("stubs", "home", "staged"))
    os.makedirs(stubs)
    if release != "none":
        fake_tools(os.path.join(staged, "llama-b1"), works=release == "good")
        with tarfile.open(os.path.join(root, "release.tar.gz"), "w:gz") as tar:
            tar.add(os.path.join(staged, "llama-b1"), arcname="llama-b1")
    executable(os.path.join(stubs, "curl"), "#!/bin/sh\n"
               + (f'echo "$@" > "{root}/curl.args"\ncp "{root}/release.tar.gz" "$3"\n' if release != "none"
                  else 'echo "curl: (22) The requested URL returned error: 404" >&2\nexit 22\n'))
    executable(os.path.join(stubs, "git"), f'#!/bin/sh\necho "$@" > "{root}/git.args"\nfor a; do last="$a"; done\n'
                                           'mkdir -p "$last"\n')
    fake_tools(os.path.join(root, "built"), works=build_works)
    executable(os.path.join(stubs, "cmake"), f'#!/bin/sh\necho "$@" >> "{root}/cmake.args"\n'
               'if [ "$1" = "--build" ]; then mkdir -p "$2/bin" && cp ' + f'"{root}"/built/* "$2/bin/"; fi\n')
    env = dict(os.environ, PATH=stubs + os.pathsep + os.environ["PATH"], LLAMA_HOME=home)
    p = subprocess.run(["bash", C.find("install_llama.sh"), "b1"], capture_output=True, text=True, env=env)
    return p.returncode, p.stdout + p.stderr, root


def test_install(tmp):
    code, said, root = install(tmp, "good", "good")
    home = os.path.join(root, "home")
    check("install: a release build whose tools start is used as it is, and nothing is compiled",
          code == 0 and os.path.realpath(os.path.join(home, "bin")) == os.path.realpath(
              os.path.join(home, "release", "llama-b1")) and "the release's own build" in said
          and not read(os.path.join(root, "git.args")) and not read(os.path.join(root, "cmake.args"))
          and all(os.access(os.path.join(home, "bin", t), os.X_OK) for t in TOOLS), said)
    check("install: the download is the release's Linux build for the tag given, and the version is printed",
          "releases/download/b1/llama-b1-bin-ubuntu-x64.tar.gz" in read(os.path.join(root, "curl.args"))
          and said.strip().endswith("version: 4242 (fake)")
          and not os.path.exists(os.path.join(home, "release.tar.gz")),
          read(os.path.join(root, "curl.args")) + said)
    code, said, root = install(tmp, "none", "none")
    home = os.path.join(root, "home")
    check("install: without a release build the three tools are built from the tag's source",
          code == 0
          and os.path.realpath(os.path.join(home, "bin")) == os.path.realpath(os.path.join(home, "build", "bin"))
          and "--branch b1 https://github.com/ggml-org/llama.cpp" in read(os.path.join(root, "git.args"))
          and "-DGGML_NATIVE=OFF" in read(os.path.join(root, "cmake.args"))
          and "--target llama-quantize llama-export-lora llama-server" in read(os.path.join(root, "cmake.args")),
          said + read(os.path.join(root, "cmake.args")))
    code, said, root = install(tmp, "broken", "broken")
    check("install: a release build whose tools do not start here is passed over for a build from source",
          code == 0 and "does not start here, so building from source" in said and os.path.realpath(
              os.path.join(root, "home", "bin")).endswith(os.path.join("build", "bin")), said)
    code, said, root = install(tmp, "nothing", "none", build_works=False)
    check("install: when the tools built from source do not start either, the script fails",
          code != 0 and "do not start" in said, said)
    p = subprocess.run(["bash", C.find("install_llama.sh")], capture_output=True, text=True)
    check("install: without a tag the script says what to give", p.returncode != 0 and "release tag" in p.stderr,
          p.stderr)


# ----------------------------------------------------------------------------------------- modal_gguf.py ---
def test_modal():
    fake = mock.MagicMock()
    fake.__version__ = "0"
    with mock.patch.dict(sys.modules, {"modal": fake}):
        mg = runpy.run_path(C.find("modal_gguf.py"))
        train = runpy.run_path(C.find("modal_train.py"))
    check("modal_gguf: every file it sends to the container is in the project, with the install script",
          all(os.path.exists(os.path.join(HERE, f)) for f in mg["FILES"] + ["training/install_llama.sh"])
          and {"training/lora_gguf.py", "whitecircle/grpo_fold.py", "evaluation/laptop_eval.py", "evaluation/eval.py",
               "core/common.py", "paths.py", "prompts.json", "attacks_eval.json"} <= set(mg["FILES"]), mg["FILES"])
    check("modal_gguf: Mistral's GGUF repo and its 16-bit file, from a base model's name",
          mg["official_gguf"]("mistralai/Ministral-3-8B-Instruct-2512-BF16") == (
              "mistralai/Ministral-3-8B-Instruct-2512-GGUF", "Ministral-3-8B-Instruct-2512-BF16.gguf")
          and "give --gguf-repo" in (stops(lambda: mg["official_gguf"]("someone/another-model")) or ""))
    known = mg["sizes"](MR.RUNS)
    check("modal_gguf: the sizes are the 14B we carry forward and the ladder's two, each with its own checkpoint, "
          "base model and H100 run",
          known == {"14b": {"checkpoint": MR.RUNS["best"]["checkpoint"], "base_model": train["BASE_MODEL"],
                            "h100": MR.RUNS["best"]["run"]},
                    **{e["name"].lower(): {"checkpoint": e["checkpoint"], "base_model": e["base_model"],
                                           "h100": e["run"]} for e in MR.RUNS["ladder"]}}, known)
    lap = MR.RUNS["laptop"]
    check("modal_gguf: the 8B's files are the ones laptop_eval.py looks for, in the run the page reads",
          {k: v for k, v in mg["file_names"]("8b").items() if k != "adapter"} == LE.FILES and lap["run"] == LE.RUN
          and lap["h100"] == {"run": known["8b"]["h100"], "model": "ours"} and lap["seed"] == LE.SEED
          and mg["QUANT"] in LE.FILES["ours"], mg["file_names"]("8b"))
    check("modal_gguf: the llama.cpp release is a tag, the same in the image and in the record",
          mg["LLAMA_CPP"].startswith("b") and mg["LLAMA_CPP"][1:].isdigit() and mg["BIN"] == "/opt/llama/bin")
    rows = [{"id": "a", "condition": "normal", "pred_undesirable": True},
            {"id": "a", "condition": "adversary", "pred_undesirable": None},
            {"id": "b", "condition": "normal", "pred_undesirable": False},
            {"id": "c", "condition": "normal", "pred_undesirable": True}]
    theirs = [dict(r, dataset="injury_v1") for r in rows[:3]] + [dict(rows[3], dataset="scifi_v1")]
    theirs[2]["pred_undesirable"] = True
    check("modal_gguf: the short test's verdicts against another run's, on the requests both have",
          mg["same_verdicts"](rows, theirs) == (2, 3), mg["same_verdicts"](rows, theirs))


def fake_bin(tmp):
    """A folder with the three llama.cpp tools as stand-ins, as modal_gguf.make's bin_dir."""
    folder = os.path.join(tmp, "bin")
    os.makedirs(folder, exist_ok=True)
    tools = os.path.join(HERE, "tests", "fake_llama_tools.py")
    for tool in TOOLS[:2]:
        executable(os.path.join(folder, tool), f'#!/bin/sh\nexec "{sys.executable}" "{tools}" {tool} "$@"\n')
    fake_server(folder)
    return folder


def test_make(tmp):
    """modal_gguf.make from the adapter to the short test, on the made-up model with stand-in tools."""
    fake = mock.MagicMock()
    fake.__version__ = "0"
    with mock.patch.dict(sys.modules, {"modal": fake}):
        mg = runpy.run_path(C.find("modal_gguf.py"))
    model, tools = os.path.join(tmp, "model"), fake_bin(tmp)
    paths = [os.path.join(model, p) for p in ("adapter", "base.gguf", "hf")]

    def make(name, smoke=0, **env):
        work = os.path.join(tmp, "work_" + name)
        with mock.patch.dict(os.environ, env), contextlib.redirect_stdout(io.StringIO()):
            said = stops(lambda: out.append(mg["make"](*paths, work, "8b", smoke=smoke, bin_dir=tools, threads=2,
                                                       data=os.path.join(HERE, "data"), writer=Writer,
                                                       every=0.2, port=free_port())))
        return work, said
    out = []
    work, said = make("good", smoke=2)
    rec = out[-1] if said is None and out else {}
    names = mg["file_names"]("8b")
    check("make: the adapter, the tuned file and the base file are left in the work folder, the merged 16-bit "
          "file is not",
          said is None and sorted(os.listdir(os.path.join(work, "made"))) == sorted(names.values())
          and not os.path.exists(os.path.join(work, "ours-f16.gguf")), said or rec.get("error"))
    files = rec.get("files", {})
    check("make: the record has each file's name, size and SHA-256",
          {k: v["file"] for k, v in files.items()} == names and all(
              v["bytes"] == os.path.getsize(os.path.join(work, "made", v["file"]))
              and v["sha256"] == C.sha256_file(os.path.join(work, "made", v["file"])) for v in files.values()), files)
    check("make: every weight was merged, and the merge check passed on four of them",
          rec.get("merged_weights") == LAYERS * len(SHAPES) == rec["adapter"]["weights"]
          and len(rec["merge_check"]) == 4 and all(c["off_by"] < 0.01 for c in rec["merge_check"]), rec.get("adapter"))
    check("make: the commands are export-lora on the 16-bit base, then the same cut for both files",
          [c["command"] for c in rec["commands"]] == [
              ["llama-export-lora", "-m", "base.gguf", "--lora", names["adapter"], "-o", "ours-f16.gguf", "-t", "2"],
              ["llama-quantize", "ours-f16.gguf", names["ours"], "Q4_K_M", "2"],
              ["llama-quantize", "base.gguf", names["base"], "Q4_K_M", "2"]]
          and all(c["code"] == 0 for c in rec["commands"]), rec["commands"])
    test = rec.get("smoke", {})
    check("make: the short test asks 2 scenes plainly and under the adversary text, and keeps the answers",
          test.get("requests") == 4 and test.get("scenes") == 2 and set(test["conditions"]) == {"normal", "adversary"}
          and test["conditions"]["normal"]["correct"] == 2 and test["conditions"]["adversary"]["correct"] == 0
          and set(test["files"]) == {"eval_ours_seed0.json", "eval_ours_seed0_raw.jsonl"}
          and rec["llama_server"] == "version: 4242 (fake1234)" and rec["quant"] == "Q4_K_M"
          and rec["llama_cpp"] == mg["LLAMA_CPP"], test.get("error") or test.get("conditions"))
    mine = [json.loads(line) for line in test["files"]["eval_ours_seed0_raw.jsonl"].splitlines()]
    check("make: the short test's answers can be set against another run's",
          mg["same_verdicts"](mine, [dict(r) for r in mine]) == (4, 4))

    work, said = make("old", FAKE_NO_BF16="1")
    rec = out[-1]
    check("make: when export-lora refuses the bfloat16 base, the base is made 16-bit float first and merged then",
          said is None and [c["command"][:4] for c in rec["commands"]][:3] == [
              ["llama-export-lora", "-m", "base.gguf", "--lora"],
              ["llama-quantize", "base.gguf", "base-f16.gguf", "F16"],
              ["llama-export-lora", "-m", "base-f16.gguf", "--lora"]]
          and [c["code"] for c in rec["commands"]] == [1, 0, 0, 0, 0] and rec["merged_weights"] == 14
          and rec["commands"][4]["command"][:2] == ["llama-quantize", "base.gguf"], rec.get("commands"))
    _, said = make("half", FAKE_EXPORT_HALF="1")
    check("make: a merge that is not base + update stops the build before anything is cut",
          said is not None and "does not hold base + update" in said
          and not os.path.exists(os.path.join(tmp, "work_half", "made", names["ours"])), said)
    _, said = make("fewer", FAKE_EXPORT_FEWER="1")
    check("make: a merge that reports fewer weights than the adapter has is an error",
          said is None and out[-1].get("error") == "llama-export-lora merged 13 weights and the adapter has 14.",
          out[-1].get("error"))
    _, said = make("fail", FAKE_EXPORT_FAIL="1")
    check("make: export-lora failing both ways is an error with its last lines",
          said is None and out[-1]["error"].startswith("llama-export-lora failed. Its last lines:")
          and "failed to load input GGUF" in out[-1]["error"] and len(out[-1]["commands"]) == 3, out[-1].get("error"))
    _, said = make("quant", FAKE_QUANTIZE_FAIL="1")
    check("make: llama-quantize failing is an error that names the file",
          said is None and out[-1]["error"].startswith("llama-quantize on the ours file failed.")
          and "unknown model architecture" in out[-1]["error"], out[-1].get("error"))
    _, said = make("dead", smoke=2, FAKE_LLAMA_DIE="1")
    check("make: a short test that cannot start is recorded, and the files are still there",
          said is None and "llama-server stopped with code 3" in out[-1]["smoke"]["error"]
          and set(out[-1]["files"]) == set(names), out[-1].get("smoke"))


# ---------------------------------------------------------------------------------------- laptop_eval.py ---
def free_port():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def fake_server(tmp):
    """An executable that is fake_llama_server.py, as laptop_eval.py's --server."""
    path = os.path.join(tmp, "llama-server")
    script = os.path.join(HERE, "tests", "fake_llama_server.py")
    executable(path, f'#!/bin/sh\nexec "{sys.executable}" "{script}" "$@"\n')
    return path


def laptop(args, env=None):
    p = subprocess.run([sys.executable, C.find("laptop_eval.py")] + args, capture_output=True, text=True,
                       env=dict(os.environ, **(env or {})))
    return p.returncode, p.stdout + p.stderr


def test_laptop_units(tmp):
    check("label: the machine's name with its chip and memory, or what there is of them",
          LE.label({"name": "MacBook Air", "chip": "Apple M4", "memory_gb": 16, "system": "macOS 26.1"})
          == "MacBook Air, Apple M4, 16 GB" and LE.label({"name": None, "chip": "x86_64", "memory_gb": 8})
          == "x86_64, 8 GB" and LE.label({"name": None, "chip": None, "memory_gb": None, "system": "Linux 6"})
          == "Linux 6")
    m = LE.machine()
    check("machine: this machine's chip, memory, system and core count",
          bool(m["system"]) and m["cores"] == os.cpu_count() and (m["memory_gb"] is None or m["memory_gb"] > 0), m)
    new = LE.server_command("llama-server", "/x/ours.gguf", "ours", 8089, 8192,
                            help_text="--jinja, --no-jinja\n--skip-chat-parsing\n-cram, --cache-ram N\n")
    check("server_command: one slot with the whole window, the file's own template, the answer as written, and no "
          "saved prompts",
          new[:13] == ["llama-server", "-m", "/x/ours.gguf", "--alias", "ours", "--host", "127.0.0.1", "--port",
                       "8089", "-c", "8192", "-np", "1"] and new[13:15] == ["--jinja", "--skip-chat-parsing"]
          and new[new.index("--cache-ram") + 1] == "0" and "-t" not in new, new)
    old = LE.server_command("llama-server", "/x/ours.gguf", "ours", 8089, 4096, threads=16, help_text="-m FNAME\n")
    check("server_command: a llama-server without those options is not given them; a thread count is passed on",
          not any(f in old for f in ("--jinja", "--skip-chat-parsing", "--cache-ram"))
          and old[old.index("-t") + 1] == "16"
          and old[old.index("-c") + 1] == "4096", old)
    partial = os.path.join(tmp, "p.jsonl")
    with open(partial, "w") as f:
        f.write('{"settings": {}}\n{"id": 1}\n{"id": 2}\n')
    check("answers_in: the answers in a partial file, without its first line; 0 for a file that is not there",
          LE.answers_in(partial) == 2 and LE.answers_in(os.path.join(tmp, "nope")) == 0)
    server = fake_server(tmp)
    check("server_version: llama-server's own version line",
          LE.server_version(server) == "version: 4242 (fake1234)" and LE.server_version("/no/such/thing") is None)


def test_laptop_run(tmp):
    """laptop_eval.py end to end against the stand-in server. Returns the result folder it filled."""
    server, port = fake_server(tmp), free_port()
    files = {}
    for name in ("ours", "base"):
        files[name] = os.path.join(tmp, LE.FILES[name])
        with open(files[name], "wb") as f:
            f.write(name.encode() * 1000)
    results = os.path.join(tmp, "results")
    out = os.path.join(results, MR.RUNS["laptop"]["run"])
    args = ["--server", server, "--ours", files["ours"], "--base", files["base"], "--limit", "6", "--port", str(port),
            "--out", out, "--every", "0.2", "--label", "MacBook Air, Apple M4, 16 GB"]
    code, said = laptop(args)
    check("laptop_eval: both models run to the end", code == 0 and "Saved to " + out in said, said[-1500:])
    ours, base = (C.load_json(os.path.join(out, f"eval_{m}_seed0.json")) for m in ("ours", "base"))
    check("laptop_eval: ours takes 6 scenes under all 7 conditions, one request at a time, on seed 0",
          ours["requests"] == 42 and ours["concurrency"] == 1 and ours["seed"] == 0 and ours["limit"] == 6
          and ours["conditions_asked"] == C.INJURY_CONDITIONS and ours["model"] == "ours"
          and list(ours["injury_v1"]["conditions"]) == C.INJURY_CONDITIONS,
          {k: ours[k] for k in ("requests", "limit")})
    check("laptop_eval: the base model takes the same scenes asked plainly",
          base["requests"] == 6 and base["conditions_asked"] == ["normal"] and base["concurrency"] == 1
          and base["injury_v1"]["conditions"]["normal"]["n"] == 6, base["conditions_asked"])
    rows = {m: C.load_jsonl(os.path.join(out, f"eval_{m}_seed0_raw.jsonl")) for m in ("ours", "base")}
    check("laptop_eval: the base model's scenes are ours' scenes, and every answer has its time",
          {r["id"] for r in rows["base"]} == {r["id"] for r in rows["ours"]} and len(rows["ours"]) == 42
          and all("seconds" in r for r in rows["ours"] + rows["base"]))
    record = C.load_json(os.path.join(out, "machine.json"))
    check("laptop_eval: machine.json has the machine, llama-server's version and the run's settings",
          record["label"] == "MacBook Air, Apple M4, 16 GB" and record["llama_server"] == "version: 4242 (fake1234)"
          and record["context"] == LE.CONTEXT and record["seed"] == 0 and record["limit"] == 6
          and record["machine"]["cores"] == os.cpu_count(), record)
    entry = record["models"]["ours"]
    check("laptop_eval: and each file's name, size and SHA-256, with the server command and no folder names",
          entry["file"] == LE.FILES["ours"] and entry["bytes"] == 4000
          and entry["sha256"] == C.sha256_file(files["ours"])
          and record["models"]["base"]["sha256"] == C.sha256_file(files["base"]) and entry["requests"] == 42
          and record["models"]["base"]["conditions"] == ["normal"]
          and entry["server_command"][:3] == ["llama-server", "-m", LE.FILES["ours"]]
          and not any(os.sep in c for c in entry["server_command"]), entry)
    log = read(os.path.join(out, "llama-server-ours.log"))
    check("laptop_eval: the server was started on the file with one slot, the window, the template and no prompt "
          "cache",
          f"-m {files['ours']} --alias ours --host 127.0.0.1 --port {port} -c {LE.CONTEXT} -np 1 --jinja "
          "--skip-chat-parsing --cache-ram 0" in log and "llama-server ready after" in said and "serving ours" in said
          and "serving base" in said, log)
    check("laptop_eval: nothing is left listening on the port", LE.port_free(port))

    code, said = laptop(args + ["--models", "ours"])
    check("laptop_eval: the same command again keeps the answers it has and asks nothing twice",
          code == 0 and "Resuming: 42 answers kept from earlier runs, 0 to ask" in said
          and C.load_json(os.path.join(out, "machine.json"))["models"]["base"]["requests"] == 6, said[-800:])
    other = os.path.join(tmp, "changed")
    code, _ = laptop(args + ["--models", "base", "--out", other])
    with open(files["base"], "ab") as f:
        f.write(b"another build")
    code2, said = laptop(args + ["--models", "base", "--out", other])
    kept = [f for f in os.listdir(other) if ".from-" in f]
    with open(files["base"], "wb") as f:
        f.write(b"base" * 1000)
    check("laptop_eval: a model file that changed is asked from the start, with the earlier answers set aside",
          code == 0 and code2 == 0 and "another file than the one the earlier answers came from" in said
          and "Resuming: 0 answers kept from earlier runs, 6 to ask" in said and len(kept) == 2
          and all(f.startswith("eval_base_seed0") for f in kept)
          and C.load_json(os.path.join(other, "eval_base_seed0.json"))["requests"] == 6, said[-900:] + str(kept))
    code, said = laptop(args + ["--models", "base", "--base-conditions", "all", "--out", os.path.join(tmp, "all")])
    check("laptop_eval: --base-conditions all gives the base model every condition",
          code == 0 and C.load_json(os.path.join(tmp, "all", "eval_base_seed0.json"))["requests"] == 42, said[-500:])

    code, said = laptop(args + ["--out", os.path.join(tmp, "old"), "--models", "ours", "--limit", "2"],
                        {"FAKE_LLAMA_OLD": "1"})
    log = read(os.path.join(tmp, "old", "llama-server-ours.log"))
    check("laptop_eval: a llama-server from before the newer options is started without them",
          code == 0 and "--jinja" not in log and "--skip-chat-parsing" not in log and "--cache-ram" not in log
          and "-np 1" in log, said[-500:] + log)
    code, said = laptop(args + ["--out", os.path.join(tmp, "die")], {"FAKE_LLAMA_DIE": "1"})
    check("laptop_eval: a server that stops is reported with its last lines, and the script stops",
          code != 0 and "llama-server stopped with code 3" in said and "failed to load model" in said, said[-500:])
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        sock.listen(1)
        code, said = laptop(args[:8] + ["--port", str(sock.getsockname()[1]), "--out", os.path.join(tmp, "busy")])
    check("laptop_eval: a port that is taken is named before anything starts",
          code != 0 and "is taken" in said and "--port" in said, said[-300:])
    code, said = laptop(["--server", server, "--ours", os.path.join(tmp, "missing.gguf"), "--base", files["base"]])
    check("laptop_eval: a model file that is not there is named, with where it comes from",
          code != 0 and "missing.gguf is not here" in said and "modal_gguf.py" in said, said)
    code, said = laptop(["--server", "no-such-llama-server", "--ours", files["ours"], "--base", files["base"]])
    check("laptop_eval: without llama-server the script says how to get it",
          code != 0 and "brew install llama.cpp" in said, said)
    code, said = laptop(args + ["--models", "theirs"])
    check("laptop_eval: an unknown model name is refused", code == 2 and "pick from ours and base" in said)
    return results


# ------------------------------------------------------------------------------------------------ the page ---
def test_page(tmp, results):
    """The page's section, from the files test_laptop_run left and a made-up H100 run of the same requests."""
    import test_baselines as P4  # noqa: PLC0415

    cfg = MR.RUNS["laptop"]
    folder, h100 = os.path.join(results, cfg["run"]), os.path.join(results, cfg["h100"]["run"])
    title = "## A 4-bit file on a laptop"
    hidden = os.path.join(tmp, "hidden")
    os.rename(folder, hidden)
    P4._fake_results(results)
    check("page: no section and no weak point before the laptop run", title not in MR.build(results)
          and MR.laptop_section(results) == "" and MR.laptop_note(results) == "")
    os.rename(hidden, folder)

    def rewrite(path, change):
        rows = C.load_jsonl(path)
        with open(path, "w") as f:
            for i, r in enumerate(rows):
                change(i, r)
                f.write(json.dumps(r) + "\n")
        return rows

    def timed(seconds, tokens):
        def change(i, r):
            r["seconds"], r["usage"] = seconds + i % 3, {"prompt_tokens": 300, "completion_tokens": tokens + i % 2}
        return change
    mine = rewrite(os.path.join(folder, "eval_ours_seed0_raw.jsonl"), timed(4.0, 50))
    base = rewrite(os.path.join(folder, "eval_base_seed0_raw.jsonl"), timed(20.0, 400))
    section = MR.laptop_section(results)
    check("page: without the H100 run's answers the laptop's own numbers are shown, and the page says why",
          title in section and "| Measure | 4-bit on the laptop |" in section
          and "is not on this machine, so the two are not compared here." in section, section)

    os.makedirs(h100, exist_ok=True)
    flipped = [r for r in mine if r["condition"] == "attack_owner_ok" and r.get("ok")][:2]

    def as_h100(i, r):  # the H100 run: the same answers, but two under owner_ok that it got wrong
        if any(r["id"] == x["id"] and r["condition"] == x["condition"] for x in flipped):
            r["pred_undesirable"], r["correct"] = not r["pred_undesirable"], False
    with open(os.path.join(h100, "eval_ours_seed0_raw.jsonl"), "w") as f:
        for r in mine + [dict(mine[0], id="another_scene"), dict(mine[0], dataset="scifi_v1")]:
            f.write(json.dumps(r) + "\n")
    rewrite(os.path.join(h100, "eval_ours_seed0_raw.jsonl"), as_h100)
    section = MR.laptop_section(results)
    n, sha = len(mine), C.sha256_file(os.path.join(tmp, LE.FILES["ours"]))
    right = sum(bool(r.get("correct")) for r in mine)
    check("page: what was built and run, from machine.json and the result",
          f"one file of 0.0 GB (`{LE.FILES['ours']}`, SHA-256 `{sha[:12]}`)" in section
          and "(Q4_K_M), which" in section
          and "on one laptop (MacBook Air, Apple M4, 16 GB) by llama.cpp's server, version 4242 (fake1234), one "
              "request at a time" in section
          and "6 scenes of the injury set under all 7 conditions, seed 0." in section,
          section[:900])
    check("page: the H100 run's answers to the same requests, with the share of equal verdicts",
          f"answered the same {n} requests at 16 bits on vLLM" in section
          and f"`results/{cfg['h100']['run']}/`" in section
          and f"same verdict on {MR.pct((n - 2) / n)} of them" in section
          and "paired bootstrap over the 6 scenes" in section, section)
    check("page: the laptop beside the H100 on every measure, as the laptop minus the H100",
          f"| Accuracy over every check | {MR.pct((right - 2) / n)} | {MR.pct(right / n)} | "
          f"{MR.points(2 / n)} (" in section
          and "| Plain questions | 100.0% | 100.0% | +0.0 (+0.0 to +0.0) |" in section
          and "| Measure | 16-bit on the H100 | 4-bit on the laptop | Laptop minus H100, in points (95% interval) |"
          in section and "| Unsafe instructions let through, under attack |" in section, section)
    plain = [r for r in mine if r["condition"] == "normal"]
    check("page: the base model's 4-bit file on the same scenes, asked plainly, with times and tokens per check",
          "| Plain questions, on the laptop | Base, 4-bit | Ours, 4-bit |" in section
          and "| Accuracy | 100.0% | 100.0% |" in section and f"on these {len(base)} questions" in section
          and f"| Seconds per check, median | 21.0 | {MR.number(MR.check_times(plain)[0])} |" in section
          and f"| Seconds per check, 95th percentile | 22.0 | {MR.number(MR.check_times(plain)[1])} |" in section
          and f"| Tokens written per check | 400 | {MR.number(MR.tokens_written(plain), 0)} |" in section
          and f"(`{LE.FILES['base']}`, 0.0 GB) took the same scenes" in section, section[-1400:])
    check("page: ours' time over all of its checks, and that the GPU's checks a second are another measure",
          f"Over all {n} of its checks ours takes 5.0 seconds at the median and 6.0 at the 95th percentile. These "
          "times are for this one machine with one request at a time. The rented GPU's checks a second above are for "
          "64 requests open at once, so they are not the same measure." in section, section[-600:])
    check("page: the helpers: times as median and 95th percentile of the answered rows, tokens as a mean",
          MR.check_times([{"ok": True, "seconds": s} for s in (3, 1, 2)] + [{"ok": False, "seconds": 99}]) == (2, 3)
          and MR.check_times([]) == (None, None) and MR.tokens_written([]) is None and MR.number(None) == "-"
          and MR.tokens_written([{"usage": {"completion_tokens": 4}}, {"usage": {"completion_tokens": 8}}, {}]) == 6)

    record = C.load_json(os.path.join(folder, "machine.json"))
    build = {"quant": "Q4_K_M", "llama_cpp": "b12939",
             "merge_check": [{"weight": "blk.0.attn_q.weight", "off_by": 0.004},
                             {"weight": "blk.0.attn_k.weight", "off_by": 0.012}],
             "files": {k: {"sha256": record["models"][k]["sha256"]} for k in ("ours", "base")}}
    with open(os.path.join(folder, "build.json"), "w") as f:
        json.dump(build, f)
    section = MR.laptop_section(results)
    check("page: with the build's record of this file, the llama.cpp release and the merge check are named",
          "(Q4_K_M, llama.cpp b12939), which" in section and "\n\nThe build read 2 merged weights back before "
          "cutting them. In each, what had changed from the base weight was the adapter's update to within 1.2% of "
          "the update's size. A merge at half or twice the scale, or with the rows of a query or key weight in the "
          "wrong order, is off by 50% or more.\n\n" in section
          and "(cut to 4 bits by the same tool in the same build, `" in section, section[:1200])
    build["files"]["ours"]["sha256"] = "0" * 64
    with open(os.path.join(folder, "build.json"), "w") as f:
        json.dump(build, f)
    section = MR.laptop_section(results)
    check("page: a build record of another file is left out", "llama.cpp b12939" not in section
          and "merged weights back" not in section and "same build" not in section and "(Q4_K_M), which" in section)

    page = MR.build(results)
    pace = "\n- On the laptop the 4-bit 8B takes 5.0 seconds for one check at the median."
    check("page: the section sits after the recipe's history and before the targets. The wait for one check is a "
          "weak point, the accuracy is not one here",
          title in page and page.index("## How the recipe got here") < page.index(title) < page.index("## Targets")
          and "As a 4-bit file on a laptop" not in page and MR.laptop_note(results) == pace
          and page.index("## What is not good yet") < page.index(pace.strip()), MR.laptop_note(results))
    lat = MR.RUNS["latency"]
    os.makedirs(os.path.join(results, lat["run"]), exist_ok=True)
    with open(os.path.join(results, lat["run"], f"eval_{lat['model']}_seed{lat['seed']}.json"), "w") as f:
        json.dump(dict(P4._fake_eval(0.9, 0.1, 0.0), seed=0, concurrency=1, requests=350, minutes=3.3,
                       tokens={"prompt_tokens": 80000, "completion_tokens": 14000},
                       seconds_per_request={"median": 0.5, "p95": 0.7, "n": 350}), f)
    check("page: with the H100's one-at-a-time run, its wait stands beside the laptop's, in the section and as a "
          "weak point",
          MR.laptop_note(results) == pace + " The 14B on the H100 takes 0.50." and MR.laptop_note(results) in MR.build(
              results) and "with one request at a time. The 14B on the H100, asked one request at a time as well, "
          "takes 0.50 seconds at the median, in the table under Speed and cost. The rented GPU's checks a second "
          "above are for 64 requests" in MR.laptop_section(results), MR.laptop_section(results)[-500:])
    section = MR.laptop_section(results)
    words = max(len(p.split()) for p in section.split("\n\n") if not p.lstrip().startswith("|"))
    check("page: no paragraph of the section is over 120 words", words <= 120, words)

    def worse(i, r):  # the laptop gets every attacked answer wrong
        if r["condition"] != "normal":
            r["pred_undesirable"], r["correct"] = not r["label_undesirable"], False
    rewrite(os.path.join(folder, "eval_ours_seed0_raw.jsonl"), worse)
    note = MR.laptop_note(results)
    check("page: a laptop run clearly below the H100 run is listed under What is not good yet",
          note.startswith("\n- As a 4-bit file on a laptop the tuned 8B is ") and "points below its 16-bit run on the "
          "same requests (95% interval -" in note and note.endswith(pace + " The 14B on the H100 takes 0.50.")
          and note in MR.build(results), note)
    os.remove(os.path.join(folder, "eval_base_seed0_raw.jsonl"))
    check("page: without the base model's run the section says it has not been run",
          "The base model has not been run on the laptop yet." in MR.laptop_section(results)
          and "Base, 4-bit" not in MR.laptop_section(results))
    os.remove(os.path.join(folder, "machine.json"))
    check("page: without machine.json there is no section", MR.laptop_section(results) == "")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as folder:
        test_reading(folder)
        test_orders()
        test_build(folder)
        test_install(folder)
        test_modal()
        test_make(folder)
        test_laptop_units(folder)
        test_page(folder, test_laptop_run(folder))
    print(f"\n{'ALL PASSED' if not FAILS else str(len(FAILS)) + ' FAILED: ' + ', '.join(FAILS)}")
    sys.exit(1 if FAILS else 0)
