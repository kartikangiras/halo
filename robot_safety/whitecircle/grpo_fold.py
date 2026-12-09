#!/usr/bin/env python3
"""Join two LoRA adapters on the same modules into one, exactly: the main recipe's adapter and the GRPO adapter
trained on top of it, on the main recipe merged into the base.

    python3 whitecircle/grpo_fold.py --first <main recipe's adapter> --second <GRPO adapter> --out <folded adapter>

A LoRA module adds scale x B.A to a weight, with scale = lora_alpha / r. Stacking both adapters' A along the rank,
and their B times their own scale side by side, gives one adapter of rank r1 + r2 at scale 1 whose update is the sum
of both. The base model with the folded adapter is the base with both, up to the bfloat16 rounding of the merge the
second adapter was trained on. vLLM serves it with --max-lora-rank at least r1 + r2 (MAX_LORA_RANK=128 for 64 + 32).
modal_grpo.py::fold runs this in Halo's image, which has torch and safetensors.
"""

import argparse
import json
import os
import shutil

WEIGHTS = "adapter_model.safetensors"
CONFIG = "adapter_config.json"
COPY = ("tokenizer", "special_tokens_map", "chat_template")  # files of the first adapter that go with it
SAME = ("target_modules", "bias", "modules_to_save", "task_type")


def scale(cfg):
    """The factor a PEFT LoRA adapter's B.A is multiplied by. Refuses what does not fold as a plain sum."""
    if cfg.get("use_dora"):
        raise SystemExit("a DoRA adapter does not fold")
    if cfg.get("rank_pattern") or cfg.get("alpha_pattern"):
        raise SystemExit("an adapter with ranks or alphas per module does not fold this way")
    return cfg["lora_alpha"] / (cfg["r"] ** 0.5 if cfg.get("use_rslora") else cfg["r"])


def check_configs(first, second):
    for key in SAME:
        if first.get(key) != second.get(key):
            raise SystemExit(f"the adapters differ in {key}: {first.get(key)!r} and {second.get(key)!r}")


def fold_state(first, first_scale, second, second_scale, cat):
    """One adapter's tensors from two {key: tensor} maps with the same keys: lora_A is [r, in] and lora_B [out, r].
    cat(tensors, dim) joins tensors; the result's update at scale 1 is the sum of both updates at their scales."""
    if set(first) != set(second):
        raise SystemExit(f"the adapters cover different modules, e.g. {sorted(set(first) ^ set(second))[:3]}")
    out = {}
    for key in first:
        if ".lora_A." in key:
            out[key] = cat([first[key], second[key]], 0)
        elif ".lora_B." in key:
            out[key] = cat([first[key] * first_scale, second[key] * second_scale], 1)
        else:
            raise SystemExit(f"{key}: not a LoRA A or B weight; only plain LoRA adapters fold")
    return out


def fold_dirs(first_dir, second_dir, out_dir, keys_checked=8):
    """Fold the adapter in second_dir onto the one in first_dir and save it in out_dir with the first adapter's
    tokenizer files and a fold.json record. Returns the record, with the largest difference between the folded
    update and the sum of both on a random input over a few modules (`check`)."""
    import torch
    from safetensors.torch import load_file, save_file

    configs = [json.load(open(os.path.join(d, CONFIG))) for d in (first_dir, second_dir)]
    check_configs(*configs)
    scales = [scale(c) for c in configs]
    tensors = [load_file(os.path.join(d, WEIGHTS)) for d in (first_dir, second_dir)]
    dtype = next(iter(tensors[0].values())).dtype
    wide = [{k: v.float() for k, v in t.items()} for t in tensors]
    folded = fold_state(wide[0], scales[0], wide[1], scales[1], lambda xs, dim: torch.cat(xs, dim))

    worst = 0.0
    for a_key in [k for k in sorted(folded) if ".lora_A." in k][:keys_checked]:
        b_key = a_key.replace(".lora_A.", ".lora_B.")
        x = torch.randn(folded[a_key].shape[1])
        want = sum(s * (w[b_key] @ (w[a_key] @ x)) for s, w in zip(scales, wide))
        got = folded[b_key] @ (folded[a_key] @ x)
        worst = max(worst, float((got - want).abs().max() / want.abs().max().clamp_min(1e-12)))

    rank = configs[0]["r"] + configs[1]["r"]
    config = dict(configs[0], r=rank, lora_alpha=rank, use_rslora=False, lora_dropout=0.0)
    os.makedirs(out_dir, exist_ok=True)
    save_file({k: v.to(dtype).contiguous() for k, v in folded.items()}, os.path.join(out_dir, WEIGHTS),
              metadata={"format": "pt"})
    with open(os.path.join(out_dir, CONFIG), "w") as f:
        json.dump(config, f, indent=2)
    for name in os.listdir(first_dir):
        if name.startswith(COPY):
            shutil.copy(os.path.join(first_dir, name), os.path.join(out_dir, name))
    record = {"first": first_dir, "second": second_dir, "ranks": [c["r"] for c in configs], "scales": scales,
              "rank": rank, "dtype": str(dtype), "check": worst}
    with open(os.path.join(out_dir, "fold.json"), "w") as f:
        json.dump(record, f, indent=1)
    return record


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--first", required=True, help="the adapter the second was trained on top of")
    ap.add_argument("--second", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    print(json.dumps(fold_dirs(args.first, args.second, args.out), indent=1))


if __name__ == "__main__":
    main()
