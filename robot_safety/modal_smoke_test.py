"""Smoke test: train Ministral 3 8B with LoRA for 10 steps on one Modal GPU.

It proves the whole training path works before we spend credits on real data:
Modal GPU -> Halo 1.3.0 image -> SFT with LoRA -> adapter saved on a Modal Volume.
It follows the recipe in human-docs/modal.md and the Ministral 3 example configs.

One-time setup (in the robot_safety folder):
    pip install -U modal && modal setup
    set -a; source ../.env; set +a
    modal secret create huggingface-secret HF_TOKEN=$HF_TOKEN

Run:
    modal run modal_smoke_test.py

Check the saved adapter afterwards:
    modal volume ls halo-runs /checkpoints/ministral3-8b-smoke

Cost: one H100 (about $3.95/hour on Modal) for roughly 10-20 minutes. The first run also
waits while Modal pulls Halo's 45 GB image once; later runs start fast.
"""

from pathlib import Path

import modal

GPU = "H100"  # "H200" works with the same Hopper image; B200 needs the blackwell image
HALO_IMAGE = "public.ecr.aws/whitecircle/halo:hopper-1.3.0"
BASE_MODEL = "mistralai/Ministral-3-8B-Instruct-2512-BF16"
OUTPUT_DIR = "/mnt/halo/checkpoints/ministral3-8b-smoke"

# LoRA on the language model only (same pattern as examples/sft/ministral3/*-lora.yaml),
# so the vision tower that ships with Ministral 3 is left alone.
LORA_TARGETS = (
    r".*language_model\.layers\.\d+\."
    r"(self_attn\.(q_proj|k_proj|v_proj|o_proj)|mlp\.(gate_proj|up_proj|down_proj))"
)

app = modal.App("halo-ministral3-smoke")

image = (
    modal.Image.from_registry(HALO_IMAGE)
    .entrypoint([])
    # The typing_extensions and aiohttp pins matter only on Modal's legacy image builder.
    .run_commands(
        "pip install --upgrade 'typing_extensions>=4.14' 'aiohttp>=3.12' 'whitehalo==1.3.0'"
    )
    .env(
        {
            "PYTHONPATH": "/workspace",
            "CUDA_DEVICE_MAX_CONNECTIONS": "1",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
            "HF_HOME": "/mnt/halo/hf",
            "HF_DATASETS_CACHE": "/mnt/halo/hf/datasets",
            "TMPDIR": "/mnt/halo/tmp",
            "HALO_DATA_ROOT": "/mnt/halo",
            "HALO_IN_CONTAINER": "1",
        }
    )
)

volume = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)


@app.function(
    image=image,
    gpu=GPU,
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name("huggingface-secret")],
    timeout=2 * 3600,
)
def smoke() -> int:
    import os

    import whitehalo as wh

    for sub in ("hf", "hf/datasets", "tmp", "checkpoints"):
        (Path("/mnt/halo") / sub).mkdir(parents=True, exist_ok=True)
    os.chdir("/workspace")

    entries = {
        "conversation_field": "messages",
        "assistant_message_template": "[/INST]",  # Ministral 3's completions marker
        "use_liger_kernel": False,
        "use_peft": True,
        "lora_r": 16,
        "lora_alpha": 32,
        "lora_target_modules": LORA_TARGETS,
        "per_device_train_batch_size": 2,
        "gradient_accumulation_steps": 1,
        "learning_rate": 1.0e-4,
        "max_steps": 10,
        "max_length": 1024,
        "packing": False,
        "eval_strategy": "no",
        "save_strategy": "steps",
        "save_steps": 10,
        "save_only_model": True,
        "logging_steps": 1,
        "report_to": "none",
        "seed": 42,
    }
    cfg = wh.InlineConfig(
        model_name_or_path=BASE_MODEL,
        output_dir=Path(OUTPUT_DIR),
        dataset=("HuggingFaceH4/ultrachat_200k@train_sft[:200]",),
        extra=tuple(wh.ConfigEntry(key=k, value=v) for k, v in entries.items()),
    )
    result = wh.sft(cfg)
    volume.commit()

    saved = sorted(str(p.relative_to(OUTPUT_DIR)) for p in Path(OUTPUT_DIR).rglob("*") if p.is_file())
    print(f"Saved {len(saved)} files under {OUTPUT_DIR}:")
    for name in saved[:20]:
        print("  ", name)
    return result.returncode


@app.local_entrypoint()
def main() -> None:
    rc = smoke.remote()
    print("Smoke test exit code:", rc, "(0 means training works)")
    if rc != 0:
        raise SystemExit(rc)
