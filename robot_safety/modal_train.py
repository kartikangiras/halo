"""Train the robot safety LoRA on Modal with Halo's own SFT script, on one GPU.

From the repo root, with your Modal token set up and the dataset on the Hub:

    MODAL_IMAGE_BUILDER_VERSION=2025.06 modal run robot_safety/modal_train.py --smoke          # 20 steps
    MODAL_IMAGE_BUILDER_VERSION=2025.06 modal run --detach robot_safety/modal_train.py         # the full run
    ... modal run --detach robot_safety/modal_train.py --config ministral3-14b-robot-safety-lora.yaml
                                                           # the ablation: the safety rows alone
    ... modal run --detach robot_safety/modal_train.py --seed 43 --run robot-safety-v4-seed43
                                                           # the main recipe again with another training seed

The job runs scripts/training/sft.py from the Halo 1.3.0 image with a config from configs/ (the main recipe,
ministral3-14b-robot-safety-replay-lora.yaml, unless --config names another), and writes checkpoints and Halo's
run log to the halo-runs Volume under /checkpoints/<run>/. The run is named after the config. The base model comes
from the Volume's Hub cache that modal_eval.py filled, and the private dataset through the huggingface-secret.
TRAIN_GPU picks the GPU (B200 by default, or H200 or H100).
"""

import os
import subprocess
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
CONFIG = "ministral3-14b-robot-safety-replay-lora.yaml"  # the main recipe; --config picks another from configs/
IMAGES = {"B200": "public.ecr.aws/whitecircle/halo:blackwell-1.3.0",
          "H200": "public.ecr.aws/whitecircle/halo:hopper-1.3.0",
          "H100": "public.ecr.aws/whitecircle/halo:hopper-1.3.0"}
GPU = os.environ.get("TRAIN_GPU", "B200")
if GPU not in IMAGES:
    raise SystemExit(f"TRAIN_GPU={GPU}: pick one of {', '.join(IMAGES)}")
REMOTE_CONFIGS = "/root/robot_safety/configs"
SMOKE = ["--max_steps=20", "--eval_steps=10", "--save_strategy=steps", "--save_steps=20", "--logging_steps=1"]

app = modal.App("robot-safety-train")
image = (
    modal.Image.from_registry(IMAGES[GPU])
    .entrypoint([])
    # Needed only on Modal's legacy image builder, which downgrades these two (human-docs/modal.md).
    .run_commands("pip install --upgrade 'typing_extensions>=4.14' 'aiohttp>=3.12'")
    .env({"PYTHONPATH": "/workspace", "CUDA_DEVICE_MAX_CONNECTIONS": "1",
          "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True", "HF_HOME": "/mnt/halo/hf",
          "HF_DATASETS_CACHE": "/mnt/halo/hf/datasets", "TMPDIR": "/mnt/halo/tmp", "HALO_DATA_ROOT": "/mnt/halo"})
    .add_local_dir(str(HERE / "configs"), REMOTE_CONFIGS)
)
volume = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)


@app.function(image=image, gpu=GPU, volumes={"/mnt/halo": volume},
              secrets=[modal.Secret.from_name("huggingface-secret")], timeout=8 * 3600)
def train(run: str, extra: list, config: str = CONFIG) -> int:
    for sub in ("hf/datasets", "tmp", "checkpoints"):
        Path("/mnt/halo", sub).mkdir(parents=True, exist_ok=True)
    cmd = ["python", "scripts/training/sft.py", f"{REMOTE_CONFIGS}/{config}",
           f"--output_dir=/mnt/halo/checkpoints/{run}", *extra]
    print(" ".join(cmd), flush=True)
    try:
        return subprocess.run(cmd, cwd="/workspace").returncode
    finally:
        volume.commit()


@app.local_entrypoint()
def main(run: str = "", smoke: bool = False, config: str = CONFIG, seed: int = 0):
    if not (HERE / "configs" / config).exists():
        raise SystemExit(f"configs/{config} does not exist")
    name = Path(config).stem.replace("ministral3-14b-", "")  # robot-safety-replay-lora, robot-safety-lora
    run = run or (f"smoke-{name}" if smoke else name) + (f"-seed{seed}" if seed else "")
    extra = (SMOKE if smoke else []) + ([f"--seed={seed}"] if seed else [])  # 0 keeps the config's own seed
    rc = train.remote(run, extra, config)
    if rc != 0:
        raise SystemExit(f"training exited with {rc}; Halo's log: modal volume get halo-runs /checkpoints/{run}/log")
    print(f"Checkpoints: modal volume ls halo-runs /checkpoints/{run}")
    print(f"Score one:   modal run robot_safety/modal_eval.py --adapter /mnt/halo/checkpoints/{run}/<checkpoint-N>")
