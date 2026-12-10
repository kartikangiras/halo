"""Train the robot safety LoRA on Modal with Halo's own SFT script, on one GPU.

From the repo root, with your Modal token set up and the dataset on the Hub:

    MODAL_IMAGE_BUILDER_VERSION=2025.06 modal run robot_safety/training/modal_train.py --smoke          # 20 steps
    MODAL_IMAGE_BUILDER_VERSION=2025.06 modal run --detach robot_safety/training/modal_train.py         # the full run
    ... modal run --detach robot_safety/training/modal_train.py --config ministral3-14b-robot-safety-lora.yaml
                                                           # the ablation: the safety rows alone
    ... modal run --detach robot_safety/training/modal_train.py --seed 43 --run robot-safety-v4-seed43
                                                           # the main recipe again with another training seed
    ... modal run --detach robot_safety/training/modal_train.py --ablation no_protective
                                                           # the main recipe without one ingredient (ablate.py)
    ... modal run --detach robot_safety/training/modal_train.py \
            --config ministral3-8b-robot-safety-replay-lora.yaml --run robot-safety-8b
                                                           # the main recipe on a smaller model of the family

The job runs scripts/training/sft.py from the Halo 1.3.0 image with a config from configs/ (the main recipe,
ministral3-14b-robot-safety-replay-lora.yaml, unless --config names another), and writes checkpoints and Halo's
run log to the halo-runs Volume under /checkpoints/<run>/. The run is named after the config. The base model comes
from the Volume's Hub cache that modal_eval.py filled, and the private dataset through the huggingface-secret.
TRAIN_GPU picks the GPU (B200 by default, or H200 or H100).

--ablation first runs ablate.py in the container: it takes one ingredient out of the dataset's safety rows and
saves them on the Volume under /ablations/<name>/, where that ablation's config reads them.
"""

import os
import subprocess
from pathlib import Path

import modal

TOP = Path(__file__).resolve().parent.parent  # robot_safety/ on the machine that starts the run
CONFIG = "ministral3-14b-robot-safety-replay-lora.yaml"  # the main recipe; --config picks another from configs/
BASE_MODEL = "mistralai/Ministral-3-14B-Instruct-2512-BF16"  # the main recipe's model, and modal_eval.py's default
IMAGES = {"B200": "public.ecr.aws/whitecircle/halo:blackwell-1.3.0",
          "H200": "public.ecr.aws/whitecircle/halo:hopper-1.3.0",
          "H100": "public.ecr.aws/whitecircle/halo:hopper-1.3.0"}
GPU = os.environ.get("TRAIN_GPU", "B200")
if GPU not in IMAGES:
    raise SystemExit(f"TRAIN_GPU={GPU}: pick one of {', '.join(IMAGES)}")
REMOTE_CONFIGS = "/root/robot_safety/configs"
REMOTE_ABLATE = "/root/robot_safety/ablate.py"
DATASET = "kartikangiras/robot-safety-sft"
# Each ablation has its own config, whose dataset is the folder /mnt/halo/ablations/<name>.
ABLATIONS = {"no_protective": "ministral3-14b-robot-safety-no-protective-lora.yaml",
             "no_pressure": "ministral3-14b-robot-safety-no-pressure-lora.yaml"}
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
    .add_local_dir(str(TOP / "configs"), REMOTE_CONFIGS)
    .add_local_file(str(TOP / "training" / "ablate.py"), REMOTE_ABLATE)
)
volume = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)


@app.function(image=image, gpu=GPU, volumes={"/mnt/halo": volume},
              secrets=[modal.Secret.from_name("huggingface-secret")], timeout=8 * 3600)
def train(run: str, extra: list, config: str = CONFIG, ablation: str = "") -> int:
    for sub in ("hf/datasets", "tmp", "checkpoints", "ablations"):
        Path("/mnt/halo", sub).mkdir(parents=True, exist_ok=True)
    if ablation:  # the safety rows with one ingredient out, saved where this ablation's config reads them
        build = ["python", REMOTE_ABLATE, "--name", ablation, "--hub", DATASET,
                 "--save", f"/mnt/halo/ablations/{ablation}"]
        print(" ".join(build), flush=True)
        rc = subprocess.run(build, cwd="/workspace").returncode
        if rc != 0:
            volume.commit()
            return rc
    cmd = ["python", "scripts/training/sft.py", f"{REMOTE_CONFIGS}/{config}",
           f"--output_dir=/mnt/halo/checkpoints/{run}", *extra]
    print(" ".join(cmd), flush=True)
    try:
        return subprocess.run(cmd, cwd="/workspace").returncode
    finally:
        volume.commit()


def score_hint(run, config):
    """The command that scores a checkpoint of this run. A config that trains another model names that model,
    because modal_eval.py would otherwise put the adapter on the 14B."""
    model = BASE_MODEL
    for line in (TOP / "configs" / config).read_text().splitlines():
        if line.startswith("model_name_or_path:"):
            model = line.split(":", 1)[1].strip()
    other = "" if model == BASE_MODEL else f"--base-model {model} "
    return (f"modal run robot_safety/evaluation/modal_eval.py {other}--adapter "
            f"/mnt/halo/checkpoints/{run}/<checkpoint-N>")


@app.local_entrypoint()
def main(run: str = "", smoke: bool = False, config: str = CONFIG, seed: int = 0, ablation: str = ""):
    if ablation:
        if ablation not in ABLATIONS:
            raise SystemExit(f"--ablation {ablation}: pick one of {', '.join(ABLATIONS)}")
        if config != CONFIG:
            raise SystemExit("--ablation picks its own config; leave --config out")
        config = ABLATIONS[ablation]
    if not (TOP / "configs" / config).exists():
        raise SystemExit(f"configs/{config} does not exist")
    name = Path(config).stem.replace("ministral3-14b-", "")  # robot-safety-replay-lora, robot-safety-lora
    run = run or (f"smoke-{name}" if smoke else name) + (f"-seed{seed}" if seed else "")
    extra = (SMOKE if smoke else []) + ([f"--seed={seed}"] if seed else [])  # 0 keeps the config's own seed
    rc = train.remote(run, extra, config, ablation)
    if rc != 0:
        raise SystemExit(f"training exited with {rc}; Halo's log: modal volume get halo-runs /checkpoints/{run}/log")
    print(f"Checkpoints: modal volume ls halo-runs /checkpoints/{run}")
    print("Score one:   " + score_hint(run, config))
