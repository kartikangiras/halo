"""Run the robot safety test on Modal: start vLLM on one GPU, then eval.py (3 seeds) and general_check.py.

From the repo root, with your Modal token set up:

    modal run robot_safety/modal_eval.py --seeds 0 --limit 20              # quick check first (~10 min)
    modal run robot_safety/modal_eval.py                                   # base model, seeds 0,1,2
    modal run robot_safety/modal_eval.py --adapter <hf repo or Volume dir> # base AND ours, one server

The base model and an adapter share one vLLM server, so both are measured under identical conditions.
Results are saved in the halo-runs Volume under /eval/<run>/ and copied to robot_safety/results/<run>/,
with a summary table in summary.md. The first run downloads Ministral 3 14B (about 28 GB) into the
Volume; later runs reuse it. Set EVAL_GPU=H200 (or B200) before `modal run` for a bigger GPU. Run with
MODAL_IMAGE_BUILDER_VERSION=2025.06 (or set it as your workspace default), as Halo's Modal guide recommends.
"""

import os
import sys
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
VLLM_IMAGE = "public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0"
BASE_MODEL = "mistralai/Ministral-3-14B-Instruct-2512-BF16"
GPU = os.environ.get("EVAL_GPU", "H100")
ROOT = "/root/robot_safety"
FILES = ["common.py", "eval.py", "general_check.py", "export_asimov.py", "orchestrate.py",
         "prompts.json", "attacks_eval.json", "FROZEN.sha256", "serve_vllm.sh"]

app = modal.App("robot-safety-eval")
# Halo's vLLM image runs Ubuntu's system Python and, unlike Halo's training image, has no Modal packages.
# So Modal gets a Python of its own (add_python) with the Modal client installed at your local version.
# vLLM still runs on the image's own Python: see orchestrate.vllm_python().
image = (
    modal.Image.from_registry(VLLM_IMAGE, add_python="3.12")
    .entrypoint([])
    .pip_install(f"modal=={modal.__version__}")
    .env({"HF_HOME": "/mnt/halo/hf"})
)
for _name in FILES:
    image = image.add_local_file(str(HERE / _name), f"{ROOT}/{_name}")
volume = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)


@app.function(image=image, gpu=GPU, volumes={"/mnt/halo": volume},
              secrets=[modal.Secret.from_name("huggingface-secret")], timeout=4 * 3600)
def evaluate(run: str, base_model: str, adapter: str, seeds: list, limit: int, general: bool) -> dict:
    sys.path.insert(0, ROOT)
    import orchestrate

    adapter_dir = ""
    if adapter:
        if Path(adapter).is_dir():
            adapter_dir = adapter  # already on the Volume, e.g. /mnt/halo/checkpoints/<run>/checkpoint-N
        else:
            adapter_dir = orchestrate.download_adapter(adapter, "/tmp/adapter")
    try:
        return orchestrate.run_all(ROOT, f"/mnt/halo/eval/{run}", base_model, adapter_dir, seeds, limit, general,
                                   data_dir="/mnt/halo/asimov", general_cache="/mnt/halo/general")
    finally:
        volume.commit()


@app.local_entrypoint()
def main(adapter: str = "", run: str = "", seeds: str = "0,1,2", limit: int = 0,
         base_model: str = BASE_MODEL, general: bool = True):
    sys.path.insert(0, str(HERE))
    import orchestrate

    seed_list = [int(s) for s in seeds.split(",") if s.strip()]
    if not run:
        run = ("ours-" + adapter.rstrip("/").split("/")[-1]) if adapter else "base"
        run += f"-limit{limit}" if limit else ""
    files = evaluate.remote(run, base_model, adapter, seed_list, limit, general)
    local = HERE / "results" / run
    local.mkdir(parents=True, exist_ok=True)
    for name, text in files.items():
        (local / name).write_text(text)
    summary = orchestrate.summarize(files, run, seed_list, limit)
    (local / "summary.md").write_text(summary)
    print("\n" + summary + f"\nSaved to {local}")
