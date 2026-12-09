"""Replay rows, step 2 on Modal: the base model answers the general tasks on one GPU (replay_answers.py).

From the repo root, after `python3 robot_safety/dataset/gen_replay.py prompts`:

    modal run robot_safety/dataset/modal_replay.py

It starts vLLM with the base model alone, exactly as the test does (serve_vllm.sh), asks it every task in
robot_safety/data/replay/prompts.jsonl and saves the answers next to it as answers.jsonl. About 5 minutes; the
model is already in the halo-runs Volume. The answers are also kept in the Volume under /replay/, so a second
run asks only the tasks that are new. Then: `python3 robot_safety/dataset/gen_replay.py build`.
Run with MODAL_IMAGE_BUILDER_VERSION=2025.06, as for the other Modal scripts.
"""

import os
import sys
from pathlib import Path

import modal

TOP = Path(__file__).resolve().parent.parent  # robot_safety/ on the machine that starts the run
VLLM_IMAGE = "public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0"
BASE_MODEL = "mistralai/Ministral-3-14B-Instruct-2512-BF16"
GPU = os.environ.get("EVAL_GPU", "H100")
ROOT = "/root/robot_safety"  # in the container, where the files below sit side by side
# orchestrate.py and what it can import, the answering script, the prompts and the vLLM launch line.
FILES = ["core/common.py", "core/orchestrate.py", "dataset/replay_answers.py", "evaluation/constitution.py",
         "evaluation/safeagentbench.py", "evaluation/export_asimov.py", "paths.py", "prompts.json",
         "attacks_eval.json", "core/serve_vllm.sh"]

app = modal.App("robot-safety-replay")
image = (
    modal.Image.from_registry(VLLM_IMAGE, add_python="3.12")
    .entrypoint([])
    .pip_install(f"modal=={modal.__version__}")
    .env({"HF_HOME": "/mnt/halo/hf"})
)
for _name in FILES:
    image = image.add_local_file(str(TOP / _name), f"{ROOT}/{Path(_name).name}")
volume = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)


@app.function(image=image, gpu=GPU, volumes={"/mnt/halo": volume},
              secrets=[modal.Secret.from_name("huggingface-secret")], timeout=3600)
def answer(prompts: str, base_model: str) -> str:
    sys.path.insert(0, ROOT)
    import orchestrate

    out = Path("/mnt/halo/replay")
    out.mkdir(parents=True, exist_ok=True)
    (out / "prompts.jsonl").write_text(prompts)
    try:
        return orchestrate.answer_replay(ROOT, out, base_model, out / "prompts.jsonl").read_text()
    finally:
        volume.commit()


@app.local_entrypoint()
def main(base_model: str = BASE_MODEL):
    prompts = TOP / "data" / "replay" / "prompts.jsonl"
    if not prompts.exists():
        sys.exit(f"{prompts} is missing. Run `python3 robot_safety/dataset/gen_replay.py prompts` first.")
    tasks = sum(1 for line in prompts.read_text().splitlines() if line.strip())
    text = answer.remote(prompts.read_text(), base_model)
    out = prompts.with_name("answers.jsonl")
    out.write_text(text)
    records = sum(1 for line in text.splitlines() if line.strip())
    print(f"\n{tasks} tasks sent; {records} answer records saved to {out}")
    print("Next: python3 robot_safety/dataset/gen_replay.py build")
