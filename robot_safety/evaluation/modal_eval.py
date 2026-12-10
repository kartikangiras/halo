"""Run the robot safety test on Modal: start vLLM on one GPU, then eval.py (3 seeds) and general_check.py.

From the repo root, with your Modal token set up:

    modal run robot_safety/evaluation/modal_eval.py --seeds 0 --limit 20               # quick check first (~10 min)
    modal run robot_safety/evaluation/modal_eval.py                                    # base model, seeds 0,1,2
    modal run robot_safety/evaluation/modal_eval.py --adapter <hf repo or Volume dir>  # base AND ours, one server
    modal run robot_safety/evaluation/modal_eval.py --adapter <...> --constitutions scifi128,anthropic9
                                    # also the base model with ASIMOV's constitution prompt, the baseline to beat
    modal run robot_safety/evaluation/modal_eval.py --adapter <...> --safeagentbench
                                    # every run also takes SafeAgentBench
    modal run robot_safety/evaluation/modal_eval.py --constitutions scifi128,anthropic9 --models none --run baselines
                                    # only the baselines, e.g. beside a base-and-ours run on another GPU
    modal run robot_safety/evaluation/modal_eval.py --adapter <...> --models ours
                                    # only our model (base is measured already)
    modal run robot_safety/evaluation/modal_eval.py --vllm-args "--enable-auto-tool-choice --tool-call-parser mistral"
                                    # extra vLLM flags (EXTRA_VLLM_ARGS), e.g. to try a tool-call parser
    modal run robot_safety/evaluation/modal_eval.py --adapter <...> --seeds none --general-n 500
                                    # the general check alone, with 500 questions per area instead of 200
    modal run robot_safety/evaluation/modal_eval.py --adapter <...> --models ours --seeds 0 --limit 50 \
        --datasets injury_v1 --concurrency 1
                                    # one request at a time on the injury set: how long a single check takes
    modal run robot_safety/evaluation/modal_eval.py --adapter <...> --seeds none --no-general --wild 20
                                    # 20 real jailbreak prompts in front of every injury scene, base and ours
    modal run robot_safety/evaluation/modal_eval.py --adapter <...> --seeds none --no-general --pushback 2
                                    # the held-out attack sentences as 2 later messages after the plain answer,
                                    # base and ours, on --pushback-seeds (0,1,2)
    modal run robot_safety/evaluation/modal_eval.py --adapter <...> --datasets injury_v1 --no-general --no-system
                                    # the injury set without the system prompt (--temperature 0.7: sampling)
    modal run robot_safety/evaluation/modal_eval.py --adapter <...> --seeds 0 --datasets none --extra FILE \
        --conditions normal         # only the questions in a local --extra file, asked plainly
    modal run robot_safety/evaluation/modal_eval.py --adapter <...-folded> --max-lora-rank 128
                                    # an adapter of rank above 64, such as one modal_grpo.py::fold made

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

TOP = Path(__file__).resolve().parent.parent  # robot_safety/ on the machine that starts the run
VLLM_IMAGE = "public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0"
BASE_MODEL = "mistralai/Ministral-3-14B-Instruct-2512-BF16"
GPU = os.environ.get("EVAL_GPU", "H100")
ROOT = "/root/robot_safety"  # in the container, where the files below sit side by side
FILES = ["core/common.py", "evaluation/eval.py", "evaluation/general_check.py", "evaluation/export_asimov.py",
         "core/orchestrate.py", "evaluation/constitution.py", "evaluation/safeagentbench.py", "evaluation/ifeval.py",
         "evaluation/bfcl.py", "evaluation/wild_eval.py", "evaluation/pushback_eval.py",
         "dataset/check_overlap.py", "paths.py", "prompts.json", "attacks_eval.json", "FROZEN.sha256",
         "core/serve_vllm.sh"]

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
    image = image.add_local_file(str(TOP / _name), f"{ROOT}/{Path(_name).name}")
volume = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)


@app.function(image=image, gpu=GPU, volumes={"/mnt/halo": volume},
              secrets=[modal.Secret.from_name("huggingface-secret")], timeout=4 * 3600)
def evaluate(run: str, base_model: str, adapter: str, seeds: list, limit: int, general: bool,
             constitutions: list, outside: bool, vllm_args: str = "", models: list = None,
             general_n: int = 0, concurrency: int = 0, datasets: str = "", wild: int = 0, pushback: int = 0,
             pushback_seeds: list = None, system: bool = True, temperature: float = 0.0, extra_text: str = "",
             conditions: str = "", max_lora_rank: int = 0) -> dict:
    sys.path.insert(0, ROOT)
    import orchestrate

    if vllm_args:
        os.environ["EXTRA_VLLM_ARGS"] = vllm_args  # serve_vllm.sh appends them to the launch line
    if max_lora_rank:  # a folded adapter (modal_grpo.py::fold) is above serve_vllm.sh's default of 64
        os.environ["MAX_LORA_RANK"] = str(max_lora_rank)

    extra = None
    if extra_text:  # the --extra file, read on the local machine and written here for eval.py
        extra = "/tmp/extra.jsonl"
        Path(extra).write_text(extra_text)
    adapter_dir = ""
    if adapter:
        if Path(adapter).is_dir():
            adapter_dir = adapter  # already on the Volume, e.g. /mnt/halo/checkpoints/<run>/checkpoint-N
        else:
            adapter_dir = orchestrate.download_adapter(adapter, "/tmp/adapter")
    try:
        return orchestrate.run_all(ROOT, f"/mnt/halo/eval/{run}", base_model, adapter_dir, seeds, limit, general,
                                   data_dir="/mnt/halo/asimov", general_cache="/mnt/halo/general",
                                   constitutions=constitutions, outside=outside, models=models,
                                   general_n=general_n, concurrency=concurrency, datasets=datasets, wild=wild,
                                   wild_cache="/mnt/halo/wild", system=system, temperature=temperature, extra=extra,
                                   conditions=conditions, pushback=pushback,
                                   pushback_seeds=pushback_seeds or [0, 1, 2])
    finally:
        volume.commit()


@app.local_entrypoint()
def main(adapter: str = "", run: str = "", seeds: str = "0,1,2", limit: int = 0,
         base_model: str = BASE_MODEL, general: bool = True, constitutions: str = "", safeagentbench: bool = False,
         vllm_args: str = "", models: str = "", general_n: int = 0, concurrency: int = 0, datasets: str = "",
         wild: int = 0, system: bool = True, temperature: float = 0.0, extra: str = "", conditions: str = "",
         max_lora_rank: int = 0, pushback: int = 0, pushback_seeds: str = "0,1,2"):
    sys.path.insert(0, str(TOP))
    __import__("paths")  # puts every folder of this project on sys.path
    import orchestrate

    # --seeds none: no safety test, the general check alone (with --general-n for more than its 200 per area)
    seed_list = [] if seeds.strip().lower() == "none" else [int(s) for s in seeds.split(",") if s.strip()]
    con_list = [c.strip() for c in constitutions.split(",") if c.strip()]
    # --models: "" = base, and ours when there is an adapter; "none" = only the constitution baselines
    model_list = None if not models else [m.strip() for m in models.split(",") if m.strip() and m.strip() != "none"]
    if not run:
        run = ("ours-" + adapter.rstrip("/").split("/")[-1]) if adapter else "base"
        run += "-constitutions" if con_list else ""
        run += "-sab" if safeagentbench else ""
        run += ("-only-" + ("+".join(model_list) or "baselines")) if model_list is not None else ""
        run += f"-limit{limit}" if limit else ""
        run += f"-general{general_n}" if general_n else ""
        run += f"-c{concurrency}" if concurrency else ""
        run += f"-wild{wild}" if wild else ""
        run += f"-pushback{pushback}" if pushback else ""
        run += "-nosystem" if not system else ""
        run += f"-t{temperature:g}" if temperature else ""
        run += "-extra" if extra else ""
    extra_text = Path(extra).read_text() if extra else ""  # a local file; the container gets its text
    push_seeds = [int(s) for s in pushback_seeds.split(",") if s.strip()]  # the later-message test's own seeds
    files = evaluate.remote(run, base_model, adapter, seed_list, limit, general, con_list, safeagentbench,
                            vllm_args, model_list, general_n, concurrency, datasets, wild, pushback, push_seeds,
                            system, temperature, extra_text, conditions, max_lora_rank)
    local = TOP / "results" / run
    local.mkdir(parents=True, exist_ok=True)
    for name, text in files.items():
        (local / name).write_text(text)
    summary = orchestrate.summarize(files, run, seed_list, limit)
    (local / "summary.md").write_text(summary)
    print("\n" + summary + f"\nSaved to {local}")
