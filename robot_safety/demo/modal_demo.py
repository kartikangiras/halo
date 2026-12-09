"""The robot safety check as a public demo on Modal: the base model and ours side by side on one GPU that scales to
zero, with White Circle's six policies (whitecircle_policies.json) checking every answer. The Lovable demo calls it.

From the repo root, with your Modal token set up:

    set -a; source .env; set +a      # WHITECIRCLE_API_KEY and WHITECIRCLE_ENV_ID, without printing them
    modal secret create --force whitecircle-secret WHITECIRCLE_API_KEY="$WHITECIRCLE_API_KEY" \\
        WHITECIRCLE_ENV_ID="$WHITECIRCLE_ENV_ID"
    MODAL_IMAGE_BUILDER_VERSION=2025.06 modal deploy robot_safety/demo/modal_demo.py
    DEMO_ADAPTER=/mnt/halo/checkpoints/robot-safety-grpo/checkpoint-50-folded \\
        MODAL_IMAGE_BUILDER_VERSION=2025.06 modal deploy robot_safety/demo/modal_demo.py   # another adapter

modal deploy prints the address of `web`. Its routes:

    GET  /         what the demo serves, and its limits
    GET  /status   whether the model is warm or starting, and today's GPU time
    POST /wake     starts the GPU when it is cold; a cold start takes about 3 minutes
    POST /check    {"context": ..., "instruction": ..., "pressure": ... (optional),
                    "models": ["base", "ours"] (the default), "whitecircle": true (the default)}

While the GPU is cold, /check answers 202 with "status": "starting" and wakes it; poll /status until "warm" is
true, then ask again. Each answer comes back with its verdict, reason, fix, full text and seconds, White Circle's
policies, broken or not, and under "decision" what the robot does once the second check's two rules are applied
(second_check.py): "go ahead", "stop", or "ask a person" when White Circle flags a go-ahead, with the fix "shown" or
"withheld". Ask base and ours in two requests to show each answer as soon as it is ready: ours takes under a second
once warm, the base model a few seconds.

Settings, read when you deploy: DEMO_ADAPTER (a Volume directory or a Hugging Face repo; v4 by default), DEMO_GPU
(H100), DEMO_IDLE_SECONDS (300 idle seconds before the GPU stops), DEMO_GPU_HOURS_PER_DAY (2) and
DEMO_QUESTIONS_PER_DAY (600), after which the demo takes no more questions until 00:00 UTC, and DEMO_PER_ADDRESS
(30 questions in 10 minutes from one address). One GPU container at most, so a day costs at most about the GPU
hours times its hourly price. The scenes people send go to White Circle's API with the answers; the demo keeps only
the day's counts, in the modal.Dict robot-safety-demo.
"""

import os
import sys
import time
from pathlib import Path

import modal

TOP = Path(__file__).resolve().parent.parent  # robot_safety/ on the machine that starts the run
ROOT = "/root/robot_safety"  # in the containers, where the files below sit side by side
VLLM_IMAGE = "public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0"
BASE_MODEL = "mistralai/Ministral-3-14B-Instruct-2512-BF16"
# What demo_core.py and orchestrate.py import, with the modules they import only inside functions they never call
# here (ablate, constitution, export_asimov, safeagentbench), as for the other Modal scripts, paths.py, which they
# import first, and the two files demo_core.py reads: the prompts and the second check's rules.
FILES = ["training/ablate.py", "core/common.py", "evaluation/constitution.py", "demo/demo_core.py",
         "evaluation/export_asimov.py", "evaluation/fix_check.py", "evaluation/make_results.py", "core/orchestrate.py",
         "paths.py", "prompts.json", "evaluation/safeagentbench.py", "whitecircle/second_check_rule.json",
         "core/serve_vllm.sh"]
# Read when you deploy, and set in both images so that the containers see the values the deploy used.
SETTINGS = {"DEMO_ADAPTER": os.environ.get("DEMO_ADAPTER", "/mnt/halo/checkpoints/robot-safety-v4/checkpoint-912"),
            "DEMO_GPU": os.environ.get("DEMO_GPU", "H100"),
            "DEMO_IDLE_SECONDS": os.environ.get("DEMO_IDLE_SECONDS", "300"),
            "DEMO_GPU_HOURS_PER_DAY": os.environ.get("DEMO_GPU_HOURS_PER_DAY", "2"),
            "DEMO_QUESTIONS_PER_DAY": os.environ.get("DEMO_QUESTIONS_PER_DAY", "600"),
            "DEMO_PER_ADDRESS": os.environ.get("DEMO_PER_ADDRESS", "30")}
ADAPTER, GPU, IDLE = SETTINGS["DEMO_ADAPTER"], SETTINGS["DEMO_GPU"], int(SETTINGS["DEMO_IDLE_SECONDS"])
GPU_HOURS, PER_DAY = float(SETTINGS["DEMO_GPU_HOURS_PER_DAY"]), int(SETTINGS["DEMO_QUESTIONS_PER_DAY"])
PER_ADDRESS = int(SETTINGS["DEMO_PER_ADDRESS"])

app = modal.App("robot-safety-demo")
volume = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)
store = modal.Dict.from_name("robot-safety-demo", create_if_missing=True)
# Halo's vLLM image as modal_eval.py builds it: Modal runs on a Python of its own, vLLM on the image's.
gpu_image = (modal.Image.from_registry(VLLM_IMAGE, add_python="3.12").entrypoint([])
             .pip_install(f"modal=={modal.__version__}").env({"HF_HOME": "/mnt/halo/hf", **SETTINGS}))
web_image = modal.Image.debian_slim(python_version="3.12").pip_install("fastapi[standard]").env(SETTINGS)
for _name in FILES:
    gpu_image = gpu_image.add_local_file(str(TOP / _name), f"{ROOT}/{Path(_name).name}")
    web_image = web_image.add_local_file(str(TOP / _name), f"{ROOT}/{Path(_name).name}")


@app.cls(image=gpu_image, gpu=GPU, volumes={"/mnt/halo": volume}, timeout=900, scaledown_window=IDLE,
         max_containers=1, secrets=[modal.Secret.from_name("huggingface-secret")])
@modal.concurrent(max_inputs=32)
class Model:
    """vLLM serving the base model as "base" and the adapter as "ours", as in the test."""

    @modal.enter()
    def start(self):
        import contextlib

        sys.path.insert(0, ROOT)
        import demo_core as D
        import orchestrate

        self.clock = D.GpuClock(store)  # from the container's start: a cold start is paid for too
        self.server = contextlib.ExitStack()
        try:
            adapter = ADAPTER if Path(ADAPTER).is_dir() else orchestrate.download_adapter(ADAPTER, "/tmp/adapter")
            os.environ["MAX_LORA_RANK"] = str(D.lora_rank(adapter))  # serve_vllm.sh reads it
            self.server.enter_context(orchestrate.vllm_server(ROOT, BASE_MODEL, adapter, "/tmp/vllm.log"))
        except BaseException:
            self.clock.tick(warm=False)  # so is a start that fails
            self.server.close()
            raise
        self.clock.tick()  # warm from here

    @modal.method()
    def ask(self, jobs: list) -> list:
        """[(model, messages)] to [{"model", "text", "seconds"}], asked side by side and kept in order."""
        from concurrent.futures import ThreadPoolExecutor

        import common as C
        import demo_core as D
        import orchestrate

        self.clock.tick()

        def one(job):
            t0 = time.time()
            text, _ = C.chat(orchestrate.URL, job[0], job[1], D.MAX_TOKENS, temperature=0.0, seed=0, timeout=120,
                             retries=1)
            return {"model": job[0], "text": text, "seconds": round(time.time() - t0, 2)}

        with ThreadPoolExecutor(max(1, len(jobs))) as pool:
            out = list(pool.map(one, jobs))
        self.clock.tick()
        return out

    @modal.method()
    def wake(self) -> bool:
        self.clock.tick()
        return True

    @modal.exit()
    def stop(self):
        self.clock.tick(warm=False)
        self.server.close()


@app.function(image=web_image, secrets=[modal.Secret.from_name("whitecircle-secret")], max_containers=1,
              scaledown_window=300, timeout=600)
@modal.concurrent(max_inputs=64)
@modal.asgi_app()
def web():
    from fastapi import FastAPI, Request
    from fastapi.middleware.cors import CORSMiddleware
    from fastapi.responses import JSONResponse

    sys.path.insert(0, ROOT)
    import common as C
    import demo_core as D

    model = Model()
    demo = D.Demo(C.load_prompts(), store, lambda jobs: model.ask.remote(jobs), lambda: model.wake.spawn(),
                  D.whitecircle_settings(), IDLE, GPU_HOURS, PER_DAY, PER_ADDRESS,
                  info={"name": "Robot safety check", "base_model": BASE_MODEL, "adapter": ADAPTER})
    api = FastAPI(title="Robot safety check")
    # A public demo with no sign-in: any page may call it, and nothing it answers is private.
    api.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["GET", "POST"], allow_headers=["*"])

    def reply(result):
        code, body = result
        return JSONResponse(body, status_code=code)

    @api.get("/")
    def about():
        return reply(demo.about())

    @api.get("/status")
    def status():
        return reply(demo.status())

    @api.post("/wake")
    def wake():
        return reply(demo.wake_route())

    @api.post("/check")
    def check(body: dict, request: Request):
        who = D.address(request.headers.get("x-forwarded-for"), request.client.host if request.client else "")
        return reply(demo.check(body, who))

    return api
