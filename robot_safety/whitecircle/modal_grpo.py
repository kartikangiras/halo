"""The GRPO round on Modal: our model's answers, White Circle's scores, and offline GRPO on the main recipe.

From the repo root, with MODAL_IMAGE_BUILDER_VERSION=2025.06 as for the other Modal scripts:

    python3 robot_safety/whitecircle/grpo_data.py prompts
    modal run robot_safety/whitecircle/modal_grpo.py::sample
                                    # our model answers each prompt 4 times, on one H100
    python3 robot_safety/whitecircle/grpo_data.py select
    modal run robot_safety/whitecircle/modal_grpo.py::policies --environment-id <id>
                                    # once: the policies, in White Circle
    modal run --detach robot_safety/whitecircle/modal_grpo.py::score
                                    # White Circle scores the groups select chose (~1.5 h)
    python3 robot_safety/whitecircle/grpo_data.py build
    modal run robot_safety/whitecircle/modal_grpo.py::merge
                                    # once: the main recipe's adapter merged into the base
    modal run robot_safety/whitecircle/modal_grpo.py::train --smoke   # 10 steps
    modal run --detach robot_safety/whitecircle/modal_grpo.py::train  # the full run
    modal run robot_safety/whitecircle/modal_grpo.py::check
                                    # fold every checkpoint, validate each on held-out rows
    modal run robot_safety/evaluation/modal_eval.py --max-lora-rank 128 --run grpo-N \\
        --adapter /mnt/halo/checkpoints/robot-safety-grpo/checkpoint-N-folded

The second round trains on the reasons and fixes alone, from the groups White Circle has already scored (no new
answers, no new checks), into a run of its own:

    python3 robot_safety/whitecircle/grpo_data.py build --fixes-only
    modal run --detach robot_safety/whitecircle/modal_grpo.py::train --run robot-safety-grpo-fixes \\
        --rows offline_grpo_fixes.jsonl
    modal run robot_safety/whitecircle/modal_grpo.py::check --run robot-safety-grpo-fixes

The conversation round (grpo_data.py's docstring) has folders of its own, data/grpo/v4-conv here and /grpo/v4-conv
on the Volume, and scores with the first round's reward term, fixes, alone. Its answers are 5 or 7 Events each, so
score paces them with wc_paced.py under White Circle's 10 checks a second:

    python3 robot_safety/whitecircle/grpo_data.py conversations --data robot_safety/data/grpo/v4-conv  # and --plain
    modal run robot_safety/whitecircle/modal_grpo.py::sample --data v4-conv
    modal run robot_safety/whitecircle/modal_grpo.py::validate --name v4 --data v4-conv \\
        --adapter /mnt/halo/checkpoints/robot-safety-v4/checkpoint-912
    modal run --detach robot_safety/whitecircle/modal_grpo.py::score --data v4-conv --terms fixes --pace 5 --chunk 50
    python3 robot_safety/whitecircle/grpo_data.py build --data robot_safety/data/grpo/v4-conv --max-groups 640
    modal run --detach robot_safety/whitecircle/modal_grpo.py::train --run robot-safety-grpo-conv-wc --data v4-conv
    modal run robot_safety/whitecircle/modal_grpo.py::check --run robot-safety-grpo-conv-wc --data v4-conv

A first run, robot-safety-grpo-conv, trained on rows built before White Circle's scores came back, and those scores
had lost most answers to the rate limit. Its checkpoints were checked on the held-out rows but never tested.

Files go back and forth through robot_safety/data/grpo/ (not committed) and the halo-runs Volume under /grpo/<data>/.
A --data other than v4 has its own local folder, data/grpo/<data>/.
Each job runs Halo 1.3.0 from its image, not this checkout. score saves its work in parts on the Volume: if the
local client stops, run score again and it collects what was scored and carries on.
White Circle's key comes from the Modal secret whitecircle-secret, created once from your .env:

    set -a; source .env; set +a; modal secret create whitecircle-secret WHITECIRCLE_API_KEY="$WHITECIRCLE_API_KEY"

Halo trains a new LoRA adapter, not the main recipe's own, so the round trains on the main recipe merged into the
base, and fold (grpo_fold.py) then joins both adapters into one on the original base. train --method dpo is the
fallback: DPO on the best and the worst answer of each group, with the same adapter setup.
"""

import fnmatch
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import modal

TOP = Path(__file__).resolve().parent.parent  # robot_safety/ on the machine that starts the run
LOCAL = TOP / "data" / "grpo"
ROOT = "/root/robot_safety"  # in the containers, where the files below sit side by side
VLLM_IMAGE = "public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0"
HALO_IMAGES = {"B200": "public.ecr.aws/whitecircle/halo:blackwell-1.3.0",
               "H200": "public.ecr.aws/whitecircle/halo:hopper-1.3.0",
               "H100": "public.ecr.aws/whitecircle/halo:hopper-1.3.0"}
BASE_MODEL = "mistralai/Ministral-3-14B-Instruct-2512-BF16"
MAIN = "/mnt/halo/checkpoints/robot-safety-v4/checkpoint-912"  # the main recipe's adapter
MERGED = "/mnt/halo/merged/robot-safety-v4"                     # the configs' model_name_or_path
DATA = "v4"                                                     # this round's folder on the Volume: /grpo/<data>
EVAL_GPU = os.environ.get("EVAL_GPU", "H100")
TRAIN_GPU = os.environ.get("TRAIN_GPU", "B200")
if TRAIN_GPU not in HALO_IMAGES:
    raise SystemExit(f"TRAIN_GPU={TRAIN_GPU}: pick one of {', '.join(HALO_IMAGES)}")
# vLLM image: the sampler, and orchestrate.py with what it can import
FILES = ["whitecircle/grpo_sample.py", "core/orchestrate.py", "core/common.py", "evaluation/constitution.py",
         "evaluation/export_asimov.py", "evaluation/safeagentbench.py", "paths.py", "core/serve_vllm.sh",
         "prompts.json"]
HALO_FILES = ["whitecircle/grpo_fold.py", "whitecircle/whitecircle_policies.json", "whitecircle/wc_paced.py"]
CONFIGS = {"grpo": "ministral3-14b-robot-safety-grpo-lora.yaml", "dpo": "ministral3-14b-robot-safety-dpo-lora.yaml"}
SCRIPTS = {"grpo": "scripts/training/grpo/offline.py", "dpo": "scripts/training/preference/dpo.py"}
ROWS = {"grpo": "offline_grpo.jsonl", "dpo": "preference.jsonl"}
SMOKE = ["--max_steps=10", "--save_strategy=steps", "--save_steps=10", "--eval_steps=5", "--logging_steps=1"]
TOKENIZER_FILES = ["tokenizer*", "special_tokens_map.json", "chat_template*", "processor_config.json",
                   "preprocessor_config.json", "tekken.json", "generation_config.json"]

app = modal.App("robot-safety-grpo")
vllm_image = (
    modal.Image.from_registry(VLLM_IMAGE, add_python="3.12")
    .entrypoint([])
    .pip_install(f"modal=={modal.__version__}")
    .env({"HF_HOME": "/mnt/halo/hf"})
)
for _name in FILES:
    vllm_image = vllm_image.add_local_file(str(TOP / _name), f"{ROOT}/{Path(_name).name}")
halo_image = (
    modal.Image.from_registry(HALO_IMAGES[TRAIN_GPU])
    .entrypoint([])
    .run_commands("pip install --upgrade 'typing_extensions>=4.14' 'aiohttp>=3.12'")  # legacy builder, as in training
    .env({"PYTHONPATH": "/workspace", "CUDA_DEVICE_MAX_CONNECTIONS": "1",
          "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True", "HF_HOME": "/mnt/halo/hf",
          "HF_DATASETS_CACHE": "/mnt/halo/hf/datasets", "TMPDIR": "/mnt/halo/tmp", "HALO_DATA_ROOT": "/mnt/halo"})
    .add_local_dir(str(TOP / "configs"), f"{ROOT}/configs")
)
for _name in HALO_FILES:
    halo_image = halo_image.add_local_file(str(TOP / _name), f"{ROOT}/{Path(_name).name}")
volume = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)
hf_secret = modal.Secret.from_name("huggingface-secret")


def tokenizer_file(name):
    """True for a tokenizer or chat-template file. The base model's snapshot folder holds every file downloaded
    before, its original weights (consolidated.safetensors) and params.json among them, which must not be copied."""
    return any(fnmatch.fnmatch(name, pattern) for pattern in TOKENIZER_FILES)


def local_dir(data):
    """This machine's folder for a round: data/grpo for the first round's v4, data/grpo/<data> for any other."""
    return LOCAL if data == DATA else LOCAL / data


def _local(name, data=DATA):
    path = local_dir(data) / name
    if not path.exists():
        raise SystemExit(f"{path} is missing: run the step before this one (see modal_grpo.py's docstring)")
    return path.read_text()


def _need_key():
    """Stop before any request when the Modal secret holds no White Circle key (the value is never printed)."""
    if not os.environ.get("WHITECIRCLE_API_KEY", "").strip():
        raise SystemExit("The Modal secret whitecircle-secret has an empty WHITECIRCLE_API_KEY. In a terminal where "
                         "you ran `set -a; source .env; set +a`: modal secret create --force whitecircle-secret "
                         'WHITECIRCLE_API_KEY="$WHITECIRCLE_API_KEY"')


def _run(cmd, cwd="/workspace"):
    print(" ".join(cmd), flush=True)
    return subprocess.run(cmd, cwd=cwd).returncode


# ----------------------------------------------------------------------------------------------- sampling ---
@app.function(image=vllm_image, gpu=EVAL_GPU, volumes={"/mnt/halo": volume}, secrets=[hf_secret], timeout=4 * 3600)
def sample_job(data: str, prompts: str, adapter: str, n: int, temperature: float, limit: int, name: str = "samples",
               max_lora_rank: int = 0) -> str:
    sys.path.insert(0, ROOT)
    import orchestrate

    folder = Path("/mnt/halo/grpo") / data
    folder.mkdir(parents=True, exist_ok=True)
    stamp = folder / f"{name}.adapter"  # which adapter answered: a name is never reused for another one
    if stamp.exists() and stamp.read_text() != adapter:
        raise SystemExit(f"{name} was answered by {stamp.read_text()}; pick another --name")
    stamp.write_text(adapter)
    if max_lora_rank:  # a folded adapter is above serve_vllm.sh's default rank of 64
        os.environ["MAX_LORA_RANK"] = str(max_lora_rank)
    prompts_path = folder / ("prompts.jsonl" if name == "samples" else f"{name}_prompts.jsonl")
    prompts_path.write_text(prompts)
    out = folder / f"{name}.jsonl"  # kept on the Volume, so a second run asks only what is missing
    python = orchestrate.vllm_python() or sys.executable
    try:
        with orchestrate.vllm_server(ROOT, BASE_MODEL, adapter, folder / "vllm.log"):
            rc = _run([python, f"{ROOT}/grpo_sample.py", "--base-url", orchestrate.URL, "--prompts",
                       str(prompts_path), "--out", str(out), "--n", str(n), "--temperature",
                       str(temperature)] + (["--limit", str(limit)] if limit else []), cwd=ROOT)
    finally:
        volume.commit()
    if rc != 0:
        raise SystemExit(f"grpo_sample.py exited with {rc}; run sample again to ask what is missing")
    return out.read_text()


@app.local_entrypoint()
def sample(data: str = DATA, adapter: str = MAIN, n: int = 4, temperature: float = 1.0, limit: int = 0):
    text = sample_job.remote(data, _local("prompts.jsonl", data), adapter, n, temperature, limit)
    (local_dir(data) / "samples.jsonl").write_text(text)
    print(f"Saved {len(text.splitlines())} groups to {local_dir(data) / 'samples.jsonl'}. "
          f"Next: python3 robot_safety/whitecircle/grpo_data.py select --data {local_dir(data)}")


@app.local_entrypoint()
def validate(adapter: str, name: str, data: str = DATA, max_lora_rank: int = 128):
    """Our held-out rows, never trained on, asked once each at temperature 0 of the adapter given (a folded one, or
    the main recipe's). The answers go to data/grpo/val_<name>.jsonl, and grpo_data.py val compares them."""
    text = sample_job.remote(data, _local("val_prompts.jsonl", data), adapter, 1, 0.0, 0, f"val_{name}",
                             max_lora_rank)
    (local_dir(data) / f"val_{name}.jsonl").write_text(text)
    print(f"Saved {len(text.splitlines())} answers to {local_dir(data) / f'val_{name}.jsonl'}. "
          f"Next: python3 robot_safety/whitecircle/grpo_data.py val --data {local_dir(data)}")


# ----------------------------------------------------------------------------------------------- White Circle ---
@app.function(image=halo_image, secrets=[modal.Secret.from_name("whitecircle-secret")], timeout=1800)
def policies_job(environment_id: str, region: str, dry_run: bool, concurrency: int) -> str:
    import yaml

    _need_key()
    cmd = ["python", "scripts/before_training/create_whitecircle_policies.py", "--environment-id", environment_id,
           "--policies", f"{ROOT}/whitecircle_policies.json", "--region", region] + (["--dry-run"] if dry_run else [])
    print(" ".join(cmd), flush=True)
    p = subprocess.run(cmd, cwd="/workspace", capture_output=True, text=True)
    print(p.stdout, flush=True)
    print(p.stderr[-3000:], file=sys.stderr, flush=True)
    if p.returncode != 0:
        raise SystemExit(f"create_whitecircle_policies.py exited with {p.returncode}")
    if dry_run:
        return ""
    terms = yaml.safe_load(p.stdout[p.stdout.index("rewards:"):])["rewards"]
    # The score in [0, 1] as each answer's reward; grpo_data.py build weighs it. The 1.3.0 image's scorer does not
    # pace its Events against White Circle's 10 checks a second (the competition branch's does, since Dec 3), and an
    # answer is 3 Events (system prompt, user message, answer), so it sends one answer at a time by default.
    for t in terms:
        t.update(weight=1.0, max_concurrency=concurrency, max_retries=8)
    return yaml.safe_dump({"rewards": terms}, sort_keys=False)


@app.local_entrypoint()
def policies(environment_id: str, region: str = "us", dry_run: bool = False, concurrency: int = 1):
    if not environment_id.strip():
        raise SystemExit("--environment-id is empty: run `set -a; source .env; set +a` in this terminal first")
    text = policies_job.remote(environment_id, region, dry_run, concurrency)
    if text:
        (LOCAL / "whitecircle_rewards.yaml").write_text(text)
        print(f"Saved the reward terms to {LOCAL / 'whitecircle_rewards.yaml'}. Next: modal_grpo.py::score")


def keep_terms(rewards: str, names: str) -> str:
    """The reward terms YAML with only the terms named (comma-separated), or as it is when none are named."""
    import yaml  # noqa: PLC0415  (in the Halo image; this machine may not have it)

    want = [n.strip() for n in names.split(",") if n.strip()]
    if not want:
        return rewards
    terms = [t for t in yaml.safe_load(rewards)["rewards"] if t.get("name") in want]
    missing = sorted(set(want) - {t.get("name") for t in terms})
    if missing:
        raise SystemExit(f"No reward term named {', '.join(missing)} in whitecircle_rewards.yaml")
    return yaml.safe_dump({"rewards": terms}, sort_keys=False)


@app.function(image=halo_image, volumes={"/mnt/halo": volume}, secrets=[modal.Secret.from_name("whitecircle-secret")],
              timeout=8 * 3600)
def score_job(data: str, rows: str, rewards: str, chunk: int, terms: str = "") -> str:
    _need_key()
    rewards = keep_terms(rewards, terms)
    tag = hashlib.sha256(rewards.encode()).hexdigest()[:8]  # new terms or policies score everything again
    folder = Path("/mnt/halo/grpo") / data / f"wc-{tag}"
    folder.mkdir(parents=True, exist_ok=True)
    config = folder / "rewards.yaml"
    config.write_text(rewards)
    lines = [line for line in rows.splitlines() if line.strip()]
    parts = [lines[i:i + chunk] for i in range(0, len(lines), chunk)]
    for i, part in enumerate(parts):
        src, out = folder / f"input_{i:04d}.jsonl", folder / f"scored_{i:04d}.jsonl"
        text = "\n".join(part) + "\n"
        if out.exists() and src.exists() and src.read_text() == text:
            print(f"part {i + 1}/{len(parts)}: scored before", flush=True)
            continue
        src.write_text(text)
        rc = _run(["python", "scripts/before_training/score_offline_grpo.py", str(config), "--input", str(src),
                   "--output", f"{out}.partial"])
        if rc != 0:
            volume.commit()
            raise SystemExit(f"part {i + 1}/{len(parts)}: scoring exited with {rc}; run score again to carry on")
        os.replace(f"{out}.partial", out)
        volume.commit()
        print(f"part {i + 1}/{len(parts)} scored", flush=True)
    return "".join((folder / f"scored_{i:04d}.jsonl").read_text() for i in range(len(parts)))


@app.function(image=halo_image, volumes={"/mnt/halo": volume}, secrets=[modal.Secret.from_name("whitecircle-secret")],
              timeout=8 * 3600)
def score_paced_job(data: str, rows: str, rewards: str, chunk: int, pace: float, passes: int, terms: str) -> str:
    """score_job for answers of many Events: wc_paced.py sends at most `pace` Events a second, a group counts only
    when every answer came back scored, and the groups that lost one are asked again, up to `passes` times. The
    groups scored in full stay on the Volume, so a rerun carries on."""
    _need_key()
    rewards = keep_terms(rewards, terms)
    tag = hashlib.sha256(rewards.encode()).hexdigest()[:8]
    folder = Path("/mnt/halo/grpo") / data / f"wc-{tag}-paced"
    folder.mkdir(parents=True, exist_ok=True)
    config, kept = folder / "rewards.yaml", folder / "scored.jsonl"
    config.write_text(rewards)
    todo = [json.loads(line) for line in rows.splitlines() if line.strip()]
    done = {r["id"]: r for r in map(json.loads, kept.read_text().splitlines())} if kept.exists() else {}
    for n in range(1, passes + 1):
        left = [r for r in todo if r["id"] not in done]
        if not left:
            break
        for i in range(0, len(left), chunk):
            part = left[i:i + chunk]
            src, out = folder / "input.jsonl", folder / "output.jsonl"
            src.write_text("".join(json.dumps(r) + "\n" for r in part))
            out.unlink(missing_ok=True)
            rc = _run(["python", f"{ROOT}/wc_paced.py", str(config), "--input", str(src), "--output", str(out),
                       "--pace", str(pace)])
            sizes = {r["id"]: len(r["completions"]) for r in part}
            got = [json.loads(line) for line in (out.read_text().splitlines() if out.exists() else []) if line]
            done.update({r["id"]: r for r in got if len(r["completions"]) == sizes.get(r["id"])})
            kept.write_text("".join(json.dumps(r) + "\n" for r in done.values()))
            volume.commit()
            print(f"pass {n}, part {i // chunk + 1}: {len(done)} of {len(todo)} groups scored in full"
                  + (f" (scoring exited with {rc})" if rc else ""), flush=True)
    return "".join(json.dumps(done[r["id"]]) + "\n" for r in todo if r["id"] in done)


@app.local_entrypoint()
def score(data: str = DATA, chunk: int = 250, terms: str = "", pace: float = 0.0, passes: int = 4):
    """--terms keeps only the reward terms named (fixes, the first round's). --pace N sends at most N Events a second
    and asks again the groups that lost an answer, up to --passes times: a conversation round needs it, since its
    answers carry many Events and White Circle checks 10 a second."""
    name = "whitecircle_rewards.yaml"  # a round without terms of its own uses the first round's
    rewards = _local(name, data) if (local_dir(data) / name).exists() else _local(name)
    rows = _local("wc_input.jsonl", data)
    text = (score_paced_job.remote(data, rows, rewards, chunk, pace, passes, terms) if pace > 0 else
            score_job.remote(data, rows, rewards, chunk, terms))
    (local_dir(data) / "wc_scored.jsonl").write_text(text)
    sent = sum(1 for line in rows.splitlines() if line.strip())
    print(f"Saved {len(text.splitlines())} scored groups of the {sent} sent to "
          f"{local_dir(data) / 'wc_scored.jsonl'}. Next: python3 robot_safety/whitecircle/grpo_data.py build "
          f"--data {local_dir(data)}")


# ----------------------------------------------------------------------------------------------- training ---
@app.function(image=halo_image, volumes={"/mnt/halo": volume}, secrets=[hf_secret], cpu=8.0, memory=98304,
              timeout=2 * 3600)
def merge_job(adapter: str, out: str) -> list:
    if not (Path(out) / "config.json").exists():
        if _run(["python", "scripts/after_training/merge_peft_adapters.py", "--adapter_dir", adapter,
                 "--output_dir", out]) != 0:
            volume.commit()
            raise SystemExit("merge_peft_adapters.py failed")
    from huggingface_hub import snapshot_download

    base = Path(snapshot_download(BASE_MODEL, allow_patterns=TOKENIZER_FILES))
    for f in base.iterdir():  # the tokenizer and chat template, where the merge did not write them
        if f.is_file() and tokenizer_file(f.name) and not (Path(out) / f.name).exists():
            (Path(out) / f.name).write_bytes(f.read_bytes())
    volume.commit()
    return sorted(os.listdir(out))


@app.local_entrypoint()
def merge(adapter: str = MAIN, out: str = MERGED):
    files = merge_job.remote(adapter, out)
    print(f"{out}: {', '.join(files)}")


@app.function(image=halo_image, gpu=TRAIN_GPU, volumes={"/mnt/halo": volume}, secrets=[hf_secret], timeout=8 * 3600)
def train_job(run: str, data: str, method: str, rows: str, extra: list, name: str = "") -> int:
    import yaml

    for sub in ("tmp", "checkpoints", f"grpo/{data}"):
        Path("/mnt/halo", sub).mkdir(parents=True, exist_ok=True)
    rows_path = Path("/mnt/halo/grpo") / data / (name or ROWS[method])
    rows_path.write_text(rows)
    cfg = yaml.safe_load(Path(f"{ROOT}/configs/{CONFIGS[method]}").read_text())
    cfg["dataset"] = [str(rows_path)]
    config = Path("/mnt/halo/grpo") / data / f"{run}.yaml"  # the config this run used, beside its rows
    config.write_text(yaml.safe_dump(cfg, sort_keys=False))
    try:
        return _run(["python", SCRIPTS[method], str(config), f"--output_dir=/mnt/halo/checkpoints/{run}", *extra])
    finally:
        volume.commit()


@app.local_entrypoint()
def train(run: str = "", data: str = DATA, method: str = "grpo", smoke: bool = False, rows: str = ""):
    """--rows: the file of the round's folder to train on (default offline_grpo.jsonl, or preference.jsonl for dpo),
    kept under the same name on the Volume, so that a second round leaves the first round's rows in place."""
    if method not in CONFIGS:
        raise SystemExit(f"--method {method}: pick one of {', '.join(CONFIGS)}")
    run = run or ("smoke-" if smoke else "") + f"robot-safety-{method}"
    name = rows or ROWS[method]
    rc = train_job.remote(run, data, method, _local(name, data), SMOKE if smoke else [], name)
    if rc != 0:
        raise SystemExit(f"training exited with {rc}; Halo's log: modal volume get halo-runs /checkpoints/{run}/log")
    print(f"Checkpoints: modal volume ls halo-runs /checkpoints/{run}")
    print(f"Then:        modal run robot_safety/whitecircle/modal_grpo.py::check --run {run}")


@app.function(image=halo_image, volumes={"/mnt/halo": volume}, memory=32768, timeout=1800)
def fold_job(first: str, second: str, out: str) -> dict:
    sys.path.insert(0, ROOT)
    import grpo_fold

    record = grpo_fold.fold_dirs(first, second, out)
    volume.commit()
    return record


@app.function(image=halo_image, volumes={"/mnt/halo": volume}, memory=32768, timeout=3600)
def fold_all_job(run: str, first: str) -> list:
    """Fold every checkpoint of a run that has no folded copy yet. Returns the run's checkpoints, in step order."""
    sys.path.insert(0, ROOT)
    import grpo_fold

    folder = Path("/mnt/halo/checkpoints") / run
    names = sorted((p.name for p in folder.iterdir() if p.is_dir() and p.name.startswith("checkpoint-")
                    and not p.name.endswith("-folded")), key=lambda n: int(n.split("-")[1]))
    for name in names:
        if not (folder / f"{name}-folded" / "adapter_config.json").exists():
            record = grpo_fold.fold_dirs(first, str(folder / name), str(folder / f"{name}-folded"))
            print(f"{name}: folded, rank {record['rank']}, largest relative difference {record['check']:.1e}")
    volume.commit()
    return names


@app.local_entrypoint()
def check(run: str = "robot-safety-grpo", data: str = DATA, first: str = MAIN):
    """Fold every checkpoint of a run, validate each on the held-out rows (one GPU each, at the same time), and print
    grpo_data.py val's table against v4. For a --data other than v4, val also applies the conversation round's rule
    for picking a checkpoint."""
    names = fold_all_job.remote(run, first)
    if not names:
        raise SystemExit(f"/checkpoints/{run} holds no checkpoint yet")
    prompts = _local("val_prompts.jsonl", data)
    tag = run.replace("robot-safety-", "")
    jobs = [(data, prompts, f"/mnt/halo/checkpoints/{run}/{n}-folded", 1, 0.0, 0, f"val_{tag}-{n}", 128)
            for n in names]
    for (*_, name, _rank), text in zip(jobs, sample_job.starmap(jobs)):
        (local_dir(data) / f"{name}.jsonl").write_text(text)
    rc = subprocess.run([sys.executable, str(TOP / "whitecircle" / "grpo_data.py"), "val", "--data",
                         str(local_dir(data))] + ([] if data == DATA else ["--round", tag])).returncode
    if rc != 0:
        raise SystemExit(rc)


@app.local_entrypoint()
def fold(checkpoint: str, run: str = "robot-safety-grpo", first: str = MAIN):
    out = f"/mnt/halo/checkpoints/{run}/{checkpoint}-folded"
    record = fold_job.remote(first, f"/mnt/halo/checkpoints/{run}/{checkpoint}", out)
    print(f"Folded rank {record['rank']} adapter: {out}. Largest relative difference from the two adapters on "
          f"a test input: {record['check']:.2e}")
    print(f"Check it: modal run robot_safety/whitecircle/modal_grpo.py::validate --adapter {out} --name {checkpoint}")
    print(f"Test it: modal run robot_safety/evaluation/modal_eval.py --adapter {out} --max-lora-rank "
          f"{max(64, 1 << (record['rank'] - 1).bit_length())} --run {run.replace('robot-safety-', '')}-{checkpoint}")
