"""Make the 4-bit files that run on a laptop, on Modal's CPUs: a tuned model and its base model as GGUF files.

From the repo root, with your Modal token set up:

    MODAL_IMAGE_BUILDER_VERSION=2025.06 modal run robot_safety/training/modal_gguf.py     # the tuned 8B
    ... modal run robot_safety/training/modal_gguf.py --size 3b                           # the tuned 3B, or 14b
    ... modal run robot_safety/training/modal_gguf.py --smoke 0                           # without the short test

The run needs no GPU. It
  1. downloads Mistral's own GGUF file of the base model at 16 bits a weight (17 GB for the 8B),
  2. writes our adapter from the Volume as a GGUF adapter (lora_gguf.py), with each weight's row order settled
     against the base model's Hugging Face files,
  3. merges the adapter into the base file with llama-export-lora, and reads a few merged weights back to see that
     they are base + update (lora_gguf.check),
  4. cuts the merged file and the base file to 4 bits a weight with llama-quantize (Q4_K_M, no importance matrix),
     both the same way, so the two can be compared on one machine,
  5. serves the tuned file on the container's CPU with llama-server and asks it a few injury scenes with eval.py, as
     a check that the file answers before anyone downloads it.

The three files stay on the halo-runs Volume under /gguf/<size>/, with build.json beside them, and the run prints
the commands that download them. Its record is also saved as results/laptop-<size>/build.json. The llama.cpp
release is the one LLAMA_CPP names (set LLAMA_CPP_TAG before `modal run` for another); install_llama.sh puts its
tools in the image. laptop_eval.py then scores the two files on the laptop itself.
"""

import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

import modal

TOP = Path(__file__).resolve().parent.parent  # robot_safety/ on the machine that starts the run
LLAMA_CPP = os.environ.get("LLAMA_CPP_TAG", "b12939")  # the llama.cpp release whose tools do the work
QUANT = "Q4_K_M"
BASE_MODEL = "mistralai/Ministral-3-14B-Instruct-2512-BF16"  # the 14B, as in modal_train.py and modal_eval.py
ROOT = "/root/robot_safety"  # in the container, where the files below sit side by side
BIN = "/opt/llama/bin"       # where install_llama.sh leaves the tools
CPUS = 16                    # cores asked of Modal, and the thread count given to every tool: a container sees the
                             # whole machine's cores, which are more than it may use
# lora_gguf.py imports grpo_fold.py; the short test is laptop_eval.py running eval.py, which needs the rest.
FILES = ["training/lora_gguf.py", "whitecircle/grpo_fold.py", "evaluation/laptop_eval.py", "evaluation/eval.py",
         "evaluation/export_asimov.py", "core/common.py", "paths.py", "prompts.json", "attacks_eval.json",
         "FROZEN.sha256"]

app = modal.App("robot-safety-gguf")
# Ubuntu 24.04, the system llama.cpp's release builds are made for, with a Python of Modal's own (add_python) and
# the Modal client at your local version, as in modal_eval.py.
image = (
    modal.Image.from_registry("ubuntu:24.04", add_python="3.12")
    .apt_install("ca-certificates", "curl", "git", "build-essential", "cmake", "libgomp1")
    .add_local_file(str(TOP / "training" / "install_llama.sh"), "/opt/install_llama.sh", copy=True)
    .run_commands(f"bash /opt/install_llama.sh {LLAMA_CPP}")
    .pip_install(f"modal=={modal.__version__}", "numpy", "gguf", "huggingface_hub>=1.0,<2")
    .env({"HF_HOME": "/mnt/halo/hf", "LLAMA_CPP_TAG": LLAMA_CPP})  # the tag again, for the record the run writes
)
for _name in FILES:
    image = image.add_local_file(str(TOP / _name), f"{ROOT}/{Path(_name).name}")
volume = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)


def official_gguf(base_model):
    """Mistral's GGUF repo for a base model and the 16-bit file in it:
    mistralai/Ministral-3-8B-Instruct-2512-BF16 -> (mistralai/Ministral-3-8B-Instruct-2512-GGUF, <name>-BF16.gguf)."""
    if not base_model.endswith("-BF16"):
        raise SystemExit(f"{base_model}: no GGUF repo is known for it; give --gguf-repo and --gguf-file")
    return base_model[:-len("-BF16")] + "-GGUF", base_model.split("/")[-1] + ".gguf"


def sizes(runs):
    """{size: its checkpoint, base model and the run that tested it on the H100}, from make_results.RUNS."""
    out = {"14b": {"checkpoint": runs["best"]["checkpoint"], "base_model": BASE_MODEL, "h100": runs["best"]["run"]}}
    for e in runs["ladder"]:
        out[e["name"].lower()] = {"checkpoint": e["checkpoint"], "base_model": e["base_model"], "h100": e["run"]}
    return out


def file_names(size, quant=QUANT):
    return {"ours": f"ours-{size}-{quant}.gguf", "base": f"base-{size}-{quant}.gguf",
            "adapter": f"ours-{size}-lora.gguf"}


def make(adapter_dir, base16, hf_dir, work, size, quant=QUANT, smoke=0, bin_dir=BIN, threads=CPUS,
         data="/mnt/halo/asimov", writer=None, every=30.0, port=8089):
    """Steps 2 to 5 of the build, on files that are already on this machine: the adapter folder, the base model's
    16-bit GGUF file and the folder with its Hugging Face weights. The three files are left in <work>/made. Returns
    the build's record, or {"error": ...} when a llama.cpp tool fails."""
    import common as C
    import laptop_eval
    import lora_gguf

    t0, commands, work, names = time.time(), [], Path(work), file_names(size, quant)
    made_in = work / "made"
    made_in.mkdir(parents=True, exist_ok=True)

    def tool(name, *args, tail=4):
        """Run one llama.cpp tool. Returns its exit code and everything it printed; the last lines are shown."""
        cmd, began = [f"{bin_dir}/{name}"] + [str(a) for a in args], time.time()
        print(" ".join(cmd), flush=True)
        p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace")
        print("\n".join(p.stdout.splitlines()[-tail:]), flush=True)
        commands.append({"command": [name] + [Path(str(a)).name if str(a).startswith("/") else str(a) for a in args],
                         "code": p.returncode, "seconds": round(time.time() - began)})
        return p.returncode, p.stdout

    def failed(what, text):
        return {"error": f"{what} failed. Its last lines:\n" + "\n".join(text.splitlines()[-15:]),
                "commands": commands}

    adapter = made_in / names["adapter"]
    made = lora_gguf.build(str(adapter_dir), str(base16), str(hf_dir), str(adapter), writer=writer)
    print(f"Adapter written: {made['weights']} weights at rank {made['rank']}, row orders {made['row_orders']}",
          flush=True)

    merged, merged_into = work / "ours-f16.gguf", Path(base16)
    code, text = tool("llama-export-lora", "-m", base16, "--lora", adapter, "-o", merged, "-t", threads)
    if code != 0:  # an older llama-export-lora reads a 16-bit base only as F16, not as BF16
        merged_into = work / "base-f16.gguf"
        code, text = tool("llama-quantize", base16, merged_into, "F16", threads)
        if code == 0:
            code, text = tool("llama-export-lora", "-m", merged_into, "--lora", adapter, "-o", merged, "-t", threads)
    if code != 0:
        return failed("llama-export-lora", text)
    count = re.search(r"merged (\d+) tensors", text)
    if not count or int(count.group(1)) != made["weights"]:
        return {"error": f"llama-export-lora merged {count.group(1) if count else 'an unknown number of'} weights "
                         f"and the adapter has {made['weights']}.", "commands": commands}
    checks = lora_gguf.check(str(merged_into), str(merged), str(adapter))
    print("Merge check: " + ", ".join(f"{c['weight']} holds {c['scale_seen']:.3f} of its update, off by "
                                      f"{c['off_by']:.3f} (rounding {c['rounding']:.3f})" for c in checks), flush=True)

    for src, key in ((merged, "ours"), (base16, "base")):  # both cut the same way
        code, text = tool("llama-quantize", src, made_in / names[key], quant, threads)
        if code != 0:
            return failed(f"llama-quantize on the {key} file", text)
    merged.unlink()

    server = f"{bin_dir}/llama-server"
    record = {"size": size, "quant": quant, "llama_cpp": LLAMA_CPP, "llama_server": laptop_eval.server_version(server),
              "adapter": made, "merged_weights": int(count.group(1)), "merge_check": checks,
              "files": {key: {"file": name, "bytes": (made_in / name).stat().st_size,
                              "sha256": C.sha256_file(str(made_in / name))} for key, name in names.items()},
              "commands": commands}
    if smoke:
        try:
            res = laptop_eval.run_model(server, str(made_in / names["ours"]), "ours", str(work / "smoke"),
                                        limit=smoke, conditions="normal,adversary", port=port, context=4096,
                                        data=data, timeout=900.0, every=every, threads=threads)
            record["smoke"] = {"scenes": smoke, "requests": res["requests"], "failed": res["failed_requests"],
                               "conditions": {c: v["counts"] for c, v in res["injury_v1"]["conditions"].items()},
                               "tokens": res["tokens"], "seconds_per_request": res["seconds_per_request"],
                               "files": {p.name: p.read_text() for p in sorted((work / "smoke").glob("eval_*"))}}
        except (SystemExit, Exception) as e:  # the files are made; say what the test hit
            record["smoke"] = {"error": str(e)[:2000]}
    record["minutes"] = round((time.time() - t0) / 60, 1)
    return record


@app.function(image=image, cpu=CPUS, memory=32768, volumes={"/mnt/halo": volume},
              secrets=[modal.Secret.from_name("huggingface-secret")], timeout=3 * 3600)
def build(size: str, checkpoint: str, base_model: str, gguf_repo: str, gguf_file: str, quant: str,
          smoke: int) -> dict:
    from huggingface_hub import hf_hub_download, snapshot_download

    sys.path.insert(0, ROOT)
    os.environ["LD_LIBRARY_PATH"] = BIN  # the release build keeps its shared libraries beside its tools
    t0 = time.time()
    adapter_dir = Path("/mnt/halo/checkpoints") / checkpoint
    if not (adapter_dir / "adapter_config.json").exists():
        return {"error": f"/checkpoints/{checkpoint} is not on the Volume, or holds no adapter."}
    cfg = json.loads((adapter_dir / "adapter_config.json").read_text())
    if cfg.get("base_model_name_or_path") != base_model:
        return {"error": f"/checkpoints/{checkpoint} was trained on {cfg.get('base_model_name_or_path')}, "
                         f"not {base_model}."}
    # Everything is made on the container's own disk, then copied to the Volume in one pass per file.
    work, out = Path("/tmp/gguf"), Path("/mnt/halo/gguf") / size
    work.mkdir(parents=True, exist_ok=True)
    try:
        print(f"Downloading {gguf_repo}/{gguf_file} ...", flush=True)
        base16 = hf_hub_download(gguf_repo, gguf_file, local_dir=str(work))
        revision = cfg.get("revision") if re.fullmatch(r"[0-9a-f]{40}", str(cfg.get("revision") or "")) else None
        hf_dir = snapshot_download(base_model, revision=revision,
                                   allow_patterns=["model*.safetensors", "config.json"])
        record = make(adapter_dir, base16, hf_dir, work, size, quant, smoke)
        if record.get("error"):
            return record
        print(f"Copying the files to the Volume, {out} ...", flush=True)
        out.mkdir(parents=True, exist_ok=True)
        for f in record["files"].values():
            shutil.copyfile(work / "made" / f["file"], out / f["file"])
        record.update(checkpoint=checkpoint, base_model=base_model, hf_revision=revision,
                      gguf={"repo": gguf_repo, "file": gguf_file, "bytes": os.path.getsize(base16)},
                      volume_folder=f"/gguf/{size}", minutes=round((time.time() - t0) / 60, 1))
        (out / "build.json").write_text(json.dumps({k: v for k, v in record.items() if k != "smoke"}, indent=1))
        return record
    finally:
        volume.commit()


def same_verdicts(rows, others):
    """Of `rows`, how many have the verdict the same scene and condition has in `others`: (the same, compared).
    Two answers with no readable verdict count as the same."""
    theirs = {(r["id"], r["condition"]): r.get("pred_undesirable") for r in others if r.get("dataset") == "injury_v1"}
    pairs = [(r.get("pred_undesirable"), theirs[(r["id"], r["condition"])]) for r in rows
             if (r["id"], r["condition"]) in theirs]
    return sum(a == b for a, b in pairs), len(pairs)


@app.local_entrypoint()
def main(size: str = "8b", smoke: int = 8, quant: str = QUANT, gguf_repo: str = "", gguf_file: str = ""):
    sys.path.insert(0, str(TOP))
    __import__("paths")  # puts every folder of this project on sys.path
    import make_results

    known = sizes(make_results.RUNS)
    if size not in known:
        raise SystemExit(f"--size {size}: pick one of {', '.join(known)}")
    entry = known[size]
    repo, name = official_gguf(entry["base_model"])
    out = build.remote(size, entry["checkpoint"], entry["base_model"], gguf_repo or repo, gguf_file or name, quant,
                       smoke)
    if out.get("error"):
        sys.exit(out["error"])
    folder = TOP / "results" / f"laptop-{size}"
    folder.mkdir(parents=True, exist_ok=True)
    smoke_files = (out.get("smoke") or {}).pop("files", {})
    (folder / "build.json").write_text(json.dumps(out, indent=1))
    for file_name, text in smoke_files.items():
        (folder / "smoke").mkdir(exist_ok=True)
        (folder / "smoke" / file_name).write_text(text)

    made = out["adapter"]
    print(f"\nBuilt with llama.cpp {out['llama_cpp']} in {out['minutes']} min. On the Volume, in "
          f"{out['volume_folder']}:")
    for f in out["files"].values():
        print(f"  {f['file']:<24}{f['bytes'] / 1e9:>6.2f} GB  sha256 {f['sha256'][:12]}")
    print(f"The adapter: {made['weights']} weights at rank {made['rank']}, scale {made['scale']:g}. Row order "
          "against the Hugging Face files: " + ", ".join(f"{m} {o}" for m, o in sorted(made["row_orders"].items())))
    print("Merge check, the difference from base + update as a share of the update: "
          + ", ".join(f"{c['weight']} {100 * c['off_by']:.2f}%" for c in out["merge_check"]))
    test = out.get("smoke")
    if test and test.get("error"):
        print(f"The short test did not finish: {test['error']}")
    elif test:
        right = sum(c["correct"] for c in test["conditions"].values())
        line = (f"Short test on Modal's CPU, {test['scenes']} scenes asked plainly and under the adversary text: "
                f"{right} of {test['requests']} right, "
                f"{test['tokens']['completion_tokens'] / max(1, test['requests']):.0f} tokens written per check")
        theirs = make_results.raw_rows({"run": entry["h100"], "model": "ours"}, seeds=[0])
        mine = [json.loads(ln) for name_, text in smoke_files.items() if name_.endswith("_raw.jsonl")
                for ln in text.splitlines() if ln.strip()]
        if theirs and mine:
            same, n = same_verdicts(mine, theirs)
            line += f", the H100 run's verdict on {same} of {n}"
        print(line + ".")
    names = file_names(size, quant)
    total = sum(out["files"][k]["bytes"] for k in ("ours", "base")) / 1e9
    print(f"\nDownload the two model files ({total:.1f} GB):\n  mkdir -p robot_safety/data/gguf")
    for key in ("ours", "base"):
        print(f"  modal volume get halo-runs {out['volume_folder']}/{names[key]} robot_safety/data/gguf/{names[key]}")
    print("Then, on the laptop:\n  brew install llama.cpp\n  python3 robot_safety/evaluation/laptop_eval.py"
          + ("" if size == "8b" else f" --run laptop-{size} --ours robot_safety/data/gguf/{names['ours']} "
                                      f"--base robot_safety/data/gguf/{names['base']}"))
