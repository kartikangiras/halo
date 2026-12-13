"""Push one trained adapter from the halo-runs Volume to a private model repo on the Hub, with a model card.

From the repo root, with HF_TOKEN loaded (`set -a; source .env; set +a`):

    modal run robot_safety/training/modal_push.py                  # the checkpoint make_results.py names as the best
    modal run robot_safety/training/modal_push.py --checkpoint robot-safety-v4/checkpoint-912 --repo <user>/<name>
    modal run robot_safety/training/modal_push.py --checkpoint robot-safety-grpo-conv-wc/checkpoint-70-folded \\
        --repo kartikangiras/ministral3-14b-robot-safety-conversations-lora    # the second adapter, with its own card

The upload runs on Modal, next to the Volume, so nothing is downloaded to this machine. It sends the adapter and
its config, the tokenizer and chat-template files and the training log, and leaves the rest of the checkpoint
behind (adapter_card.pick). The repo is created private, and a public repo is refused unless --allow-public says
so. The model card's numbers come from the result files, through make_results.py.

The run also prints what the training log says about the loss, and saves it with the list of uploaded files as
results/<run>/push.json. HF_TOKEN goes to the container as a secret for this run only. Run with
MODAL_IMAGE_BUILDER_VERSION=2025.06, as for the other Modal scripts.
"""

import json
import os
import sys
from pathlib import Path

import modal

TOP = Path(__file__).resolve().parent.parent  # robot_safety/ on the machine that starts the run
REPO = "kartikangiras/ministral3-14b-robot-safety-lora"
ROOT = "/root/robot_safety"  # in the container, where the files below sit side by side
# adapter_card.py chooses the files and reads the log; it imports make_results.py, which imports ablate.py and
# common.py. paths.py is what each of them but ablate.py imports first.
FILES = ["training/adapter_card.py", "evaluation/make_results.py", "training/ablate.py", "core/common.py", "paths.py"]

app = modal.App("robot-safety-push")
image = modal.Image.debian_slim(python_version="3.12").pip_install("huggingface_hub>=1.0,<2")
for _name in FILES:
    image = image.add_local_file(str(TOP / _name), f"{ROOT}/{Path(_name).name}")
volume = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)


def _token():
    """HF_TOKEN from this shell, sent to the container as a secret. In the container this is an empty secret."""
    if modal.is_local() and not os.environ.get("HF_TOKEN"):
        raise SystemExit("HF_TOKEN is not set. From the repo root run `set -a; source .env; set +a`, then try again.")
    return modal.Secret.from_local_environ(["HF_TOKEN"])


@app.function(image=image, volumes={"/mnt/halo": volume}, secrets=[_token()], timeout=3600)
def push(checkpoint: str, repo: str, card: str, allow_public: bool) -> dict:
    import shutil
    import tempfile

    from huggingface_hub import HfApi

    sys.path.insert(0, ROOT)
    import adapter_card

    src = Path("/mnt/halo/checkpoints") / checkpoint
    if not src.is_dir():
        runs = sorted(p.name for p in Path("/mnt/halo/checkpoints").iterdir()) if Path("/mnt/halo/checkpoints").is_dir() else []
        return {"error": f"/checkpoints/{checkpoint} is not on the Volume.", "found": runs}
    paths = [str(p.relative_to(src)) for p in src.rglob("*") if p.is_file()]
    keep, left = adapter_card.pick(paths)
    why = adapter_card.missing(keep)
    if why:
        return {"error": f"/checkpoints/{checkpoint} can't be served: {why}.", "found": sorted(paths)[:60]}
    state = json.loads((src / "trainer_state.json").read_text()) if (src / "trainer_state.json").exists() else None
    base = json.loads((src / "adapter_config.json").read_text()).get("base_model_name_or_path")

    api = HfApi(token=os.environ["HF_TOKEN"])
    api.create_repo(repo, repo_type="model", private=True, exist_ok=True)
    if not api.repo_info(repo, repo_type="model").private and not allow_public:
        return {"error": f"{repo} is public, so pushing would publish the adapter. Make it private on the Hub "
                         "first, or pass --allow-public when it is time to publish."}
    with tempfile.TemporaryDirectory() as tmp:
        for name in keep:
            shutil.copy(src / name, Path(tmp) / name)
        (Path(tmp) / "README.md").write_text(card)
        api.upload_folder(folder_path=tmp, repo_id=repo, repo_type="model",
                          commit_message=f"Adapter from {checkpoint}, with its model card")
    info = api.repo_info(repo, repo_type="model")
    return {"repo": repo, "private": bool(info.private), "revision": info.sha, "base_model": base,
            "files": {name: (src / name).stat().st_size for name in keep}, "left_out": left,
            "on_the_hub": sorted(api.list_repo_files(repo, repo_type="model")),
            "loss": adapter_card.loss_summary(state)}


@app.local_entrypoint()
def main(checkpoint: str = "", repo: str = REPO, allow_public: bool = False):
    sys.path.insert(0, str(TOP))
    __import__("paths")  # puts every folder of this project on sys.path
    import adapter_card
    import make_results

    best = make_results.RUNS["best"]
    checkpoint = (checkpoint or best["checkpoint"]).strip("/")
    card = adapter_card.card(checkpoint, repo)
    out = push.remote(checkpoint, repo, card, allow_public)
    if out.get("error"):
        found = ("\nFound there: " + ", ".join(out["found"])) if out.get("found") else ""
        sys.exit(out["error"] + found)

    step = int(checkpoint.rsplit("-", 1)[-1]) if checkpoint.rsplit("-", 1)[-1].isdigit() else 0
    size = sum(out["files"].values()) / 1e6
    print(f"\nPushed {len(out['files'])} files ({size:,.0f} MB) and the model card to "
          f"https://huggingface.co/{repo} ({'private' if out['private'] else 'PUBLIC'}), revision {out['revision'][:8]}")
    for name, n in out["files"].items():
        print(f"  {name}  {n / 1e6:,.1f} MB")
    if out["left_out"]:
        print("Left on the Volume: " + ", ".join(out["left_out"]))
    if out["base_model"] != adapter_card.BASE_MODEL:
        print(f"WARNING: the adapter's config names {out['base_model']} as its base model, not {adapter_card.BASE_MODEL}.")
    for line in adapter_card.loss_lines(out["loss"], step):
        print(line)
    conv = make_results.RUNS["grpo_conv"]
    if checkpoint in (best["checkpoint"], conv.get("checkpoint")):
        folder = TOP / "results" / (best if checkpoint == best["checkpoint"] else conv)["run"]
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "push.json").write_text(json.dumps(dict(out, checkpoint=checkpoint), indent=1))
        print(f"Saved {folder / 'push.json'}")
