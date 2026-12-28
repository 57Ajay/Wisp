"""Optimizer-boundary snapshots. Only load trusted run directories."""
import json
import os
import platform
import random
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import torch
import transformers

from prepare import prefix_hash, sha256

ASSETS = ("tokenizer/tokenizer.json", "tokenizer/tokenizer_config.json",
          "tokenizer/recipe.json", "data/manifest.json")
ATTACHMENTS = (*ASSETS, "reference.json", "run.json")


def environment():
    head = subprocess.run(["git", "rev-parse", "--verify", "HEAD"],
                          capture_output=True, text=True).stdout.strip()
    return {"commit": head or "uncommitted",
            "files": {f: sha256(Path(__file__).with_name(f)) for f in
                      ("model.py", "train.py", "fast.py", "swiglu.py", "checkpoint.py",
                       "prepare.py", "uv.lock")},
            "python": platform.python_version(), "torch": str(torch.__version__),
            "cuda": torch.version.cuda, "numpy": np.__version__, "transformers": transformers.__version__}


def rng_state(cuda):
    name, keys, pos, gauss, cached = np.random.get_state()
    return {"python": random.getstate(), "numpy": (name, keys.tolist(), pos, gauss, cached),
            "torch": torch.get_rng_state(), "cuda": torch.cuda.get_rng_state() if cuda else None}


def sync_directory(path):
    fd = os.open(path, os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def verify(path):
    marker = json.loads((path / "complete.json").read_text())
    if not isinstance(marker, dict) or not isinstance(marker.get("files", {}), dict):
        raise ValueError("Invalid checkpoint marker")
    if path.name != f"step-{marker['step']:09d}":
        raise ValueError("Checkpoint directory and step disagree")
    file = path / "state.pt"
    if file.stat().st_size != marker["bytes"] or sha256(file) != marker["sha256"]:
        raise ValueError(f"Bad checkpoint: {path}")
    for name, digest in marker.get("files", {}).items():
        if name not in ATTACHMENTS or sha256(path / name) != digest:
            raise ValueError("Bad checkpoint attachment")
    return marker


def latest(root):
    for path in sorted(root.glob("step-[0-9]*"), reverse=True):
        try:
            verify(path)
        except (OSError, ValueError, KeyError, TypeError):
            continue
        return path
    raise FileNotFoundError("No verified checkpoints")


def freeze_assets(path, run, cursor):
    files = {}
    for name in (*ASSETS, "run.json"):
        dest = path / name
        dest.parent.mkdir(exist_ok=True)
        with dest.open("wb") as f:
            if name == "run.json":
                f.write(json.dumps(run, sort_keys=True).encode())
            else:
                f.write(Path(name).read_bytes())
            f.flush()
            os.fsync(f.fileno())
        files[name] = sha256(dest)
        sync_directory(dest.parent)
    manifest = json.loads((path / "data/manifest.json").read_text())
    count = cursor["shard"] + int(cursor["row"] > 0)
    if (files["tokenizer/tokenizer.json"] != run["tokenizer"]
            or prefix_hash(manifest, count) != cursor["prefix"]):
        raise ValueError("Tokenizer or manifest changed before saving")
    return files


def save_local(root, model, opt, run, step, best=float("inf"), cursor=None):
    if any(p.grad is not None for p in model.parameters()):
        raise ValueError("Save only after clearing gradients")
    root.mkdir(parents=True, exist_ok=True)
    path = root / f"step-{step:09d}"
    if path.exists():
        raise FileExistsError(path)
    weights = {k: v.cpu() for k, v in model.state_dict().items() if k != "lm_head.weight"}
    weights["lm_head.weight"] = weights["model.embed_tokens.weight"]
    optimizer = opt.state_dict()
    optimizer["state"] = {
        i: {k: v.cpu() if torch.is_tensor(v) else v for k, v in state.items()}
        for i, state in optimizer["state"].items()
    }
    state = {
        "step": step, "tokens": step * run["batch_size"] * run["context"],
        "next": cursor if cursor is not None else {"batch": step},
        "best_ce": best, "model": weights, "optimizer": optimizer,
        "schedule": {"completed": step, "planned": run["planned"], "peak": run["peak"]},
        "scaler": None, "run": run, "rng": rng_state(model.device.type == "cuda"),
        "config": json.loads(model.config.to_json_string(use_diff=False)),
        "environment": environment(),
    }
    tmp = Path(tempfile.mkdtemp(dir=root, prefix=".saving-"))
    try:
        files = freeze_assets(tmp, run, cursor) if cursor and "prefix" in cursor else {}
        file = tmp / "state.pt"
        with file.open("wb") as f:
            torch.save(state, f)
            f.flush()
            os.fsync(f.fileno())
        digest = sha256(file)
        with (tmp / "complete.json").open("w") as f:
            json.dump({"bytes": file.stat().st_size, "sha256": digest, "step": step,
                       "commit": state["environment"]["commit"], "files": files,
                       "run_id": run.get("run_id")}, f)
            f.flush()
            os.fsync(f.fileno())
        sync_directory(tmp)
        tmp.rename(path)
        sync_directory(root)
    finally:
        if tmp.exists():
            shutil.rmtree(tmp)
    verify(path)
    return path


def restore(root, model, opt, run):
    path = latest(root)
    state = torch.load(path / "state.pt", map_location="cpu", weights_only=True)
    if path.name != f"step-{state['step']:09d}":
        raise ValueError("Serialized step does not match checkpoint directory")
    if state["run"] != run or state["environment"] != environment():
        raise ValueError("Run parameters, source or environment changed")
    if state["config"] != json.loads(model.config.to_json_string(use_diff=False)):
        raise ValueError("Incompatible model configuration")
    if state["tokens"] != state["step"] * run["batch_size"] * run["context"]:
        raise ValueError("Incorrect token counter")
    if state["schedule"] != dict(completed=state["step"], planned=run["planned"], peak=run["peak"]):
        raise ValueError("Incorrect learning rate schedule")
    model.load_state_dict(state.pop("model"))
    opt.load_state_dict(state.pop("optimizer"))
    rng = state.pop("rng")
    random.setstate(rng["python"])
    name, keys, pos, gauss, cached = rng["numpy"]
    np.random.set_state((name, np.array(keys, dtype=np.uint32), pos, gauss, cached))
    torch.set_rng_state(rng["torch"])
    if rng["cuda"] is not None:
        torch.cuda.set_rng_state(rng["cuda"])
    return state
