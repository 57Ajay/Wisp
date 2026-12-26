"""Export a trusted restart snapshot to a new, private inference directory."""
import argparse
import json
import subprocess
import sys
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, MixtralConfig, MixtralForCausalLM

from checkpoint import verify
from prepare import load_tokenizer, sha256, write_json


@torch.inference_mode()
def reference(model, tok):
    x = tok("Water turns into vapor", return_tensors="pt")["input_ids"]
    y = model(x)
    if y.router_logits is not None:
        raise ValueError("Router output enabled during inference")
    result = model.generate(input_ids=x, attention_mask=torch.ones_like(x),
                            do_sample=False, max_new_tokens=6)
    return {"ids": x.tolist(), "logits": y.logits[0, -1].float().tolist(), "generated": result.tolist()}


def check_export(directory):
    tok = AutoTokenizer.from_pretrained(directory, local_files_only=True, trust_remote_code=False)
    model = AutoModelForCausalLM.from_pretrained(
        directory, local_files_only=True, trust_remote_code=False, dtype=torch.bfloat16,
        experts_implementation="eager", attn_implementation="sdpa",
    ).eval()
    expected = json.loads((directory / "reference.json").read_text())
    actual = reference(model, tok)
    if not model.config.use_cache or model.lm_head.weight is not model.model.embed_tokens.weight:
        raise ValueError("Reload lost inference defaults or tied weights")
    if any(expected[key] != actual[key] for key in ("ids", "generated")):
        raise ValueError("Greedy generation or tokenizer mismatch")
    torch.testing.assert_close(torch.tensor(expected["logits"]), torch.tensor(actual["logits"]),
                               rtol=1e-3, atol=1e-3)
    print("Offline BF16 reload, last-position logits and greedy generation OK")


def save_export(model, tok, directory):
    directory.mkdir(mode=0o700, parents=True, exist_ok=False)
    model.eval()
    # A fresh Mixtral rebuilds the nonpersistent RoPE frequencies in FP32.
    for module in (model.model.embed_tokens, model.model.layers, model.model.norm, model.lm_head):
        module.bfloat16()
    model.config.output_router_logits = False
    model.config.use_cache = model.generation_config.use_cache = True
    write_json(directory / "reference.json", reference(model, tok))
    model.save_pretrained(directory)
    tok.save_pretrained(directory)
    if not list(directory.glob("*.safetensors")):
        raise ValueError("Missing safetensors")
    subprocess.run([sys.executable, __file__, "--check", str(directory)], check=True)
    write_json(directory / "checksums.json", {p.name: sha256(p) for p in directory.iterdir()
                                               if p.is_file()})


def export(checkpoint, directory):
    marker = verify(checkpoint)
    state = torch.load(checkpoint / "state.pt", map_location="cpu", weights_only=True, mmap=True)
    tok, digest = load_tokenizer()
    if state["run"]["tokenizer"] != digest:
        raise ValueError("Incompatible tokenizer")
    config = MixtralConfig.from_dict(state["config"], attn_implementation="sdpa",
                                     experts_implementation="eager")
    model = MixtralForCausalLM(config)
    model.load_state_dict(state["model"])
    save_export(model, tok, directory)
    write_json(directory / "recovery.json", {"step": marker["step"], "checkpoint": marker["sha256"],
                                             "tokens": state["tokens"], "tokenizer": digest})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", type=Path)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.check:
        check_export(args.check)
    elif args.checkpoint and args.output:
        export(args.checkpoint, args.output)
    else:
        parser.error("Pass --checkpoint STEP_DIR --output NEW_DIR or --check DIR")
