"""A single optimizer update is the unit of progress, logging and recovery."""
import argparse
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from model import build_model, parameter_counts
from prepare import DATA, SOURCES, load_tokenizer, prefix_hash, sha256

PILOT_STEPS = 22
PILOT_SCHEDULE = 25_000  # Use a 500-update warmup even for a short timing run.


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def learning_rate(step, total, peak=3e-4):
    """One-based update number. The final update uses 10% of peak."""
    if not 1 <= step <= total:
        raise ValueError("Update falls outside the planned schedule")
    # The longer production schedule retained the original 500 warmup updates.
    warmup = min(500, math.ceil(0.02 * total))
    decay = max(1, math.ceil(0.15 * total))
    if step <= warmup:
        return peak * step / warmup
    progress = max(0, step - (total - decay)) / decay
    return peak * (0.1 + 0.45 * (1 + math.cos(math.pi * progress)))


def optimizer_for(model):
    params = list(model.parameters())
    groups = [
        {"params": [p for p in params if p.ndim > 1], "weight_decay": 0.1},
        {"params": [p for p in params if p.ndim == 1], "weight_decay": 0.0},
    ]
    return torch.optim.AdamW(groups, lr=3e-4, betas=(0.9, 0.95), eps=1e-8,
                             fused=params[0].is_cuda)


def split_targets(batch):
    return batch[:, :-1], batch[:, 1:]


def layer_balance(router_logits, top_k):
    # Each layer has its own experts. Pooling layers can hide opposite imbalances.
    probs = torch.stack(router_logits).float().softmax(dim=-1)
    experts = probs.shape[-1]
    with torch.no_grad():
        ids = probs.topk(top_k, dim=-1).indices
        shares = F.one_hot(ids, experts).float().mean(dim=(1, 2))
    aux = experts * top_k * (shares * probs.mean(dim=1)).sum(dim=-1).mean()
    return aux, shares


def forward_loss(model, batch):
    inputs, targets = split_targets(batch)
    # Calling the decoder directly skips the LM wrapper's unused pooled router loss.
    out = model.model(inputs, output_router_logits=True)
    logits = model.lm_head(out.last_hidden_state)
    ce = F.cross_entropy(logits.flatten(0, 1), targets.reshape(-1))
    aux, shares = layer_balance(out.router_logits, model.config.num_experts_per_tok)
    if not aux.requires_grad:
        raise ValueError("Differentiable load balancing loss is required")
    loss = ce + model.config.router_aux_loss_coef * aux
    return loss, ce.detach(), aux.detach(), shares


def update(model, opt, batch, microbatch, lr):
    """One equal-length packed batch. Weight a short last microbatch by its size."""
    model.train()
    for group in opt.param_groups:
        group["lr"] = lr
    ce = aux = shares = 0
    for chunk in batch.split(microbatch):
        fraction = len(chunk) / len(batch)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=batch.is_cuda):
            loss, pure_ce, router, load = forward_loss(model, chunk)
        (loss * fraction).backward()
        ce = ce + pure_ce * fraction
        aux = aux + router * fraction
        shares = shares + load * fraction
        del loss
    grad = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
    if not torch.isfinite(ce + aux):
        raise FloatingPointError("Nonfinite loss, optimizer not advanced")
    opt.step()
    opt.zero_grad(set_to_none=True)
    return {"ce": ce.item(), "aux": aux.item(), "lr": lr, "grad_norm": grad.item(),
            "shares": shares.tolist(), "targets": batch.shape[0] * (batch.shape[1] - 1)}


@torch.no_grad()
def evaluate(model, batches):
    model.eval()
    total, count = 0., 0
    for batch in batches:
        x, y = split_targets(batch)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=batch.is_cuda):
            logits = model(x, output_router_logits=False).logits
            total += F.cross_entropy(logits.flatten(0, 1), y.reshape(-1), reduction="sum").item()
        count += y.numel()
    return total / count


def tiny_batch():
    start = torch.randint(8, (4, 1))
    return (start + torch.arange(17)) % 8 + 8


def tiny(steps, *, seed=57, planned=12, save=None, resume=None, verbose=False, fast=False):
    torch.set_num_threads(1)
    seed_all(seed)
    model = build_model(tiny=True, fast=fast)
    opt = optimizer_for(model)
    run = {"seed": seed, "planned": planned, "fast": fast, "peak": 0.01, "microbatch": 2,
           "batch_size": 4, "context": 16, "tokenizer": "synthetic", "data": "cycle8-v1"}
    start = 0
    if resume:
        from checkpoint import restore
        start = restore(resume, model, opt, run)["step"]
    history = []
    for step in range(start + 1, steps + 1):
        batch = tiny_batch()
        lr = learning_rate(step, planned, run["peak"])
        metrics = update(model, opt, batch, run["microbatch"], lr)
        metrics.update(step=step, ids=batch[:, 0].tolist(), tokens=step * metrics["targets"])
        history.append(metrics)
        if verbose:
            print(f"step {step:2} tokens {metrics['tokens']:3} CE {metrics['ce']:.4f} "
                  f"aux {metrics['aux']:.4f} lr {lr:.6f} grad {metrics['grad_norm']:.4f}")
    if save:
        from checkpoint import save_local
        if not history:
            raise ValueError("No new updates to save")
        save_local(save, model, opt, run, steps)
    return model, opt, history


def open_shard(entry, directory=DATA):
    path = directory / entry["file"]
    if (path.stat().st_size != entry["bytes"] or entry["bytes"] != entry["blocks"] * 1025 * 2
            or sha256(path) != entry["sha256"]):
        raise ValueError(f"Bad data shard: {path}")
    return np.memmap(path, mode="r", dtype="<u2").reshape(-1, 1025)


def data_cursor(manifest, completed, batch_size):
    blocks = manifest["train"][0]["blocks"]
    if blocks <= 0 or blocks % batch_size or completed < 0:
        raise ValueError("Shards must contain whole updates")
    shard, row = divmod(completed * batch_size, blocks)
    count = shard + int(row > 0)
    if any(entry["blocks"] != blocks for entry in manifest["train"][:count]):
        raise ValueError("Changed shard length")
    return dict(shard=shard, row=row, prefix=prefix_hash(manifest, count))


def packed_batches(manifest, completed, batch_size, cursor, directory=DATA):
    """Advance one shard at a time. The caller saves the cursor after opt.step()."""
    if cursor != data_cursor(manifest, completed, batch_size):
        raise ValueError("Checkpoint cursor or consumed manifest changed")
    index, start = cursor["shard"], cursor["row"]
    blocks = manifest["train"][0]["blocks"]
    while True:
        current = json.loads((directory / "manifest.json").read_text())
        known = len(manifest["train"])
        if prefix_hash(current, known) != prefix_hash(manifest, known):
            raise ValueError("Changed manifest prefix")
        manifest = current
        if index == len(manifest["train"]):
            return
        entry = manifest["train"][index]
        if entry["blocks"] != blocks or entry["file"] != f"train-{index:05d}.bin":
            raise ValueError("Unexpected training shard")
        data = open_shard(entry, directory)
        digest = prefix_hash(manifest, index + 1)
        for row in range(start, blocks, batch_size):
            end = row + batch_size
            next_cursor = dict(shard=index + int(end == blocks), row=end % blocks, prefix=digest)
            yield data[row:end], next_cursor
        index += 1
        start = 0


def memory():
    free, total = torch.cuda.mem_get_info()
    return dict(peak_allocated=torch.cuda.max_memory_allocated(),
                peak_reserved=torch.cuda.max_memory_reserved(), free=free, total=total)


def router_health(shares, streak):
    loads = np.asarray(shares)
    if (loads.ndim != 2 or not np.isfinite(loads).all() or (loads < 0).any()
            or not np.allclose(loads.sum(axis=1), 1)):
        raise ValueError("Invalid per-layer routing shares")
    worst_pair = np.sort(loads, axis=1)[:, -2:].sum(axis=1).max()
    dead = (loads == 0).sum(axis=1)
    unhealthy = worst_pair > 0.95 or dead.max() * 2 >= loads.shape[1]
    return dict(worst_pair=float(worst_pair), dead_slots=int(dead.sum()),
                unhealthy_steps=streak + 1 if unhealthy else 0)


def train_step(model, opt, run, rows, step):
    start = time.perf_counter()
    if rows.shape != (run["batch_size"], run["context"] + 1):
        raise ValueError("Incomplete training batch")
    batch = torch.from_numpy(rows.astype(np.int64)).to(model.device)
    wait = time.perf_counter() - start
    lr = learning_rate(step, run["planned"], run["peak"])
    result = update(model, opt, batch, run["microbatch"], lr)
    if batch.is_cuda:
        torch.cuda.synchronize()
        result.update(memory())
    elapsed = time.perf_counter() - start
    result.update(step=step, first_row=(step - 1) * run["batch_size"], tokens=step * result["targets"],
                  optimizer_step=int(next(iter(opt.state.values()))["step"].item()),
                  seconds=elapsed, data_wait=wait, tokens_per_s=result["targets"]/elapsed)
    if result["optimizer_step"] != step:
        raise ValueError("Optimizer step mismatch")
    return result


def validation(model, valid, microbatch, limit=None):
    losses = {}
    counts = {}
    for source, data in valid.items():
        rows = data[:limit]
        batches = (torch.from_numpy(rows[i:i+microbatch].astype(np.int64)).to(model.device)
                   for i in range(0, len(rows), microbatch))
        losses[source] = evaluate(model, batches)
        counts[source] = len(rows) * (rows.shape[1] - 1)
    tokens = sum(counts.values())
    ce = sum(losses[s]*counts[s] for s in losses) / tokens
    if not math.isfinite(ce):
        raise FloatingPointError("Nonfinite validation loss")
    return dict(ce=ce, perplexity=math.exp(ce), by_source=losses, targets=tokens)


def main():
    from checkpoint import restore, save_local
    parser = argparse.ArgumentParser(description="Wisp local reference trainer")
    parser.add_argument("--tiny", action="store_true")
    parser.add_argument("--steps", type=int, required=True, help="Absolute stop update")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--fast", action="store_true",
                        help="Group expert inputs, use native RMSNorm and fuse CUDA BF16 SwiGLU")
    parser.add_argument("--planned", type=int, help="Fixed LR schedule length (default 25000)")
    parser.add_argument("--full-validation", action="store_true",
                        help="Evaluate every held-out row at the endpoint instead of 64 per source")
    args = parser.parse_args()
    if args.tiny:
        if args.resume or args.full_validation or args.planned is not None or not 1 <= args.steps <= 12:
            parser.error("Use --tiny --steps 1..12 with optional --fast")
        tiny(args.steps, verbose=True, fast=args.fast)
        return
    planned = args.planned if args.planned is not None else PILOT_SCHEDULE
    if not 1 <= args.steps <= planned:
        parser.error("Require 1 <= steps <= planned")
    root = Path("checkpoints/wisp")
    if root.exists() != args.resume:
        parser.error("Use --resume only with an existing checkpoint directory")
    tok, digest = load_tokenizer()
    manifest = json.loads((DATA / "manifest.json").read_text())
    if manifest["tokenizer"] != digest or manifest["sources"] != json.loads(json.dumps(SOURCES)):
        raise ValueError("Unexpected data or tokenizer")
    run = dict(run_id="wisp", seed=5718, planned=planned, fast=args.fast, peak=3e-4, batch_size=64,
               context=1024, microbatch=16, experts="eager", router_aux_loss_coef=0.1,
               tokenizer=digest, data=prefix_hash(manifest, 0))
    seed_all(run["seed"])
    model = build_model(tokenizer=tok, experts="eager", fast=args.fast).cuda()
    model.config.router_aux_loss_coef = run["router_aux_loss_coef"]
    opt = optimizer_for(model)
    state = restore(root, model, opt, run) if args.resume else None
    step = state["step"] if state else 0
    cursor = state["next"] if state else data_cursor(manifest, 0, 64)
    if not step < args.steps <= min(run["planned"], len(manifest["train"]) * 250):
        parser.error("Check step limit and prepared shards")
    valid = {s: open_shard(manifest["validation"][s]) for s in SOURCES}
    streak = 0
    for rows, cursor in packed_batches(manifest, step, 64, cursor):
        step += 1
        metrics = train_step(model, opt, run, rows, step)
        health = router_health(metrics["shares"], streak)
        streak = health["unhealthy_steps"]
        print(f"step {step} tokens {metrics['tokens']} CE {metrics['ce']:.4f} "
              f"LR {metrics['lr']:.6g} tokens/s {metrics['tokens_per_s']:.0f} "
              f"peak reserved {metrics['peak_reserved']/2**30:.2f} GiB", health, flush=True)
        if streak >= 5 or (step == args.steps and streak):
            raise RuntimeError("Unhealthy routing")
        if step == args.steps:
            limit = None if args.full_validation else 64
            print(validation(model, valid, run["microbatch"], limit))
            print(save_local(root, model, opt, run, step, cursor=cursor))
            return
    raise RuntimeError("No further data")


if __name__ == "__main__":
    main()
