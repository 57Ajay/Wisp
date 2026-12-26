# Wisp-MoE-1.5B-A428M

An English educational language model trained from random weights on one NVIDIA RTX PRO 6000 Blackwell. Wisp has **1,484,948,480 unique parameters** and uses **427,983,872 per token**, counting the tied language-model head.

**Pretraining in progress.** This repository contains the architecture, data recipe, training loop, local recovery, BF16 export and tests. No pretrained weights or chat model are available here yet.

## Training results

Mean next-token cross-entropy in nats on a fixed sample of 196,608 held-out targets, with 64 rows per source. The metric excludes the router penalty. Lower is better.

| Update | Training targets | Validation loss |
|---:|---:|---:|
| 0 | 0 | 10.6101 |
| 494 | 32,374,784 | 5.0705 |
| 1,400 | 91,750,400 | 3.6754 |
| 2,285 | 149,749,760 | 3.3302 |
| 3,170 | 207,749,120 | 3.1593 |
| 4,055 | 265,748,480 | 3.0376 |

These are interim measurements on a short validation slice. Early generations repeat phrases, make factual errors and fail elementary Python prompts. Instruction following and coding accuracy remain unevaluated on standard benchmarks.

## Architecture and training

- Mixtral decoder with 16 layers, width 1,024, 16 query heads, 4 KV heads and a 1,024-token context. RoPE, RMSNorm and tied embeddings.
- Eight SwiGLU experts per layer, width 3,584. Each token selects two experts per layer. All eight retain weights and optimizer states.
- Custom 32,768-entry byte-level BPE. Append EOS between documents. Each 1,025-ID row supplies 1,024 inputs and one-position-shifted labels.
- By token count, 65% FineWeb-Edu deduplicated and 25% Cosmopedia v2 from [SmolLM Corpus](https://huggingface.co/datasets/HuggingFaceTB/smollm-corpus), plus 10% [FineMath 4+](https://huggingface.co/datasets/HuggingFaceTB/finemath). Includes synthetic text. See prepare.py for revisions, filters, deduplication and hash-based holdout. Respect upstream licenses and content rights.
- BF16 autocast, FP32 parameters and AdamW state, SDPA and eager experts. Four microbatches of 16 sequences give 65,536 targets per update. Per-layer router balancing coefficient 0.1. Clip gradient norm at 1.0.
- Seed 5718. Warm up to 0.0003 over 500 updates. The 25,000-update schedule reserves its last 15% for cosine decay. The first training window targets 6,000 updates (393,216,000 predictions).

## Hardware, time and estimated cost

The 96 GB GPU pilot peaked at 62.21 GiB reserved. Through step 4,055 the production run sustained about 32,700 targets/s including checkpoint pauses. That is about 2.26 hours of training. At the [Iowa G4 Flex-start reference rate](https://cloud.google.com/products/compute/pricing/accelerator-optimized) of $2.25/hour, estimated compute is **$5.08 through that step** or **$7.52 for the first window** at the same speed. Estimates exclude preparation, pilots, final verification, storage, network and taxes. Actual invoiced costs are unconfirmed.

## Run locally

Use Linux, Python 3.12 and uv. The lockfile uses CUDA 13 PyTorch. The tiny demo runs on CPU without downloading a dataset.

```sh
uv sync --locked --python 3.12
uv run --locked python -m unittest -v
uv run --locked train.py --tiny --steps 12
```

For a full-size experiment, start in a clean checkout with a compatible GPU and substantial disk space. Data preparation downloads source text. Train the tokenizer once and preserve its files. One shard covers 250 updates.

```sh
uv run --locked prepare.py --tokenizer
uv run --locked prepare.py --shards 1
uv run --locked train.py --steps 2
uv run --locked train.py --resume --steps 4
uv run --locked export.py --checkpoint checkpoints/wisp/step-000000004 --output exports/wisp
uv run --locked export.py --check exports/wisp
```

The local reference loop saves at the requested absolute endpoint. Each full restart takes about 17.82 GB. Keep the same source revision and environment, load only trusted snapshots and arrange independent backups before long runs. Production uses additional remote checkpointing and shutdown safeguards. The public wrapper has been tested on CPU with the tiny model. Its full GPU path still needs a separate end-to-end run.
