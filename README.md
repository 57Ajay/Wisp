# Wisp-MoE-1.5B-A428M

An English educational language model trained from random weights on one NVIDIA RTX PRO 6000 Blackwell. Wisp has **1,484,948,480 unique parameters** and uses **427,983,872 per token**, counting the tied language-model head.

**Pretraining paused at 4,688,117,760 tokens.** Wisp is a base model for text completion. The weights remain private. This repository includes the training loop, local recovery, BF16 export, generation and evaluation code. The tiny CPU example runs from scratch.

## Training results

All four checkpoints were evaluated on the same 3,001,344 held-out tokens, split equally across FineWeb-Edu, Cosmopedia and FineMath. Loss is mean next-token cross-entropy in nats, excluding the router penalty. Lower is better for both metrics.

| Update | Training tokens | Validation loss | Perplexity |
|---:|---:|---:|---:|
| 6,000 | 393,216,000 | 2.9245 | 18.63 |
| 14,500 | 950,272,000 | 2.6647 | 14.36 |
| 50,000 | 3,276,800,000 | 2.4474 | 11.56 |
| 71,535 | 4,688,117,760 | 2.2861 | 9.84 |

At update 71,535, loss was 2.9974 on FineWeb-Edu, 1.7989 on Cosmopedia and 2.0621 on FineMath. On a separate 87,040-token Python holdout, loss fell from 2.0495 at update 50,000 to 1.9775 at update 71,535.

On [100 short Python prompts](python_eval.py), **95 expressions parsed and 38 matched the reference syntax tree** at update 71,535. Both the original checkpoint and the BF16 export scored 38/100 when loaded in FP32 on CPU. Earlier checks using GPU BF16 autocast gave 4 matches at update 14,500 and 15 at update 50,000. Precision can affect greedy decoding. The prompts cover just 20 tasks with five variable names each. We did not execute the generated code. Wisp still repeats text and makes factual, arithmetic and coding errors.

## Architecture and training

- Mixtral decoder with 16 layers, width 1,024, 16 query heads, 4 KV heads and a 1,024-token context. RoPE, RMSNorm and tied embeddings.
- Eight SwiGLU experts per layer, width 3,584. Each token selects two experts per layer. All eight retain weights and optimizer states.
- Custom 32,768-entry byte-level BPE. Append EOS between documents. Each 1,025-ID row supplies 1,024 inputs and one-position-shifted labels.
- The initial mix by token count was 65% FineWeb-Edu deduplicated and 25% Cosmopedia v2 from [SmolLM Corpus](https://huggingface.co/datasets/HuggingFaceTB/smollm-corpus), plus 10% [FineMath 4+](https://huggingface.co/datasets/HuggingFaceTB/finemath). Includes synthetic text. See `prepare.py` for revisions, filters, deduplication and hash-based holdout. Respect upstream licenses and content rights.
- BF16 autocast, FP32 parameters and AdamW state, SDPA and top-2 routing. Four microbatches of 16 sequences give 65,536 targets per update. Per-layer router balancing coefficient 0.1. Clip gradient norm at 1.0.
- Seed 5718. The learning rate warms up to 0.0003 over 500 updates. It stays there until cosine decay reduces it to 0.00003 over the final 15% of the schedule.

After update 6,000, Python replaced part of FineWeb-Edu. The target share per full shard was 20% for 250 updates, 5% through update 14,500, 1.75% through update 52,500 and 0.90% after that. At update 14,500 we extended the schedule from 25,000 to 76,294 updates while preserving the learning rate and optimizer state. Training paused partway through cosine decay at a learning rate of 0.00012971. The public data preparation script builds the initial three-source mix. The later Python training sets and model weights are outside this repository.

## How the training loop works

1. **Predict the next token.** [train.py](train.py) splits each row into overlapping inputs and targets. For example, `[11, 25, 48, 17]` gives inputs `[11, 25, 48]` and targets `[25, 48, 17]`. We call the decoder and tied output head directly, then add the per-layer router penalty once.
2. **Route each token twice.** The default uses Mixtral's eager experts. With `--fast`, [fast.py](fast.py) groups the 32,768 assignments in a 16 × 1,024 microbatch by expert, runs each group, then adds the weighted outputs back at the original token positions. If two experts return 4 and 12 with weights 0.625 and 0.375, the result is 7. The sorting changes where the work happens while preserving the router's choices.
3. **Compute the expert activation.** Each expert projects a 1,024-wide vector into two 3,584-wide vectors. [swiglu.py](swiglu.py) computes `SiLU(gate) * up` in one Triton kernel on CUDA BF16. Its backward kernel recomputes the sigmoid from the saved projections. The CPU path uses PyTorch. The fast path also uses PyTorch RMSNorm in the decoder layers.
4. **Update and resume.** Each of four equal microbatches contributes a quarter of the gradient. The loop clips once, steps AdamW and clears gradients. [checkpoint.py](checkpoint.py) saves the model, optimizer, schedule, random states and next data position. The loader checks the source revision, training settings and consumed data prefix.

## Hardware, time and estimated cost

On one 96 GB RTX PRO 6000 Blackwell, sustained throughput rose from about 32,300 tokens/s during updates 6,251–14,500 to **59,010 tokens/s** during updates 14,501–50,000, including validation and checkpoint pauses. Peak reserved GPU memory in the latter window was 54.35 GiB. Updates 50,001–71,535 sustained **58,799 tokens/s**, adding 1,411,317,760 training targets in about 6 hours 40 minutes.

The training runs leading to update 71,535 took about **25.8 GPU-hours**. At an illustrative [G4 Flex-start](https://cloud.google.com/products/compute/pricing/accelerator-optimized) rate of $2.25/hour, that works out to **about $58**. This estimate excludes setup, pilots, the separate control run, final verification, storage, network and taxes. Actual invoiced costs are unconfirmed.

## Run locally

Use Linux, Python 3.12 and uv. The lockfile uses CUDA 13 PyTorch. The tiny demo runs on CPU without downloading a dataset.

```sh
uv sync --locked --python 3.12
uv run --locked python -m unittest -v
uv run --locked train.py --tiny --steps 12
uv run --locked train.py --tiny --fast --steps 12
```

For a full-size experiment, start in a clean checkout with a BF16-capable NVIDIA GPU and substantial disk space. Data preparation downloads source text. Train the tokenizer once and preserve its files. One shard covers 250 updates.

```sh
uv run --locked prepare.py --tokenizer
uv run --locked prepare.py --shards 1
uv run --locked train.py --fast --planned 76294 --steps 2
uv run --locked train.py --fast --planned 76294 --resume --steps 4 --full-validation
uv run --locked export.py --checkpoint checkpoints/wisp/step-000000004 --output exports/wisp
uv run --locked export.py --check exports/wisp
uv run --locked generate.py exports/wisp --prompt "Water turns into vapor" --max-new-tokens 32
uv run --locked python_eval.py exports/wisp --device cuda
```

This example runs four updates total. `--steps` sets the absolute stop point. `--planned` sets the learning-rate horizon and defaults to 25,000. Keep `--planned` and `--fast` consistent across restarts. Omit `--fast` in both commands to try the eager path.

[generate.py](generate.py) prints only the continuation. It chooses the highest-probability next token until EOS or the requested length. Prompt and continuation must fit within 1,024 tokens. The CPU path loads weights in FP32 (about 5.94 GB for parameters). Add `--device cuda` for BF16 (about 2.97 GB). For a compatible Hub model you can access, replace the directory with its model ID and use `--revision` with a commit hash to pin the weights and tokenizer together. The four-update example demonstrates the pipeline and will produce poor text.

By default, validation uses 64 rows per source. `--full-validation` uses the full held-out set from the results table. The Python evaluator greedily generates up to 14 tokens per prompt and compares the first line to a reference expression. Equivalent expressions with different syntax can score differently. Rounding weights for BF16 export can change individual completions.

The local loop saves at the requested endpoint. Each full restart takes about 17.82 GB. Preserve the source revision and environment, load only trusted snapshots and arrange independent backups before long runs. Production uses additional remote checkpointing and shutdown safeguards. The tiny CPU tests cover both routing paths. The public wrapper still needs a separate full GPU run.
