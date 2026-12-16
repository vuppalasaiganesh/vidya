# Preparing, training and evaluating Vidya

Development snapshot. No commands below have been executed for this version.
Start with the pilot. The laptop can run CPU checks or control a remote job.
The full model needs a separately provisioned CUDA cluster. This repository
does not provision compute, download training text or start jobs automatically.

## Environment and storage

Use Python 3.11 or 3.12 with a compatible PyTorch CUDA build on Linux for
distributed jobs. Install the same dependencies and commit on every worker.
Use a hosted terminal and keep the entire workspace on the remote machine to
avoid local storage use. The paths below are examples on a shared POSIX volume.

```sh
python -m pip install -r requirements-engine.txt
python -m unittest -v test_engine
export V=/shared/vidya
```

The tests cover architecture size, causality, window permutations, learning
rates, shard boundaries, corruption detection, uniform perplexity and a small
optimizer checkpoint round trip. They do not establish multi-GPU correctness.

Keep source text, temporary SQLite files, tokenizer, manifest, token shards,
logs and checkpoints outside Git. Reserve scratch capacity for a full copy of
normalized documents plus SQLite indexes and journaling. A billion tokens
occupy about 2 GB in packed form. Each full 8B FP32 model and Adam checkpoint
can take roughly 97 GB plus overhead. Checkpoints accumulate without pruning.
Use durable storage supporting directory renames. Keep a single writer per run.

## 1. Build a corpus

Use text with permission for training. Review privacy, licensing, source
quality, near duplicates and benchmark contamination before ingestion.
The provenance flag records your description, it cannot verify permissions.
Each UTF-8 .txt line is one document. In .jsonl use one object per line with
a string field named `text`. Escape internal newlines in JSON. Supply many
thousands of diverse documents to populate both held-out splits.

```sh
python prepare.py "$V"/sources/*.jsonl --profile pilot \
  --out "$V/pilot-data" --scratch "$V/scratch" \
  --provenance "Replace with actual collection, version and permission"
```

Create the scratch directory beforehand. Choose a fresh output path. Invalid
JSON or UTF-8 stops preparation. Blank lines, NULs, literal EOS markers and
documents outside 32–100,000 characters are excluded. NFC-normalized documents
are deduplicated by SHA-256 after collapsing whitespace. The first copy wins.
A stable hash bucket assigns about 98% to training and 1% each to validation
and test. Related or paraphrased documents can still cross splits.

The pipeline uses a single preprocessing host. SQLite stores the corpus on
disk. Byte-level BPE learns from up to the first 50,000 training documents
in hash order. Adjust --bpe-docs for memory and coverage. Tokens are packed
in hash order with EOS separators, little-endian uint16, in shards of about
16.8 million tokens. Sequences can cross document and shard boundaries.
Each split drops fewer than one context of trailing prediction targets.
Only a finished build has manifest.json. Use a new path after interruption.

To prepare 8B data repeat with --profile 8b and a different output directory.
It must learn all 65,536 entries. Never reuse pilot weights or tokenizer.
Retain the immutable dataset and manifest alongside the saved run.

## 2. Train and recover

Example for two GPUs, using the pilot profile in the manifest. For a single
CPU or GPU pilot replace the torchrun prefix with python. Use a fresh run
directory every time. A scheduler or shell must supply the hardware.

```sh
torchrun --standalone --nproc-per-node=2 pretrain.py \
  --data "$V/pilot-data" --run "$V/pilot-a" --steps 100 --warmup 10 \
  --batch 1 --accumulate 4 --save-every 50 --eval-every 50 --verify
```

Each rank checks tokenizer hash and shard sizes. --verify also hashes every
shard on each rank, which is expensive. Omitting it cannot detect same-size
edits to token files. All ranks must see the same data and checkpoint paths.
The global batch is world size × batch × accumulation in complete windows.
Each global position maps to a unique window within its epoch via a seeded
affine permutation. Epochs repeat if training exceeds corpus size.

Training uses AdamW, linear warmup, cosine decay to 10% of peak, gradient
clipping and activation checkpointing. CUDA uses BF16 where supported and
FP32 otherwise. Multi-GPU jobs use PyTorch FSDP2 around each block and the
root, with meta initialization and FP32 reductions. Each microbatch synchronizes
gradients. Tune throughput and memory on the actual hardware.

Checkpoint directories are published after all workers finish writing.
Ignore .partial directories. Resume an interrupted job from a completed
step into a new run directory, keeping the original target, batch settings,
seed, world size, code revision and data. Only load trusted checkpoints.

```sh
torchrun --standalone --nproc-per-node=2 pretrain.py \
  --data "$V/pilot-data" --run "$V/pilot-b" --steps 100 --warmup 10 \
  --batch 1 --accumulate 4 --resume "$V/pilot-a/step-000000050"
```

The distributed checkpoint includes model and optimizer shards. state.json
records the update, sample cursor, model configuration, manifest hash and
schedule. The current model has no dropout. Sampling is cursor-based.
Hardware and software differences can still change numerical results.

## 3. Evaluate

```sh
torchrun --standalone --nproc-per-node=2 evaluate.py \
  --data "$V/pilot-data" --checkpoint "$V/pilot-a/step-000000100" \
  --split validation --report "$V/validation.jsonl"
```

Use the actual completed run path. Training samples the first 32 complete
validation windows by default. Standalone evaluation uses all complete windows
unless --windows limits the prefix. Workers contribute summed negative log
likelihood, correct predictions and token counts. Dummy rows keep collectives
aligned without affecting totals. JSON lines report loss in nats per target,
perplexity (null on exponential overflow) and top-1 next-token accuracy.
Compare runs on identical data, tokenizer and window counts. Lower loss and
perplexity are better. Use --split test once after model selection. These
metrics do not measure factuality, instruction following or conversational skill.

## 4. Scale only after the pilot

Compare uninterrupted and resumed pilot losses, check multi-rank metrics
against a single-process pilot, inspect peak GPU memory and time checkpoint
writes. Then profile a short 8B run on a suitable cluster. The following
is an illustrative launch, not an estimate of sufficient memory or convergence.

```sh
torchrun --standalone --nproc-per-node=4 pretrain.py \
  --data "$V/full-data" --run "$V/full-profile" --allow-8b \
  --steps 10 --warmup 2 --batch 1 --accumulate 2 --eval-windows 4
```

For multiple nodes replace --standalone with matching --nnodes,
--node-rank, --master-addr and --master-port settings, using a distinct
node rank on each host. Use --allow-8b for distributed evaluation too.
The 8B guard requires at least two processes and is not a capacity check.
See the [FSDP2 tutorial](https://docs.pytorch.org/tutorials/intermediate/FSDP_tutorial.html)
and [distributed checkpoint guide](https://docs.pytorch.org/tutorials/recipes/distributed_checkpoint_recipe.html).
