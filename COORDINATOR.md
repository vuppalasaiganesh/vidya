# Asynchronous training workers

This experimental coordinator lets machines join at different times. One worker owns the next update to a model. Other workers can check different data shards concurrently, evaluate an earlier checkpoint or work on a separate model in a different queue. There is no cross-internet gradient synchronization or averaging of independently trained models.

**Start with the adapter workflow** if you have a single cloud GPU and a trained, instruction-tuned Vidya bundle. For from-scratch work, start with a small pilot. Full 8B training still requires a compatible multi-GPU host for every training segment and enough disk for model and optimizer state. The coordinator cannot combine the VRAM of disconnected notebooks.

## Choose a private store

Use the same Vidya source revision on every trusted machine. Choose one dedicated store per model and experiment.

- For a local pilot, use a directory outside Git on a filesystem with shared POSIX locks and atomic rename. All workers must see the same directory. Cloud sync folders do not provide these guarantees.
- For independent internet-connected notebooks, use an initialized private Hugging Face model repository with a first commit on the default branch. Install `requirements-coordinator.txt` and set `HF_TOKEN` through the notebook secret manager with write access scoped to that private repo. The [Hub parent commit check](https://huggingface.co/docs/huggingface_hub/package_reference/hf_api#huggingface_hub.HfApi.create_commit) prevents stale queue revisions from overwriting newer ones. Only use credentials and compute you are authorized to use within provider limits.

The remote store receives queue metadata, input hashes, validation scores and checkpoints. It never needs the raw corpus or approved correction text. Model weights can retain private information. Trust all writers, since distributed checkpoints can contain serialized Python objects. Keep the store private and separate from GitHub. The coordinator neither creates accounts nor provisions machines. Check storage, bandwidth and GPU quotas before enabling a remote run.

In these shell examples, set the same queue on every participating machine. Replace placeholders with actual paths.

```sh
QUEUE="$HOME/vidya-private/experiment-1"
# For separate cloud sessions use this instead
# QUEUE="hf://OWNER/PRIVATE_MODEL_REPO"
WORK="$HOME/vidya-scratch"
```

## Single-GPU learning rounds

Follow [continuous learning](CONTINUOUS.md) to prepare the frozen INT4 bundle and approved snapshot. The initializing machine needs only bundle.json and the approved snapshot. Put the full bundle and matching snapshot on the CUDA worker as private inputs. Install the engine dependencies there. Use a writable scratch folder such as /kaggle/working/vidya-scratch.

```sh
python training_coordinator.py --store "$QUEUE" init-adapter --bundle BUNDLE --snapshot approved.jsonl
python training_coordinator.py --store "$QUEUE" worker adapt --name gpu1 --work "$WORK" \
  --bundle BUNDLE --snapshot approved.jsonl --minutes 45 --lease 90
python training_coordinator.py --store "$QUEUE" status
```

A paused round automatically queues its continuation. Run another worker with the same inputs to resume. Once complete, enqueue the next full approved snapshot and pass that snapshot to the next worker.

```sh
python training_coordinator.py --store "$QUEUE" enqueue --snapshot next/approved.jsonl
```

The adapter trainer retains its validation gate and withdrawal checks. Start a fresh queue from the clean base after removing or editing a previously processed pair. To use a completed accepted adapter, fetch the head on the chat machine and review it before deployment.

```sh
python training_coordinator.py --store "$QUEUE" fetch --out "$WORK/review-01"
python chat.py BUNDLE --adapter "$WORK/review-01/learning.safetensors"
```

Fetch creates verified symlinks into the local store or Hub cache. Keep those files in place or copy the resolved files for an independent backup. Skip fetching large pretraining outputs on a low-storage laptop.

## From-scratch pretraining

Use a different empty store. Prepare the corpus once with prepare.py. Mount the same immutable input data on training and evaluation machines. The local control machine only needs manifest.json. Audit workers need that manifest and the shards they claim. A worker pulls one task by default and exits when no eligible task is available.

```sh
python training_coordinator.py --store "$QUEUE" init --data DATA --steps 500 --chunk 50 --warmup 25
python training_coordinator.py --store "$QUEUE" worker audit --data DATA --name local --limit 100
python training_coordinator.py --store "$QUEUE" worker train --data DATA --work "$WORK" \
  --name cloud --device cuda --minutes 45 --lease 90 --verify
python training_coordinator.py --store "$QUEUE" worker evaluate --data DATA --work "$WORK" \
  --name validator --windows 32
python training_coordinator.py --store "$QUEUE" status
```

- To continue existing training, use `init --data DATA --resume PATH_TO_COMPLETE_STEP --chunk 50`. The saved plan overrides schedule flags. Initialization publishes the existing checkpoint. The original total step count must have remaining steps.
- For a new 8B run specify `--world N` at initialization. Every training and evaluation worker then launches N local CUDA processes with torchrun. Vidya requires at least two BF16-capable GPUs and enough aggregate memory. Two GPUs alone do not guarantee a fit. CPU and Metal workers can audit 8B data or run smaller single-process profiles.
- Training waits for all shard audits. More workers may claim different shards. Use `--verify` to verify a separate copy before training. Every completed segment preserves the global schedule, optimizer and cursor and queues validation of that exact checkpoint. Validation is advisory and can lag behind training. Inspect losses before continuing a long run.
- Use `--limit` for multiple tasks per invocation. Minutes apply per training task, excluding setup and transfers. Evaluation and audits run to completion. Keep clocks synchronized and leave ample lease time for loading, validation and upload. There is no heartbeat. If a worker disappears, another can reclaim its task after expiry. Old results cannot displace a replacement claim. An interrupted segment may repeat computation from the last published checkpoint.
- One queue update publishes the checkpoint and successor tasks together. Retain enough space for previous checkpoints, scratch and downloads. There is no automatic deletion. Monitor storage before repeating large runs. Use separate queues for unrelated experiments.

Deferred checks on the new laptop use `python -m unittest test_training_coordinator test_continual_learning test_training`. Follow with a local pilot, two competing claims, a forced interruption and a private remote pilot before attempting larger work.
