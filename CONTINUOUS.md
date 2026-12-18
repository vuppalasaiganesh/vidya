# Continuous learning on private Kaggle GPU sessions

This experimental recipe learns from corrections in rounds. Chat can recall a correction immediately when Corrections is enabled. Changing the model requires a separate training round and an explicit restart with the accepted adapter.

## 1. Prepare the base once

Use your own instruction-tuned Vidya checkpoint and its matching data directory. A randomly initialized 8B model or a raw pretraining checkpoint is insufficient. Start with a smaller instruction-tuned pilot to check the workflow. Training an 8B base from scratch is a separate project.

```sh
python export.py --checkpoint CHECKPOINT --data DATA --precision int4 --out BUNDLE
git archive --format=zip --output="$HOME/vidya-source.zip" HEAD -- '*.py'
```

Run the export wherever the checkpoint is stored. Keep the bundle in private cloud storage to avoid moving large weights through the laptop. The source archive contains tracked Python code only. Use the matching source revision throughout a round.

## 2. Approve corrections locally

In **Teach Vidya**, edit a standalone question and ideal answer, select the error category, check the private Kaggle box and approve. Ordinary chats, prior corrections and unchecked pairs stay out of this export. The existing full SFT export in feedback.py includes local corrections too. Use only the following command for Kaggle.

```sh
python continual_learning.py export --out "$HOME/vidya-private/round-01/approved.jsonl"
```

For a separate project, pass its actual library directory with `--storage`. Start with at least ten distinct approved questions. The exporter prints category counts, deduplicates prompts and preserves train/validation assignments. Training requires four training and two validation pairs at minimum. Use a much larger representative validation set for meaningful comparisons. Keep each dialogue within 1,024 input tokens or the model limit, whichever is smaller.

Review the plaintext snapshot before upload. Automatic filters miss some private information. Never upload credentials, the library database, private chat logs or the whole local checkout. Keep inputs, outputs and notebooks private. The adapter and example hashes can reveal information too.

## 3. Run a round

1. Import [the notebook](recipes/continual_learning.ipynb) privately. Attach the extracted source, the INT4 bundle directory and the latest complete approved snapshot as private inputs. Check the paths against the actual mounted directories.
2. Choose an available free CUDA GPU. Use an environment satisfying [the engine dependencies](requirements-engine.txt). Keep internet disabled with dependencies available. No repository credentials or external model API keys are needed.
3. On the first run set `previous = None`. Later, attach the most recent private learning.safetensors output and set its exact path. Keep a separate copy of the last completed state. Never chain across users or projects.
4. Run in a fresh working directory and preserve the notebook output. The default 45-minute budget is checked between examples. Leave time for setup, one final example and saving. Periodic checkpoints help only if the session output survives. If paused, resume with the same snapshot, source, base and partial state.
5. Repeat after collecting new corrections. Export a fresh **full** snapshot each time. Upload and launch remain manual. An unchanged round skips GPU weight loading, although allocating a GPU session can still consume quota. Check [Kaggle GPU guidance](https://www.kaggle.com/docs/efficient-gpu-usage) before allocating a session.

Equivalent command in a CUDA environment, omitting `--previous` only on a clean start.

```sh
python continual_learning.py train --bundle BUNDLE --snapshot approved.jsonl \
  --previous previous/learning.safetensors --minutes 45 --out next/learning.safetensors
```

## 4. Review and deploy

The frozen packed decoder computes features once per example. A rank-16 residual before the vocabulary projection trains 131,072 parameters for Vidya 8B. The output matrix alone is expanded to FP16 in tiles. Loss uses chunks of 32 assistant tokens. Each new training example gets one clipped SGD step, plus a deterministic replay sample of about one old example per four new ones, capped at 32. No optimizer history or base weights are copied into the state. Free GPU fit and speed remain unverified.

The report lists mean per-example token losses before and after. Promotion requires validation loss to fall by more than 0.0001 and average loss on six fixed sanity prompts to rise by at most 0.005. Those checks cannot establish safety or broad quality. Repeated selection can overfit validation. Evaluate fresh tasks separately. A rejected round keeps the prior accepted adapter and marks the batch processed. Preserve its output for the next round even if no adapter has qualified yet.

Only load a trusted, reviewed completed state with at least one accepted round. A paused state cannot be deployed.

```sh
python chat.py BUNDLE --device auto --adapter next/learning.safetensors
```

Restart without the flag to revert to the base, or select an earlier accepted file. For withdrawal, resave the same question unchecked or forget it, remove old exports and cloud copies, and rebuild from the clean base with the remaining approvals. Removing or changing an exported pair blocks continuation from a state that processed it. Old adapters retain learned information until discarded.

Deferred laptop checks use `python -m unittest test_continual_learning test_continuity`. Then compare a small pilot round with and without the adapter before allocating an 8B session.
