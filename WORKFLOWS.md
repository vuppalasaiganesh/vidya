# Monitoring, instruction tuning and export

Implementation awaiting testing. No trained model, sample scores or cloud jobs
are included. Use the [engine guide](ENGINE.md) to install requirements-engine.txt,
prepare a corpus, set V and create a distributed checkpoint. Run the examples
on the future training host. The old train.py notebook uses a separate format.

## Follow training

```sh
python dashboard.py "$V/pilot-a" "$V/sft-a"
```

Open http://127.0.0.1:8765 on that host. For a remote machine forward the
same port over SSH. The viewer binds to loopback and has no authentication.
It has no training controls and only reads the named directories. It works
without PyTorch or an internet connection. Select a run, or pause and resume
updates. A missing log shows a waiting state. No sample data is generated.

The browser polls every five seconds. The server rescans metrics.jsonl on
each poll and returns the latest 2,000 points per series by default. Adjust
--limit for display density. Very long logs can slow refreshes. The time
since the last write and last logged step describe the log, not job health.
A checkpoint appears after its step directory contains state.json.
Training and validation loss are in nats per target. Throughput counts
prediction targets during updates and excludes checkpoint and evaluation time.
For SFT, only assistant content and its EOS contribute to that count.

## Supervised fine-tuning

Start with a trained Vidya checkpoint and its original prepared corpus.
This performs full-parameter training, including the tied embeddings. Plan
for optimizer and gradient memory comparable to pretraining. Each rank
keeps the tokenized instruction set in host RAM. Start with a small pilot.
Use separate UTF-8 JSONL files of permitted examples. Each line contains
one conversation, for example

```json
{"messages":[{"role":"system","content":"Be concise."},{"role":"user","content":"What is 8 times 7?"},{"role":"assistant","content":"56."}]}
```

The optional system message precedes alternating user and assistant turns.
Tool-calling rows may add a `tools` field and `tool` turns; see [integrations](INTEGRATIONS.md).
End with an assistant message. Empty content, literal <eos>, overlong
examples and repeated user prompts across train and validation are rejected.
Check near duplicates and overlap with pretraining data separately.
Supply at least batch × world size × accumulation training records.

Template vidya-dialogue-v1 encodes the lowercase role followed by a newline,
then encodes stripped content separately and appends the EOS token ID.
Use the identical tokenization boundary when formatting future prompts,
ending with the assistant header. Only assistant content and its EOS are
targets. Right padding, role headers and other content use label -100.

```sh
torchrun --standalone --nproc-per-node=2 finetune.py \
  --data "$V/pilot-data" --base "$V/pilot-a/step-000000100" \
  --train "$V/instructions/train.jsonl" --valid "$V/instructions/valid.jsonl" \
  --run "$V/sft-a" --steps 100 --warmup 5 --lr 0.00001 \
  --batch 1 --accumulate 4 --interval 25 --eval-examples 64
```

Use python instead of the torchrun prefix for a single-process pilot.
For 8B use the full corpus and matching checkpoint with --allow-8b and
a suitable multi-GPU launch. --base loads model weights and starts a fresh
optimizer. To continue an interrupted run replace --base and its path with
--resume "$V/sft-a/step-000000025" and supply a new --run directory.
Keep the training plan, data, world size and code unchanged.

Validation scores the first requested number of conversations at each save.
Accuracy, perplexity and loss exclude masked positions. The validation
windows field counts conversations. The separate evaluate.py command still
measures base-corpus language modeling. Review answer quality separately.

## Export a checkpoint

Use a single Python process with access to all files in a completed
PyTorch distributed checkpoint. Load only trusted checkpoints. The data
directory needs the original manifest.json and tokenizer.json for export.
Choose a new destination for each precision.

```sh
python export.py --data "$V/pilot-data" \
  --checkpoint "$V/sft-a/step-000000100" \
  --precision int4 --out "$V/exports/vidya-pilot-int4"
```

Options are fp16, int8 and int4. Export reads one parameter at a time on
CPU, so it can be I/O intensive. Allow several GB of working memory for
large tensors and intermediate copies. Interrupted exports leave a .partial
directory. Keep the complete original checkpoint to resume training.

Each Vidya bundle contains tokenizer.json, bundle.json and one SafeTensors
file per parameter. The manifest records configuration, hashes, precision,
template and step. Normalization weights remain FP32. Integer modes use
symmetric round-to-nearest quantization with one FP32 scale per 64 values.
INT8 uses signed codes from -127 to 127. INT4 encodes -7 through 7 with
offset 8 and stores the first code in the low nibble of each byte.

This is Vidya's own format. It requires the matching repository code.
It cannot be loaded directly as GGUF or a Hugging Face Transformers model.
The reference loader checks hashes and reconstructs dense weights. It does
not provide low-bit inference kernels. An 8B dense load requires about
32.2 GB for FP32 weights or 16.1 GB for FP16, plus runtime overhead.

```python
import torch
from export import load_bundle

model = load_bundle("/shared/vidya/exports/vidya-pilot-int4", dtype=torch.float32)
```

## Deferred checks

Run python -m unittest -v test_engine test_workflows on the future host.
Then compare an uninterrupted pilot with a resumed run, inspect the live
dashboard and compare held-out losses for the original and reloaded exports
on identical examples. Measure peak memory before scaling to 8B. No
accuracy, speed or memory targets have been verified.
