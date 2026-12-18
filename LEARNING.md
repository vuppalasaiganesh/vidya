# Optional Vidya training profiles

These changes have not been run. The existing [TinyStories results](recipes/README.md)
are for the original dense 26.2M model only. Preserve its unquantized
checkpoints, corpus manifest and tokenizer. All examples use new destinations.

## Choose a profile

| prepare.py --profile | Context | Feed-forward layers |
|---|---:|---|
| pilot | 256 | Dense |
| pilot-long | 1,024 | Dense |
| pilot-moe | 256 | Two of four experts |
| pilot-moe-long | 1,024 | Two of four experts |
| 8b | 8,192 | Dense |
| 8b-long | 16,384 | Dense |
| 8b-moe | 8,192 | Two of four experts |
| 8b-moe-long | 16,384 | Two of four experts |

The 8B mixture has 8,053,862,400 total parameters. Each layer divides
the 16,384 intermediate channels into four 4,096-channel experts. A learned
router selects two per token and normalizes their scores. No tokens are
discarded. The optimizer includes a 0.01 load-balancing penalty. Experts
are sharded with their block. Routing uses PyTorch gathers and weighted
sums, with no separate expert-parallel process group. All weights still
need storage. Reduced feed-forward computation may not improve wall time.

Long profiles raise the RoPE base in proportion to the context extension.
The tokenizer, data windows, position tables and decoding cache follow the
selected profile. Train on coherent long examples and evaluate retrieval at
multiple positions. Wider windows alone do not demonstrate long-range recall.
Full attention work grows quadratically. At 16,384 tokens the 8B KV cache
alone takes about 2 GiB at FP16 or 4 GiB at FP32 per sequence.

For a fresh run use the chosen profile in [the engine workflow](ENGINE.md).
Use new dataset and run paths, then train, tune and export with the same
manifest. All 8B variants require --allow-8b and distributed CUDA training.
The existing dense checkpoint format is unchanged. Never resume an optimizer
across layouts. Test the new profiles on the pilot first.

## Optional branch from the completed TinyStories pilot

For a workspace matching the recipe, set W to the existing pilot directory.
This one-time CPU conversion reads an unquantized checkpoint. The new data
directory symlinks to the original tokenizer and shards, so keep them in place.
The converter refuses an existing destination. The 8B model cannot directly
inherit this 26M checkpoint.

```sh
python branch_pilot.py --data "$W/pilot-data" --base "$W/runs/sft-a/step-000001200" \
  --out "$W/experiment-01" --profile pilot-moe-long
python finetune.py --data "$W/experiment-01/data" --base "$W/experiment-01/initial" \
  --train "$W/sft/train.jsonl" --valid "$W/sft/valid.jsonl" \
  --run "$W/experiment-01/tuned" --steps 100 --warmup 10 --batch 1 --accumulate 4
```

Conversion partitions the trained gate, value and output channels, scales
expert outputs for uniform routing in expectation and initializes new routers.
This changes predictions. The initial snapshot contains no optimizer state.
Use --base, then evaluate a fresh fine-tuning run. The original short story
examples will not teach 1,024-token dependencies by themselves.

## Reinforcement learning on an existing instruction checkpoint

This stage also works independently on the existing dense pilot. Write a
private UTF-8 JSONL task file outside Git, using one reward type per run.
For --metric words, list individual target words.

```json
{"prompt":"Write a story that uses the words \"boat\", \"rain\" and \"frog\".","answers":["boat","rain","frog"]}
{"prompt":"Write a story that uses the words \"garden\", \"cat\" and \"moon\".","answers":["garden","cat","moon"]}
```

```sh
python reinforce.py --data "$W/pilot-data" --base "$W/runs/sft-a/step-000001200" \
  --tasks "$W/words.jsonl" --metric words --run "$W/runs/reward-01" \
  --group 3 --length 64 --steps 20 --interval 5 --lr 0.000001
```

The trainer samples several completions per prompt from the current policy,
subtracts the other samples' mean reward from each reward, and recomputes
completion log probabilities for a REINFORCE update. Prompt tokens and tokens
after EOS are excluded from the policy loss. Workers use independent seeds
and synchronized iteration counts. Sampling recomputes prefixes, so start
small. If all workers see only tied rewards, the step is skipped. No updates
means no checkpoint. Logs contain reward and update counts. To resume,
replace --base with --resume and a completed reward checkpoint, keep the same
tasks and plan, and choose a new output directory.

The words score measures requested-word coverage with length and repetition
penalties. For short factual answers use exact or f1 with alternative acceptable
answers. These proxies can be gamed. Keep separate held-out prompts and check
story quality, coherence, repetition and factual accuracy before selecting a
candidate. No reference model, learned reward model or automatic deployment
is included. Use [export](WORKFLOWS.md) only after review.

## Deferred checks

Run python -m unittest -v test_learning test_engine test_inference test_recipes
on the future host. Compare baseline and branched pilot outputs, expert usage,
cache parity and long-context retrieval. Check reinforcement learning against a
fixed unseen set before any full-size run. No performance gains are claimed.
