# TinyStories pilot

A complete, small-scale run of the Vidya pipeline: data → tokenizer → pretraining →
instruction tuning → INT8/INT4 export → chat API. It uses the `pilot` profile
(26.2M parameters: width 512, 8 layers, 8 query / 2 key-value heads, 4,096-token
vocabulary, 256-token context) and fits on an 8 GB Apple-silicon Mac.

```sh
sh recipes/tinystories.sh ~/vidya-pilot          # needs ~2 GB free
python chat.py ~/vidya-pilot/exports/vidya-pilot-int8
```

## Steps

| Step | Command | What it does |
|---|---|---|
| Data | `recipes/tinystories.py jsonl` | Converts the TinyStories parquet shards to JSONL and repairs mojibake (`â€™` → `'`, found in ~6% of stories) |
| Corpus | `prepare.py --profile pilot` | Deduplicates, splits train/validation/test, trains the byte-level BPE tokenizer, writes token shards |
| Pretrain | `pretrain.py` | 4,000 steps × 8,192 tokens (32.8M tokens), peak LR 1e-3, z-loss 1e-4 |
| Chat data | `recipes/tinystories.py sft` | 20,100 training / 400 validation dialogues: "tell me a story", "write about {name}", "use the words …", "continue …", plus identity answers. Train and validation share no prompts |
| Fine-tune | `finetune.py` | 1,200 steps, 16 dialogues per step (8 × 2 accumulation), LR 3e-4, loss on assistant tokens only |
| Export | `export.py --precision int8/int4` | 27 MB INT8 and 15 MB INT4 bundles |

## Results (Apple M1, 8 GB, Apple GPU)

| Stage | Step | Validation loss | Perplexity | Accuracy |
|---|---:|---:|---:|---:|
| Pretrain | 250 | 2.913 | 18.4 | 39.6% |
| Pretrain | 1,000 | 2.134 | 8.45 | 50.3% |
| Pretrain | 2,000 | 1.882 | 6.57 | 54.9% |
| Pretrain | 4,000 | **1.667** | 5.29 | 58.9% |
| Fine-tune (assistant tokens) | 200 | 1.837 | 6.28 | 55.1% |
| Fine-tune (assistant tokens) | 1,200 | **1.740** | 5.70 | 57.0% |

The corpus averages 4.24 bytes per token, so the final pretraining loss is about
0.57 bits per byte. Loss is only comparable between runs with the same tokenizer
and validation data.

Throughput was 1,500–3,700 tokens/s pretraining and about 2,200 tokens/s
fine-tuning, about 4 hours of compute in total.

## What the model can and cannot do

It writes fluent, grammatical TinyStories-style stories, answers in the chat
format, stops on its own, and knows its identity. It continues a given opening
well. It is weak at following a requested topic (asked for a brave cat, it often
writes about "Lily") and at using requested words, and it loses track of
characters in longer stories. These are capacity and data limits of a 26M-parameter
model trained on 33M tokens; more pretraining tokens is the first lever.

## Notes for Apple silicon

- **Keep the Mac awake and on power.** `caffeinate -i` does not stop sleep on
  battery with the lid closed; training pauses until the Mac wakes.
- **Fixed batch shapes.** `finetune.py` rounds each batch up to a multiple of
  64 tokens. With one shape per batch, the MPS allocator cache grew to 5.3 GB and
  the run stalled in swap.
- **Memory cap.** The recipe sets `PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.5` and
  `PYTORCH_MPS_LOW_WATERMARK_RATIO=0.35`, which allows about 2.7 GB of GPU memory
  on an 8 GB Mac. Batch 16 without accumulation needs more than that.
- **Use `--no-recompute`** for a model this small; recomputing activations only
  costs time.
