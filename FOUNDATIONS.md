# Try the pilot and train new capabilities

## Weekend chat

Use Python 3.11 or 3.12, Make and a C++17 compiler on macOS or Linux.
On a new computer, clone the private repository and copy the entire
`vidya-pilot-int8` directory from the original machine. Its manifest,
tokenizer and all weight files must stay together. Git contains the code only.
The launcher defaults to `~/Downloads/vidya-data/exports/vidya-pilot-int8`.

```sh
git clone https://github.com/vuppalasaiganesh/vidya.git
cd vidya
sh weekend.sh
```

For another location use `sh weekend.sh /absolute/path/to/vidya-pilot-int8`.
The first launch installs dependencies into ~/.vidya/chat-env and builds
the CPU kernel. Budget space for PyTorch. No model download or training.
Open [local chat](http://127.0.0.1:8766) after the server prints its address.
Try “Once upon a time there was a small blue bird.” Start a fresh chat
when the 256-token window fills. Stop with Ctrl+C. This is the 26M story
pilot. The new training paths do not change that export. The custom packed
weights need Vidya's engine. For API clients see [chat](CHAT.md).

## Prepare larger datasets

Run on storage with room for the source, an uncompressed SQLite index and
packed shards. Use an immutable folder with permitted data. Each line of
TXT is one document. JSONL and Parquet use a text column. TXT and JSONL
can also be gzip compressed. Parquet needs pyarrow from requirements-engine.txt.

```sh
python prepare.py /work/sources --stage /work/index --out /work/data --profile 8b \
  --provenance "Replace with actual sources and permissions"
```

Use one indexing process per stage. Each input commits atomically. Restart
with the same ordered source paths and a fresh output path. Completed files
are checksum checked and skipped. Tokenizer training and packing restart.
Split huge sources into separate files for finer recovery. Keep staging
private. It holds source text. Text lines above 4 MiB abort ingestion.
The BPE sample is capped at 128 MiB of UTF-8. Batch tokenization feeds
the existing checksummed train, validation and test shards.

## Practice multi-step reasoning

Use the matching corpus and checkpoints from [training](ENGINE.md).
Start with a small profile. For 8B follow the distributed guidance and
explicitly enable 8B. Use new directories for every run.

```sh
python curriculum.py /work/reason
python finetune.py --data DATA --base CHECKPOINT --run /work/sft \
  --train /work/reason/train.jsonl --valid /work/reason/valid.jsonl
python reinforce.py --data DATA --base /work/sft/step-000000100 --run /work/rl \
  --tasks /work/reason/tasks.jsonl --metric steps --length 64
python quality.py EXPORTED_BUNDLE --suite /work/reason/heldout.json --out /work/results.json
```

Examples use account balances and modular arithmetic over two to six steps.
The reward is the squared fraction of consecutive correct results from
the beginning. Extra guesses score zero. Held-out checks use validation
prompts and measure exact answers on these exercises only. Export each
checkpoint separately before comparing results.

## Native media training

Use requirements-media.txt and the original trusted full instruction
checkpoint. Each JSONL row references files below the row file's directory.

```json
{"frames":["first.png","last.png"],"audio":"clip.wav","question":"What changed?","answer":"The bell rang and the door opened."}
```

For the original adapter use one to four ordered stills, mono 16 kHz 16-bit PCM WAV (0.1–10 s),
or both. Supply your own paired data. Question rows may omit the answer.

```sh
python multimodal.py --data DATA --base SFT_CHECKPOINT --rows pairs.jsonl --adapter media.pt --train
python multimodal.py --data DATA --base SFT_CHECKPOINT --rows questions.jsonl --adapter media.pt
```

This experimental single-device trainer freezes the decoder and trains
the image and audio filters, positional embeddings, attention layers and
projection for one pass. It consumes up to 96 context positions. Use
a small profile first. The full 8B decoder alone needs roughly 32 GB
in FP32, plus training memory. Native media answers require the adapter
CLI. The packed chat engine does not load this adapter.

For 16 frames, audio alignment, question conditioning and object tracking, see [the timeline adapter](TIMELINE.md).

## Existing companion tools

Use [media setup](MEDIA.md) and requirements-extras.txt for optional
local models. In assistant.py use --senses with --art-model or --video-model.
Image controls include size, seed and negative prompt. Video output
supports fps and narration with FFmpeg. Pipeline-specific frame counts,
resolutions and optional codecs still apply. Speech speed ranges from
0.5 to 2. Scene analysis uses decoded frame times and transcribes up to
60 seconds from the selected start. In chat.py, --semantic also indexes
explicitly saved memories. Document and memory queries stay separate.

Deferred checks include `python -m unittest test_foundations test_devices test_senses_and_voice`.
Check actual output quality separately with trained weights and real media.
