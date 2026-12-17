#!/bin/sh
# Reproduce the Vidya TinyStories pilot on one machine (Apple GPU, CUDA or CPU).
# Usage: sh recipes/tinystories.sh /path/to/workdir   (needs ~2 GB free)
set -eu
W=${1:?work directory}
R=$(cd "$(dirname "$0")/.." && pwd)
PY=${PYTHON:-python}
mkdir -p "$W/raw" "$W/scratch" "$W/runs"
HF=https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/data
for f in train-00000-of-00004-2d5a1467fff1081b validation-00000-of-00001-869c898b519ad725; do
  [ -f "$W/raw/$f.parquet" ] || curl -sSfL -o "$W/raw/$f.parquet" "$HF/$f.parquet"
done
"$PY" "$R/recipes/tinystories.py" jsonl "$W/stories.jsonl" "$W"/raw/*.parquet
"$PY" "$R/prepare.py" "$W/stories.jsonl" --profile pilot --out "$W/pilot-data" --scratch "$W/scratch" \
  --provenance "TinyStories, CDLA-Sharing-1.0; punctuation repaired by recipes/tinystories.py"
"$PY" "$R/pretrain.py" --data "$W/pilot-data" --run "$W/runs/pilot-a" --no-recompute \
  --steps 4000 --warmup 200 --lr 1e-3 --batch 16 --accumulate 2 --save-every 250 --eval-every 250 --eval-windows 32
"$PY" "$R/recipes/tinystories.py" sft "$W/stories.jsonl" "$W/pilot-data/tokenizer.json" "$W/sft"
# Cap the Apple GPU allocator so an 8 GB Mac does not swap; ignored on CUDA and CPU.
PYTORCH_MPS_HIGH_WATERMARK_RATIO=${PYTORCH_MPS_HIGH_WATERMARK_RATIO:-0.5} \
PYTORCH_MPS_LOW_WATERMARK_RATIO=${PYTORCH_MPS_LOW_WATERMARK_RATIO:-0.35} \
"$PY" "$R/finetune.py" --data "$W/pilot-data" --base "$W/runs/pilot-a/step-000004000" \
  --train "$W/sft/train.jsonl" --valid "$W/sft/valid.jsonl" --run "$W/runs/sft-a" --no-recompute \
  --steps 1200 --warmup 50 --lr 3e-4 --batch 8 --accumulate 2 --interval 200 --eval-examples 400 --seed 1
for p in int8 int4; do
  "$PY" "$R/export.py" --checkpoint "$W/runs/sft-a/step-000001200" --data "$W/pilot-data" \
    --out "$W/exports/vidya-pilot-$p" --precision "$p"
done
echo "Done. Chat with: $PY $R/chat.py $W/exports/vidya-pilot-int8 (see recipes/README.md)."
