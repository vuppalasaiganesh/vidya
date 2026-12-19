# What Vidya can do, and how to switch it on

| Capability | Flag / Command | Notes |
|---|---|---|
| Strong video generation & analysis | `--media` or `--video` | Uses `video_engine.py` (LTX-Video etc.) |
| Hierarchical long-context retrieval | `--long-context` or `--rag` | Uses `long_context.py` |
| Test-time reasoning | `--reasoning` | Chain-of-thought / self-consistency helpers |
| Preference data generation | `python generate_preference_data.py --bundle B --gsm8k 2000 --out pairs.jsonl` | Pairs of Vidya's own maths answers, one checked right and one checked wrong, plus your corrections |
| Preference tuning (DPO/ORPO) | `python open_weights.py prefer --weights W --profile qwen3-8b --adapter A --pairs pairs.jsonl --run R` | Continues from a fine-tuned adapter; DPO's reference is scored once, so it needs no second model in memory. `pipeline.py open --prefer 2000` runs it end to end |
| Qwen3.5-9B base (hybrid) | `python pipeline.py open --profile qwen3.5-9b --work W` | Imports Qwen3.5-9B's text model (Gated DeltaNet + gated attention, `hybrid.py`), fine-tunes with LoRA/QLoRA and exports merged Hugging Face weights. Checked token for token against transformers. Not yet in Vidya's packed engine, so `chat.py`, `--prefer` and the bundle benchmarks need a qwen3 profile; serve the export with transformers or vLLM |
| Robust prompt cleaning | automatic | Spelling + intention recovery |
| Full agent tools | `--web --browser --code ...` | Existing stack |

Example:
```sh
python assistant.py BUNDLE "make a video of a cat jumping" --media --reasoning
python generate_preference_data.py --corrections corr.jsonl --out pairs.jsonl
```
