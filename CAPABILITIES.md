# What Vidya can do, and how to switch it on

| Capability | Flag / Command | Notes |
|---|---|---|
| Strong video generation & analysis | `--media` or `--video` | Uses `video_engine.py` (LTX-Video etc.) |
| Hierarchical long-context retrieval | `--long-context` or `--rag` | Uses `long_context.py` |
| Test-time reasoning | `--reasoning` | Chain-of-thought / self-consistency helpers |
| Preference data generation | `python generate_preference_data.py` | Builds pairs for DPO/ORPO |
| Robust prompt cleaning | automatic | Spelling + intention recovery |
| Full agent tools | `--web --browser --code ...` | Existing stack |

Example:
```sh
python assistant.py BUNDLE "make a video of a cat jumping" --media --reasoning
python generate_preference_data.py --corrections corr.jsonl --out pairs.jsonl
```
