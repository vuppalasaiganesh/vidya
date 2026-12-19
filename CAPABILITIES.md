# What Vidya can do, and how to switch it on

| Capability | What it's for | How |
|---|---|---|
| **Strong video generation** | Higher-quality 5–12s clips via open models (LTX-Video, CogVideoX, …) | `video_engine.py` / `--media` |
| **Advanced long-context retrieval** | Hierarchical RAG + YaRN packing to approximate 32k+ behavior | `long_context.py` |
| **Preference data tooling** | Build, filter, and export chosen/rejected pairs for DPO/ORPO | `preference_data.py` |
| **Test-time reasoning** | Self-consistency, chain-of-thought, self-verification | `reasoning.py` |
| **Robust prompt understanding** | Spelling + intention recovery (wired into assistant) | automatic |
| **Enhanced RAG** | Intention-aware hybrid search | `--rag` |
| **Preference optimization** | DPO / ORPO trainers | `preference.py` |
| **Full local agent stack** | Browser, AWS, Gmail, coding, computer, senses, safety | existing flags |

Frontier-style capabilities are now available locally through these modules.
