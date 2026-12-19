# What Vidya can do, and how to switch it on

Everything runs on your own machine. Install what you need from `requirements-assistant.txt`.

| Capability | What it's for | Command |
|---|---|---|
| **Strong base model** | 8B-class ability by fine-tuning open Qwen3 weights with LoRA/QLoRA | `python pipeline.py open --work W --profile qwen3-8b` |
| **Robust prompt understanding** | Spelling correction + intention recovery from gibberish (wired into assistant) | automatic in `assistant.py` |
| **12s video + image/audio engine** | Strong short video and media generation | `assistant.py BUNDLE "..." --media` |
| **Enhanced RAG** | Intention-aware hybrid retrieval | `assistant.py BUNDLE "..." --rag` |
| **Preference optimization** | DPO / ORPO | `python preference.py` |
| **Longer context (YaRN)** | Context extension helpers | `context_extension.py` |
| **Structured output** | JSON / schema mode | `structured.py` |
| **Internet research** | Web, Wikipedia, arXiv | `--web` |
| **Browser / AWS / Gmail / MCP / Coding / Computer** | Controlled tools with safety guard | respective flags |
| **Vision / Speech / Multimodal analysis** | Local media understanding | `--senses` |
| **Safety** | Approvals, budgets, kill switch, audit | `safety.py` |

## Quick start

```sh
python assistant.py ~/vidya-work/exports/vidya-qwen3-8b-int4 "mak a 12s vdeo of a cat jumpng" --media
```

The assistant automatically cleans the prompt and recovers intention before acting.
