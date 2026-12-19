# What Vidya can do, and how to switch it on

Everything runs on your own machine. Install what you need from `requirements-assistant.txt`.

| Capability | What it's for | Command |
|---|---|---|
| **Strong base model** | 8B-class ability by fine-tuning open Qwen3 weights with LoRA, or QLoRA on 16–24 GB GPUs | `python pipeline.py open --work W --profile qwen3-8b` |
| **One-command training** | Runs every stage (data, training, export, evaluation) and resumes after any stop | `python pipeline.py grow\|open\|status --work W` |
| **Preference optimization** | Align with chosen/rejected pairs using DPO or ORPO | `python preference.py --method orpo --run W/pref` |
| **Longer context (YaRN/NTK)** | Extend usable context beyond the trained window | `context_extension.py` |
| **Structured / JSON output** | Force valid JSON or schema-compliant responses | `structured.py` |
| **Robust prompt understanding** | Correct spelling, recover intention from gibberish or noisy input | `from prompt_intent import robust_prompt, extract_intention` |
| **12-second video engine** | Strong short video generation with cleaned prompts | `python media_engine.py` or `generate_video_12s(...)` |
| **Image & audio generation** | Cleaned-prompt image and audio tools | `media_engine.py` |
| **Enhanced RAG** | Intention-aware hybrid search and better context packing | `rag_enhanced.py` |
| **Improved tokenization** | Cleaning and intention-aware packing before the tokenizer | `tokenization_utils.py` |
| **Internet research** | Searches the web, Wikipedia and arXiv with source trust tags | `assistant.py ... --web` |
| **Growing knowledge** | Saves research as notes (verified notes rank first) | `research.py review` |
| **Checked reasoning & maths** | Program-verified maths and self-consistency | `python boost.py` |
| **Browser / AWS / Gmail / MCP** | Controlled tool use with approvals | `assistant.py ...` |
| **Coding & computer control** | Workspace-locked coding and desktop control | `agents.py` / `computer.py` |
| **Vision / Video / Speech analysis** | Multimodal understanding | `multimodal.py` / `senses.py` |
| **Self-improvement & Safety** | Propose changes under guard rails | `evolve.py` / `safety.py` |

## On the new laptop

```sh
pip install -r requirements-assistant.txt && playwright install chromium
python pipeline.py open --work ~/vidya-work --profile qwen3-8b
python assistant.py ~/vidya-work/exports/vidya-qwen3-8b-int4 "What's new in PyTorch this month?" --web
```

## Honest limits

* A Vidya built from Qwen3 is a derivative of Qwen3 (Apache-2.0).
* Media generation currently provides clean interfaces and placeholders; wire your preferred open models (FLUX, LTX-Video, Kokoro, etc.) for full power.
* Agents make mistakes. Approvals and budgets keep those mistakes small.
