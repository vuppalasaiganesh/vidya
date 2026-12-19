# What Vidya can do, and how to switch it on

Everything runs on your own machine. Install what you need from `requirements-assistant.txt`.

| Capability | What it's for | Command |
|---|---|---|
| **Strong base model** | 8B-class ability by fine-tuning open Qwen3 weights with LoRA, or QLoRA on 16–24 GB GPUs | `python pipeline.py open --work W --profile qwen3-8b` |
| **One-command training** | Runs every stage (data, training, export, evaluation) and resumes after any stop | `python pipeline.py grow\|open\|status --work W` |
| **Preference optimization** | Align with chosen/rejected pairs using DPO or ORPO (no reward model required for ORPO) | `python preference.py --method orpo --run W/pref --steps 100` |
| **Longer context (YaRN/NTK)** | Extend usable context beyond the trained window without full retraining | see `context_extension.py` + short continued pretrain |
| **Structured / JSON output** | Force valid JSON or schema-compliant responses with retries | import from `structured.py` in chat or agents |
| **Internet research** | Searches the web, Wikipedia and arXiv with source trust tags, citation checks, `compute` and safe redirects | `assistant.py ... --web` or `research.py ask` |
| **Growing knowledge** | Saves research as notes (verified notes rank first). You verify notes before they become training data | `research.py review`, `research.py export` |
| **Checked reasoning & maths** | Program-verified maths (`compute` + majority vote), self-consistency voting and test-driven small coding | `python boost.py math\|code\|ask\|compute ...` |
| **Browser** | Opens sites with element previews, filters elements by keyword, clicks and types. Sign-ins and submit buttons go to you | `assistant.py ... --browser --allow-domain console.aws.amazon.com` |
| **AWS** | Reads your account, plans changes with parameter validation hints, and applies each one after you approve | `assistant.py ... --aws --region us-east-1` |
| **Gmail** | Searches and reads mail and writes drafts. Every send needs your approval | `assistant.py ... --gmail` |
| **Any tool through MCP** | GitHub, Slack, databases, calendars: any MCP server you list | `assistant.py ... --mcp servers.json` |
| **Coding** | Multi-file repo map, cross-file `find_symbol`, syntax checks, traceback focus, edits and tests | `assistant.py ... --code DIR` or `agents.py code ... --test auto --plan` |
| **Reasoning training data** | Programmatically verified math/compute, conflicting-source research, calibration and summary traces | `python recipes/reasoning_data.py --out DIR` (automatic in `pipeline.py`) |
| **Scratch environments** | Throwaway folders for experiments, optionally in an offline container | `assistant.py ... --sandbox --container python:3.12-slim` |
| **Computer control** | Operates desktop apps by looking at the screen, clicking and typing | `assistant.py ... --computer --allow-app Notes` |
| **Vision** | Understands images and the text in them | `assistant.py ... --senses --vision-model DIR` |
| **Video** | Understands videos from sampled frames plus the speech in them | same, needs ffmpeg |
| **Speech** | Turns speech into text, and text into speech (Kokoro, or the system voice) | `--speech-model DIR`, speak tool |
| **Image generation** | Stable Diffusion with its safety checker, or FLUX.1-schnell. Prompts are screened and images are labeled as AI-generated | `--senses`, draw tool |
| **Run in Ollama / LM Studio** | Exports merged weights in Hugging Face format with a chat template and an Ollama Modelfile, ready for GGUF conversion | `python open_weights.py export-hf --weights W --profile qwen3-8b --adapter A --out DIR` |
| **Honest benchmarks** | Removes training text that overlaps benchmark questions, and exact duplicates | `python decontaminate.py IN OUT` (automatic in `pipeline.py`) |
| **Long-context check** | Hides a fact deep in a long text and asks for it, to show whether the long window is really used | `python longcontext.py BUNDLE` |
| **Self-improvement** | Proposes code changes and compares new model versions; you accept or reject | `evolve.py propose\|review\|accept\|compare` |
| **Safety** | Approvals, hard limits, injection flags, budgets, kill switch, tamper-evident audit | see [SAFETY.md](SAFETY.md) |

## On the new laptop

```sh
pip install -r requirements-assistant.txt && playwright install chromium
python pipeline.py open --work ~/vidya-work --profile qwen3-8b       # download, data, QLoRA, export, safety eval
python assistant.py ~/vidya-work/exports/vidya-qwen3-8b-int4 "What's new in PyTorch this month?" --web
```

To plan before you have the GPU: `python pipeline.py open --work W --assume-gpu 24 --dry-run`.

## Honest limits

* A Vidya built from Qwen3 is a derivative of Qwen3 (Apache-2.0). Keep `BASE_LICENSE` and
  say so when you share it.
* Image and audio generation use separate open models that Vidya calls as tools. The text
  model itself doesn't produce pixels or sound.
* Agents make mistakes. Approvals and budgets keep those mistakes small. Read the summary
  before you say yes.
* AWS and Gmail need your own credentials, set up once by you. Vidya never handles
  passwords or keys.
