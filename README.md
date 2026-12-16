# Vidya · from-scratch language model

Development only. No training, benchmarks, or inference tests have run on this version.
The previous Ollama integration remains in Git history only. This branch contains
no pretrained weights, downloaded tokenizer, teacher model or hosted inference API.

## Architecture

| Setting | Pilot | Vidya 8B |
|---|---:|---:|
| Trainable parameters | 26,223,104 | 8,053,329,920 |
| Layers | 8 | 32 |
| Model width | 512 | 4,096 |
| Attention heads / key-value heads | 8 / 2 | 32 / 8 |
| Feed-forward width | 1,536 | 16,384 |
| Vocabulary capacity | 4,096 | 65,536 |
| Context tokens | 256 | 2,048 |

[model.py](model.py) defines a causal Transformer with rotary positions, grouped
query attention, RMSNorm, SwiGLU, and shared input/output embeddings.
For width d, key/value width k, hidden width h, vocabulary v and L layers,
the parameter count is d × (v + 1 + L × (2d + 2k + 3h + 2)).
The counts above are design calculations. Running model.py later compares
them against PyTorch metadata without allocating full weights.

## Training and evaluation

Start with the [distributed workflow](ENGINE.md) for new work. It covers dataset
preparation, multi-GPU pretraining, recovery and held-out evaluation. The 8B
profile requires a distributed CUDA launch. No cluster or data is bundled.

| Entry point | Purpose |
|---|---|
| prepare.py | Deduplicate and split documents, learn BPE and pack token shards |
| pretrain.py | Single-process pilot or sharded multi-GPU training |
| evaluate.py | Score held-out next-token predictions from a saved checkpoint |
| dashboard.py | Read-only local training charts for selected runs |
| finetune.py | Supervised instruction tuning with assistant-only targets |
| export.py | FP16, INT8 and packed INT4 SafeTensors bundles and dense loader |
| inference.py and packed.cpp | CPU, Metal and CUDA inference with KV cache |
| chat.py | Local streaming browser chat and text Chat Completions subset |
| knowledge.py | Persistent notes, PDF text, local vectors and SQLite FTS5 ranking |
| local_tools.py | Calculator, clock and local search with optional model selection |
| test_engine.py, test_workflows.py, test_inference.py and test_library.py | Deferred checks for the next development machine |

See [feedback, answer review, agents, web search and image creation](EXTRAS.md) for the optional workflows.

See [voice and images](MEDIA.md) for offline dictation, spoken responses and visual questions.

See [GPU settings, semantic search and saved conversations](DEVICES.md) for the new local workflows.

See [the personal library and tools guide](LIBRARY.md) for memory, retrieval and tool controls.

See [local chat](CHAT.md) for build instructions, bundle requirements and API examples.

See [monitoring, fine-tuning and export](WORKFLOWS.md) for the dialogue format,
launch commands, checkpoint requirements and quantization limits.

## Original standalone Colab pilot

The notebook below uses train.py and a separate corpus and checkpoint format.
It does not launch the distributed engine.

1. Use a hosted [Colab](https://colab.research.google.com/) GPU runtime. In File → Open notebook → GitHub, enable private repositories and select colab.ipynb in vuppalasaiganesh/vidya. Keep a copy in Drive. No local clone is needed.
2. Prepare a deduplicated UTF-8 corpus you have permission to use in My Drive/Vidya/pilot-01/corpus.txt. Use 100 KB–50 MB and at least 100 documents, one per line. Reserve the last 5% for validation. Avoid private or sensitive text. Allow about 1 GB of free Drive storage for pilot checkpoints and temporary writes.
3. Review the code. Set a fine-grained GitHub token scoped to this repo with Contents read-only in Colab Secrets as VIDYA_READ. Grant the notebook access. Paste the full reviewed commit hash into REV. Never paste the token into code. Mount Drive only in a trusted runtime.
4. Run cells in order. The first training session fits a byte-level BPE tokenizer on training text alone. Each step samples four 256-token windows. A 500-step pilot processes 512,000 token positions including repeats. This validates the pipeline once run successfully. It cannot produce a capable chatbot at this scale.
5. Keep corpus.txt, tokenizer.json and latest.pt together. The trainer saves model, optimizer and sampling state every 100 steps and at completion. Verify Drive sync before disconnecting. Rerun with the same revision and folder to resume. Increase the total step target to continue. Use a new folder for changed data or code. Only restore trusted checkpoints.

[Colab limits](https://research.google.com/colaboratory/faq.html?hl=en) vary.
Free sessions may end early and GPU availability is not guaranteed.
No cloud account, GPU job, or Drive folder is provisioned by this commit.

## Before attempting 8B

The pilot uses its own smaller tokenizer and model. Its weights cannot be
resumed into the full architecture. Train a fresh 65,536-token tokenizer
and initialize the full network independently.

- Validate causal masking, loss reduction, checkpoint recovery, and token throughput on the pilot. Record package versions, data provenance and the commit hash.
- Build a licensed, filtered corpus with separate evaluation data. Validate the new engine on a small multi-GPU run before allocating an 8B cluster.
- Budget about 16.1 GB for 8B BF16 weights alone. FP32 weights, gradients and two Adam moments take about 129 GB together before activations and work buffers. A possible starting point for profiling is four 80 GB GPUs with sharding. Capacity and training time depend on the implementation.
- An illustrative 160 billion token run at approximately 6 × parameters × tokens costs about 7.7 × 10²¹ floating-point operations. At a sustained 100 TFLOP/s per GPU that is about 21,500 GPU-hours. These are planning assumptions, not minimums or measured results. See [scaling research](https://arxiv.org/abs/2203.15556).
- Evaluate and instruction-tune before using the local chat server. Optional speech and vision companions run separately from the text model.

## Storage

Git tracks source, notebook, configuration and documentation. Keep weights and data
on durable cloud storage outside the checkout. [GitHub file limits](https://docs.github.com/en/repositories/working-with-files/managing-large-files-on-github)
exclude normal Git pushes of large checkpoints. No Mac training or local model download is needed.
