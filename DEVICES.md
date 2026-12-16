# Device selection, document search and saved chats

Source only. No device benchmarks or tests have run. Follow [chat setup](CHAT.md)
for dependencies and the required instruction-tuned INT4 or INT8 export.

```sh
python chat.py /path/to/vidya-int4 --device auto --semantic
```

## Inference

Auto selects CUDA first, then Apple Metal through PyTorch MPS, then CPU.
Use --device cuda, --device mps or --device cpu to select explicitly.
The browser shows the active device. An unavailable explicit device raises
an error. Auto detection does not retry memory or operator failures. Build
the C++ library with make for the CPU path.

GPU mode keeps compressed matrices and expands one tile at a time for FP16
matrix products. Attention and its cache also run on the selected device.
These PyTorch operations incur unpacking overhead. --dense-gpu keeps the
expanded parameters in FP16, requiring roughly 16.1 GB just for 8B weights,
plus runtime memory. Speed depends on hardware. Benchmark both paths before
choosing a deployment configuration.

## Search and PDFs

--semantic enables hybrid document search. Without it the server uses BM25.
The server indexes missing passages on startup and new ones during import.
Indexing uses the same model as chat and may take considerable time.
The server compares normalized mean-pooled hidden states from three quarters
through the network using cosine similarity and fuses ranked results with
BM25. Embeddings use up to 384 tokens, capped by model context. The index
is a linear scan intended for personal collections. Changing the bundle
manifest triggers reindexing on the next semantic launch. Search relevance
depends on training and has not been measured.

In Library select a trusted, unencrypted PDF up to 4 MB, 250 pages and one
million extracted characters. The local pypdf parser extracts selectable
text. Passages stay within a page. Open Context supplied to inspect page
numbers and excerpts. No OCR, image recognition or guaranteed table layout
is provided. Mixed PDFs skip pages without readable text. SQLite keeps
extracted text and optional vectors, not a copy of the PDF binary.

## History

Save chat is enabled initially. After each successful exchange, the browser
saves the full conversation and supplied excerpts in its local IndexedDB.
Use History to search, resume or delete chats. Turn off Save chat for temporary
messages. Re-enabling it saves the whole thread on the next successful reply.
Earlier saved copies persist until deleted. Removing a document from the
library does not remove excerpts already saved with a chat.

Use the same browser profile, hostname and port to return to saved chats.
Browser storage can be cleared and is not encrypted by Vidya. There is no
cross-device sync. Saving a conversation does not expand model context.
Start a new chat when the prompt is full.

## Deferred verification

On the future host run python -m unittest -v test_devices after installing
requirements-engine.txt. Compare CPU and GPU pilot outputs and peak memory,
check PDF citations and hybrid ranking with real documents, then verify
history across reloads, opt-out and deletion. Do not use private material
for initial checks.
