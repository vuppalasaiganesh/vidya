# Local GPU memory budget for Vidya 8B (8 GB and 12 GB NVIDIA laptops)

Development code awaiting testing. Unit checks and laptop GPU runs are deferred.

`media_budget.py` coordinates GPU VRAM between a local Vidya 8B model and
optional media companions in `senses.py` (vision, speech recognition, neural
TTS, image diffusion, and video diffusion) on 8 GB and 12 GB NVIDIA laptop GPUs.

## Vidya 8B memory budget on laptop GPUs

Vidya 8B (`model.FULL`: ~8.04B parameters, 32 layers, 8 KV heads, 128 head dim)
uses group-64 packed INT4 weights on GPU (`--device cuda`, tiled FP16 decode):

| Component | 8 GB laptop (8,192 MiB) | 12 GB laptop (12,288 MiB) |
|---|---|---|
| Vidya 8B INT4 weights + group-64 scales | ~4,310 MiB | ~4,310 MiB |
| Tile unpack + CUDA runtime workspace | ~512 MiB | ~512 MiB |
| FP16 KV cache (4,096 tokens; 128 KiB/tok) | ~512 MiB | ~512 MiB |
| Laptop display / WDDM / fragmentation reserve | 640 MiB | 768 MiB |
| **Estimated usable VRAM for media (LLM on GPU)** | **~2,218 MiB (`ultra_low`)** | **~6,186 MiB (`12gb`)** |
| **Estimated usable VRAM for media (`--device cpu` LLM)** | **~7,552 MiB (`8gb`)** | **~11,520 MiB (`12gb`)** |

* INT8 weights (~8.54 GB before KV cache) do not fit alongside media on an 8 GB
  GPU; run Vidya 8B in INT4 on GPU or run the LLM on CPU (`--device cpu`) when
  dedicating an 8 GB laptop GPU to diffusion workloads.

## Capabilities

1. **Available memory estimation (`probe_gpu_memory`)**
   * Reads `torch.cuda.mem_get_info()` plus PyTorch's reclaimable caching
     allocator pool (`memory_reserved() - memory_allocated()`), subtracts the
     laptop display/fragmentation safety reserve (`VIDYA_GPU_RESERVE_MIB`), and
     falls back to `nvidia-smi` when CUDA has not been initialized in PyTorch.
   * Supports offline capacity simulation (`--profile 8gb`, `--profile 12gb`, or
     `VIDYA_VRAM_PROFILE`) without a physical GPU attached.
2. **No overlapping heavy media jobs (`MediaBudgetManager.heavy_job`)**
   * Guards `see_image`, `watch_video`, `inspect_frame`, `transcribe`, `draw`,
     `edit_image("restyle")`, and `generate_video` behind a thread-safe
     single-flight guard so two heavy media jobs cannot allocate VRAM at once.
   * Reentrant on the owning thread so multi-step composition
     (`generate_video` calling `draw` and `speak`) runs cleanly without
     self-blocking.
   * Configurable via `on_busy="reject"` (fail fast with `MediaBusyError`) or
     `on_busy="wait"` (serialize up to `busy_timeout` seconds).
3. **Idle model release and LRU pre-job eviction**
   * Tracks Kokoro TTS, Whisper speech, VLM vision, image diffusion (`Flux` /
     `Artist`), and `LocalVideoGen` pipelines.
   * Automatically releases idle models after a tier-aware TTL (default 45 s on
     8 GB / `ultra_low`, 120 s on 12 GB+) and evicts least-recently-used
     companions before loading a heavier pipeline.
   * Under `< 2.6 GiB` headroom (`ultra_low`), heavy image and video pipelines
     are released immediately after each job so Vidya 8B keeps KV cache room.
4. **Lower-memory image and video generation settings**

| Tier | Image cap | Image offload & QA | Video cap | Video offload & fallback |
|---|---|---|---|---|
| `ultra_low` (< 2.6 GiB) | `512x512`, 0 retries | `sequential`, skip VLM QA, eager unload | Storyboard fallback (`512x320`, 12 fps, up to 12 s) or `448x256`, 8 fps, 6 s diffusion | `sequential`, VAE tiling/slicing, eager unload |
| `8gb` (2.6–4.8 GiB) | `640x640` SD / `512x512` FLUX, 1 retry | `model` SD / `sequential` FLUX, skip VLM QA | `512x320`, 12 fps, 3 s/shot, 8 s diffusion (12 s storyboard) | `sequential`, VAE tiling/slicing, cache clear between shots |
| `12gb` (4.8–8.5 GiB) | `768x768`, 1 retry | `model`, VAE tiling/slicing | `640x384`, 12 fps, 4 s/shot, full 12 s | `model`, VAE tiling/slicing, cache clear between shots |
| `full` / `unconstrained` | Caller settings | `auto` | Caller settings (up to 12 s) | `auto` |

* Dimensions preserve aspect ratio and stay divisible by 8 (respecting the
  256 px minimum for `Artist`).
* On a CUDA out-of-memory error during `draw` or `generate_video`, Vidya clears
  companion pipelines/allocator caches and retries once at lower-memory settings
  (or storyboard fallback for video).
* All existing safety checks (`BLOCKED_IMAGE` on raw and repaired prompts,
  `--media-folder` path restrictions, and AI-generated PNG metadata) run before
  any GPU allocation and remain unchanged.

## Usage

Inspect estimated budgets offline or on a laptop GPU:

```sh
python media_budget.py --profile 8gb
python media_budget.py --profile 12gb --vidya-context 8192
python media_budget.py --profile 8gb --cpu-llm
```

Configure in Python or via environment variables:

```sh
export VIDYA_VRAM_PROFILE=8gb
export VIDYA_GPU_RESERVE_MIB=640
```

```python
from senses import Senses

senses = Senses(["./media"], painter=painter, video_gen=video_gen, memory_profile="12gb")
senses.draw("a misty pine forest at dawn", low_memory=True)
senses.generate_video("a red fox crossing a frozen stream", seconds=12, low_memory=True)
print(senses.memory_status(release_idle=True))
```

## Deferred checks

Unit tests and GPU runs are intentionally deferred for this branch. On a test
host or target 8 GB / 12 GB NVIDIA laptop, run:

```sh
python -m unittest -v test_media_budget test_senses_and_voice test_media_efficiency test_director
```

Then verify on real 8 GB and 12 GB NVIDIA laptop hardware with `nvidia-smi`:

1. Load Vidya 8B INT4 (`--device cuda`) and inspect `python media_budget.py --profile auto`
   against `nvidia-smi` free memory.
2. Run two concurrent `draw()` / `generate_video()` requests and confirm
   `MediaBusyError` (with `on_busy="reject"`) or serialized non-overlapping peak
   VRAM (with `on_busy="wait"`).
3. Wait past the idle timeout (or call `senses.memory_status(release_idle=True)`)
   and confirm companion VRAM drops back to Vidya 8B's baseline.
4. Generate a 12-second video on 8 GB (storyboard fallback or clamped diffusion)
   and 12 GB (`640x384`, 12 fps) and confirm peak VRAM stays below physical
   capacity without OOM.
