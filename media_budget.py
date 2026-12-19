"""Local GPU memory manager for Vidya 8B on 8 GB and 12 GB NVIDIA laptop GPUs.

Estimates usable CUDA VRAM alongside a resident Vidya 8B model, serializes or
rejects overlapping heavy media jobs, releases idle companion models, and
provides lower-memory settings for local image and video generation.

    python media_budget.py --profile 8gb
    python media_budget.py --profile 12gb --vidya-context 8192
"""
import argparse
from contextlib import contextmanager
import gc
import json
import os
import shutil
import subprocess
import sys
import threading
import time

MIB = 1024 * 1024
GIB = 1024 ** 3

# Vidya 8B (`model.FULL`) geometry: ~8.05B parameters, 32 layers, 8 KV heads, 128 head dim.
VIDYA_8B_PARAMS = 8_053_338_112
VIDYA_8B_KV_BYTES_PER_TOKEN = 32 * 2 * 8 * 128 * 2  # 131,072 bytes/token in FP16
VIDYA_8B_RUNTIME_OVERHEAD_BYTES = 512 * MIB

# Approximate peak CUDA VRAM footprints for optional local media companions.
MODEL_ESTIMATES_MIB = {
    "tts": 320,
    "speech": 520,
    "vision": 950,
    "sd15": 2400,
    "sd15_low": 1650,
    "flux": 6200,
    "flux_low": 2600,
    "image": 2400,
    "video": 5600,
    "video_low": 3100,
}

VALID_PROFILES = ("auto", "ultra_low", "8gb", "12gb", "full")


class MediaBusyError(RuntimeError):
    """Raised when an overlapping heavy media job is blocked or times out."""


def estimate_vidya_8b_bytes(precision="int4", context_tokens=4096, resident=True):
    """Estimate Vidya 8B GPU memory in bytes for packed INT4, INT8, or dense FP16."""
    if not resident:
        return 0
    mode = str(precision or "int4").lower().strip()
    if mode == "int4":
        weights = int(VIDYA_8B_PARAMS * (0.5 + 4.0 / 64.0))
    elif mode == "int8":
        weights = int(VIDYA_8B_PARAMS * (1.0 + 4.0 / 64.0))
    elif mode in ("fp16", "bf16", "dense"):
        weights = VIDYA_8B_PARAMS * 2
    else:
        raise ValueError("Choose precision int4, int8, or fp16.")
    kv_bytes = max(0, int(context_tokens)) * VIDYA_8B_KV_BYTES_PER_TOKEN
    return weights + VIDYA_8B_RUNTIME_OVERHEAD_BYTES + kv_bytes


def clamp_dimensions(width, height, max_width, max_height, min_size=128, multiple=8):
    """Scale (width, height) into (max_width, max_height) while preserving aspect ratio and alignment."""
    w = max(int(min_size), int(width))
    h = max(int(min_size), int(height))
    mw = max(int(min_size), int(max_width))
    mh = max(int(min_size), int(max_height))
    mult = max(1, int(multiple))
    if w <= mw and h <= mh:
        return (max(min_size, (w // mult) * mult), max(min_size, (h // mult) * mult))
    scale = min(mw / float(w), mh / float(h))
    nw = int(round(w * scale) // mult) * mult
    nh = int(round(h * scale) // mult) * mult
    nw = max(int(min_size), min(nw, (mw // mult) * mult))
    nh = max(int(min_size), min(nh, (mh // mult) * mult))
    return nw, nh


def _normalize_profile(profile):
    raw = str(profile if profile not in (None, "") else os.environ.get("VIDYA_VRAM_PROFILE", "auto")).lower().strip()
    if raw == "low":
        return "ultra_low"
    if raw not in VALID_PROFILES:
        return "auto"
    return raw


def _parse_nvidia_smi(device_index=0):
    smi_bin = shutil.which("nvidia-smi")
    if not smi_bin or os.path.basename(str(smi_bin)).lower() not in ("nvidia-smi", "nvidia-smi.exe"):
        return None
    try:
        res = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total,memory.free", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=3, check=True,
        )
        stdout = getattr(res, "stdout", None)
        if not isinstance(stdout, str):
            return None
        lines = [ln.strip() for ln in stdout.splitlines() if ln.strip()]
        if not lines or device_index >= len(lines):
            return None
        parts = [p.strip() for p in lines[device_index].split(",")]
        if len(parts) < 3:
            return None
        return dict(
            backend="cuda",
            device_name=parts[0],
            total_bytes=int(float(parts[1]) * MIB),
            free_bytes=int(float(parts[2]) * MIB),
            allocated_bytes=0,
            reserved_bytes=0,
        )
    except (OSError, subprocess.SubprocessError, ValueError):
        return None


def _default_reserve_mib(total_bytes):
    env_val = os.environ.get("VIDYA_GPU_RESERVE_MIB")
    if env_val is not None:
        try:
            return max(0, int(env_val))
        except ValueError:
            pass
    if total_bytes and total_bytes <= int(8.6 * GIB):
        return 640
    if total_bytes and total_bytes <= int(13.0 * GIB):
        return 768
    return 512


def classify_tier(total_bytes, usable_bytes, profile="auto", backend="cpu"):
    """Classify current GPU memory headroom into ultra_low, 8gb, 12gb, full, or unconstrained."""
    prof = _normalize_profile(profile)
    if prof == "ultra_low":
        return "ultra_low"
    if prof == "8gb":
        return "ultra_low" if usable_bytes < int(2.6 * GIB) else "8gb"
    if prof == "12gb":
        if usable_bytes < int(2.6 * GIB):
            return "ultra_low"
        if usable_bytes < int(4.5 * GIB):
            return "8gb"
        return "12gb"
    if prof == "full":
        return "full"
    if backend not in ("cuda", "simulated"):
        return "unconstrained"
    if usable_bytes < int(2.6 * GIB):
        return "ultra_low"
    if total_bytes <= int(8.6 * GIB) or usable_bytes < int(4.8 * GIB):
        return "8gb"
    if total_bytes <= int(13.0 * GIB) or usable_bytes < int(8.5 * GIB):
        return "12gb"
    return "full"


def probe_gpu_memory(device_index=0, profile="auto", reserve_mib=None,
                     vidya_resident=None, vidya_precision="int4",
                     vidya_context=4096, probe_fn=None, use_nvidia_smi=True):
    """Estimate available GPU memory, reclaimable PyTorch pool, and active laptop tier."""
    prof = _normalize_profile(profile)
    backend = "cpu"
    device_name = "CPU"
    total = 0
    driver_free = 0
    allocated = 0
    reserved = 0

    if probe_fn is not None:
        raw = probe_fn() or {}
        backend = str(raw.get("backend", "cuda"))
        device_name = str(raw.get("device_name", "Mock CUDA GPU"))
        total = max(0, int(raw.get("total_bytes", 0)))
        driver_free = max(0, int(raw.get("free_bytes", 0)))
        allocated = max(0, int(raw.get("allocated_bytes", 0)))
        reserved = max(0, int(raw.get("reserved_bytes", 0)))
    elif prof in ("8gb", "12gb", "ultra_low"):
        total = (8192 if prof in ("8gb", "ultra_low") else 12288) * MIB
        driver_free = total
        backend = "simulated"
        device_name = f"Simulated {prof.upper()} NVIDIA Laptop GPU"
    else:
        torch_mod = sys.modules.get("torch")
        if torch_mod is None:
            try:
                import torch as torch_mod
            except ImportError:
                torch_mod = None
        if torch_mod is not None and hasattr(torch_mod, "cuda") and torch_mod.cuda.is_available():
            try:
                driver_free, total = torch_mod.cuda.mem_get_info(device_index)
                allocated = int(torch_mod.cuda.memory_allocated(device_index))
                reserved = int(torch_mod.cuda.memory_reserved(device_index))
                device_name = str(torch_mod.cuda.get_device_name(device_index))
                backend = "cuda"
            except Exception:
                backend = "cpu"
        if backend == "cpu" and use_nvidia_smi:
            smi = _parse_nvidia_smi(device_index=device_index)
            if smi is not None:
                backend = smi["backend"]
                device_name = smi["device_name"]
                total = smi["total_bytes"]
                driver_free = smi["free_bytes"]
        if backend == "cpu" and torch_mod is not None:
            mps = getattr(torch_mod.backends, "mps", None)
            if mps is not None and mps.is_available():
                backend = "mps"
                device_name = "Apple Metal (MPS)"

    reclaimable = max(0, reserved - allocated)
    effective_free = driver_free + reclaimable
    vidya_est = estimate_vidya_8b_bytes(vidya_precision, vidya_context, resident=True)

    # On live CUDA, mem_get_info() already reflects loaded Vidya 8B weights.
    # Only deduct vidya_est in simulated mode (by default) or when explicitly requested.
    if backend == "simulated":
        deduct_vidya = True if vidya_resident is None else bool(vidya_resident)
    else:
        deduct_vidya = bool(vidya_resident) if vidya_resident is not None else False

    if backend in ("cuda", "simulated"):
        res_mib = _default_reserve_mib(total) if reserve_mib is None else max(0, int(reserve_mib))
        reserve_bytes = res_mib * MIB
        vidya_deduction = vidya_est if deduct_vidya else 0
        usable_bytes = max(0, effective_free - reserve_bytes - vidya_deduction)
    else:
        reserve_bytes = 0
        vidya_deduction = 0
        usable_bytes = 0

    tier = classify_tier(total, usable_bytes, profile=prof, backend=backend)
    return dict(
        backend=backend,
        device_name=device_name,
        profile=prof,
        tier=tier,
        total_bytes=int(total),
        total_mib=int(total // MIB),
        driver_free_bytes=int(driver_free),
        torch_allocated_bytes=int(allocated),
        torch_reserved_bytes=int(reserved),
        reclaimable_cache_bytes=int(reclaimable),
        reserve_bytes=int(reserve_bytes),
        vidya_estimated_bytes=int(vidya_est),
        vidya_deducted_bytes=int(vidya_deduction),
        usable_bytes=int(usable_bytes),
        usable_mib=int(usable_bytes // MIB),
    )


def _clear_cuda_and_gc():
    gc.collect()
    torch_mod = sys.modules.get("torch")
    if torch_mod is None:
        return
    if hasattr(torch_mod, "cuda") and torch_mod.cuda.is_available():
        try:
            torch_mod.cuda.empty_cache()
        except Exception:
            pass
    mps = getattr(torch_mod.backends, "mps", None)
    if mps is not None and mps.is_available() and hasattr(torch_mod, "mps") and hasattr(torch_mod.mps, "empty_cache"):
        try:
            torch_mod.mps.empty_cache()
        except Exception:
            pass


def _step_down_tier(tier):
    order = {
        "unconstrained": "8gb",
        "full": "12gb",
        "12gb": "8gb",
        "8gb": "ultra_low",
        "ultra_low": "ultra_low",
    }
    return order.get(tier, "8gb")


class MediaBudgetManager:
    """Coordinate local GPU memory across Vidya 8B and optional media companion models."""

    def __init__(self, profile="auto", idle_timeout=None, reserve_mib=None,
                 on_busy="reject", busy_timeout=30.0, vidya_resident=None,
                 vidya_precision="int4", vidya_context=4096, device_index=0,
                 probe_fn=None, clock=time.monotonic, cache_clear_fn=None):
        if on_busy not in ("reject", "wait"):
            raise ValueError("on_busy must be 'reject' or 'wait'.")
        self.profile = _normalize_profile(profile)
        self.idle_timeout = None if idle_timeout is None else max(0.0, float(idle_timeout))
        self.reserve_mib = reserve_mib
        self.on_busy = on_busy
        self.busy_timeout = max(0.0, float(busy_timeout))
        self.vidya_resident = vidya_resident
        self.vidya_precision = vidya_precision
        self.vidya_context = int(vidya_context)
        self.device_index = int(device_index)
        self._probe_fn = probe_fn
        self._clock = clock
        self._cache_clear = cache_clear_fn or _clear_cuda_and_gc

        self._cond = threading.Condition()
        self._owner_thread = None
        self._depth = 0
        self._active_kind = None
        self._started_at = None
        self._active_count = 0
        self.max_concurrent_seen = 0
        self.oom_events = 0

        self._models_lock = threading.Lock()
        self._models = {}

    def snapshot(self):
        return probe_gpu_memory(
            device_index=self.device_index,
            profile=self.profile,
            reserve_mib=self.reserve_mib,
            vidya_resident=self.vidya_resident,
            vidya_precision=self.vidya_precision,
            vidya_context=self.vidya_context,
            probe_fn=self._probe_fn,
        )

    def effective_idle_timeout(self, snap=None):
        if self.idle_timeout is not None:
            return self.idle_timeout
        info = snap if snap is not None else self.snapshot()
        return 45.0 if info["tier"] in ("ultra_low", "8gb") else 120.0

    def register_model(self, name, is_loaded, unload, estimated_mib=512):
        with self._models_lock:
            self._models[str(name)] = dict(
                name=str(name),
                is_loaded=is_loaded,
                unload=unload,
                estimated_mib=int(estimated_mib),
                last_used=self._clock(),
            )

    def touch_model(self, name):
        with self._models_lock:
            slot = self._models.get(str(name))
            if slot is not None:
                slot["last_used"] = self._clock()

    def loaded_models(self):
        with self._models_lock:
            items = list(self._models.values())
        loaded = []
        for slot in items:
            try:
                if slot["is_loaded"]():
                    loaded.append(slot["name"])
            except Exception:
                continue
        return loaded

    def _unload_slot(self, slot):
        try:
            if not slot["is_loaded"]():
                return False
        except Exception:
            return False
        try:
            slot["unload"]()
            return True
        except Exception:
            return False

    def release_idle(self, max_idle_seconds=None):
        """Release registered models that have been idle longer than the active TTL."""
        cutoff = self.effective_idle_timeout() if max_idle_seconds is None else max(0.0, float(max_idle_seconds))
        now = self._clock()
        with self._cond:
            active_kind = self._active_kind
        with self._models_lock:
            items = list(self._models.values())
        released = []
        for slot in items:
            if slot["name"] == active_kind:
                continue
            if now - slot["last_used"] >= cutoff and self._unload_slot(slot):
                released.append(slot["name"])
        if released:
            self._cache_clear()
        return released

    def evict_for_budget(self, required_mib, exclude=()):
        """Evict idle and least-recently-used models until usable VRAM meets required_mib."""
        evicted = list(self.release_idle())
        snap = self.snapshot()
        if snap["backend"] not in ("cuda", "simulated"):
            return evicted
        need = max(0, int(required_mib))
        tight_tier = snap["tier"] in ("ultra_low", "8gb")
        if snap["usable_mib"] >= need and not tight_tier:
            return evicted

        protected = set(exclude)
        with self._models_lock:
            candidates = [s for s in self._models.values() if s["name"] not in protected]
        candidates.sort(key=lambda s: s["last_used"])

        projected_usable = snap["usable_mib"]
        cleared_any = False
        for slot in candidates:
            if not tight_tier and projected_usable >= need:
                break
            if self._unload_slot(slot):
                evicted.append(slot["name"])
                projected_usable += slot["estimated_mib"]
                cleared_any = True
                snap_now = self.snapshot()
                if snap_now["usable_mib"] > projected_usable:
                    projected_usable = snap_now["usable_mib"]
                if not tight_tier and projected_usable >= need:
                    break
        if cleared_any:
            self._cache_clear()
        return evicted

    def release_all(self):
        """Unload every registered media companion model and clear device caches."""
        with self._models_lock:
            items = list(self._models.values())
        released = [slot["name"] for slot in items if self._unload_slot(slot)]
        self._cache_clear()
        return released

    def handle_oom(self, keep=()):
        """Recover from a CUDA OOM by releasing companion pipelines and clearing allocator caches."""
        self.oom_events += 1
        protected = set(keep)
        with self._models_lock:
            items = [s for s in self._models.values() if s["name"] not in protected]
        released = [slot["name"] for slot in items if self._unload_slot(slot)]
        self._cache_clear()
        return released

    @property
    def active_job(self):
        with self._cond:
            if self._owner_thread is None:
                return None
            return dict(
                kind=self._active_kind,
                thread_id=self._owner_thread,
                depth=self._depth,
                started_at=self._started_at,
            )

    @contextmanager
    def heavy_job(self, kind, required_mib=None, blocking=None, timeout=None):
        """Prevent overlapping heavy media jobs across threads; reentrant on the owning thread."""
        tid = threading.get_ident()
        wait_mode = (self.on_busy == "wait") if blocking is None else bool(blocking)
        wait_limit = self.busy_timeout if timeout is None else max(0.0, float(timeout))

        with self._cond:
            if self._owner_thread is not None and self._owner_thread != tid:
                if not wait_mode:
                    raise MediaBusyError(
                        f"GPU media manager is busy running '{self._active_kind}'; "
                        "overlapping heavy media jobs are prevented."
                    )
                deadline = self._clock() + wait_limit
                while self._owner_thread is not None and self._owner_thread != tid:
                    remaining = deadline - self._clock()
                    if remaining <= 0.0:
                        raise MediaBusyError(
                            f"Timed out waiting for active '{self._active_kind}' job to finish."
                        )
                    self._cond.wait(timeout=min(remaining, 0.25))
            reentrant = (self._owner_thread == tid)
            if not reentrant:
                self._owner_thread = tid
                self._active_kind = str(kind)
                self._started_at = self._clock()
                self._active_count += 1
                if self._active_count > self.max_concurrent_seen:
                    self.max_concurrent_seen = self._active_count
            self._depth += 1

        try:
            if not reentrant:
                need = MODEL_ESTIMATES_MIB.get(str(kind), 1024) if required_mib is None else int(required_mib)
                self.evict_for_budget(need, exclude=(str(kind),))
            self.touch_model(kind)
            yield self.snapshot()
        finally:
            self.touch_model(kind)
            should_release = False
            with self._cond:
                self._depth -= 1
                if self._depth == 0:
                    finished_kind = self._active_kind
                    self._owner_thread = None
                    self._active_kind = None
                    self._started_at = None
                    self._active_count = max(0, self._active_count - 1)
                    should_release = finished_kind in ("image", "video")
                    self._cond.notify_all()
            if should_release:
                snap = self.snapshot()
                if snap["tier"] == "ultra_low":
                    to_release = ("video", "image") if str(kind) == "video" else (str(kind),)
                    released_any = False
                    for name in to_release:
                        with self._models_lock:
                            slot = self._models.get(name)
                        if slot is not None and self._unload_slot(slot):
                            released_any = True
                    if released_any:
                        self._cache_clear()

    def recommend_image_settings(self, width=768, height=768, retries=2,
                                 low_memory=False, min_size=128, model_kind="sd15"):
        """Select safe image generation parameters for the active GPU memory tier."""
        snap = self.snapshot()
        tier = _step_down_tier(snap["tier"]) if low_memory else snap["tier"]
        w, h = int(width), int(height)
        ret = max(0, int(retries))
        kind = str(model_kind or "sd15").lower()

        if tier == "ultra_low":
            max_w, max_h = 512, 512
            steps, max_ret = (4 if kind == "flux" else 18), 0
            offload = "sequential"
            skip_vlm, release_after = True, True
        elif tier == "8gb":
            cap = 512 if kind == "flux" else 640
            max_w, max_h = cap, cap
            steps, max_ret = (4 if kind == "flux" else 20), 1
            offload = "sequential" if kind == "flux" else "model"
            skip_vlm, release_after = True, False
        elif tier == "12gb":
            max_w, max_h = 768, 768
            steps, max_ret = (4 if kind == "flux" else 22), 1
            offload = "model"
            skip_vlm, release_after = (snap["usable_mib"] < 5500), False
        else:
            max_w, max_h = w, h
            steps, max_ret = None, ret
            offload = "auto"
            skip_vlm, release_after = False, False

        nw, nh = clamp_dimensions(w, h, max_w, max_h, min_size=min_size, multiple=8)
        nret = min(ret, max_ret)
        return dict(
            tier=tier,
            width=nw,
            height=nh,
            retries=nret,
            steps=steps,
            offload=offload,
            attention_slicing=True,
            vae_slicing=True,
            vae_tiling=True,
            skip_vlm_critique=skip_vlm,
            release_after=release_after,
            usable_mib=snap["usable_mib"],
            downgraded=(nw != w or nh != h or nret != ret),
        )

    def recommend_video_settings(self, width=768, height=512, seconds=4, fps=16,
                                 low_memory=False, has_video_gen=False,
                                 has_storyboard_fallback=False):
        """Select safe video generation parameters for 8 GB and 12 GB NVIDIA laptop GPUs."""
        snap = self.snapshot()
        tier = _step_down_tier(snap["tier"]) if low_memory else snap["tier"]
        w, h = int(width), int(height)
        secs = max(1, min(int(seconds), 12))
        rate = max(1, min(int(fps), 60))

        prefer_storyboard = False
        if tier == "ultra_low":
            prefer_storyboard = bool(has_video_gen and has_storyboard_fallback)
            if prefer_storyboard or not has_video_gen:
                max_w, max_h, max_fps, max_shot, max_secs = 512, 320, 12, 4, 12
            else:
                max_w, max_h, max_fps, max_shot, max_secs = 448, 256, 8, 2, 6
            steps, offload = 12, "sequential"
            release_between, release_after = True, True
        elif tier == "8gb":
            max_w, max_h, max_fps = 512, 320, 12
            max_shot = 3 if has_video_gen else 4
            max_secs = 8 if has_video_gen else 12
            steps, offload = 16, "sequential"
            release_between, release_after = True, False
        elif tier == "12gb":
            max_w, max_h, max_fps, max_shot, max_secs = 640, 384, 12, 4, 12
            steps, offload = 20, "model"
            release_between, release_after = True, False
        else:
            max_w, max_h, max_fps, max_shot, max_secs = w, h, rate, 4, 12
            steps, offload = None, "auto"
            release_between, release_after = False, False

        nw, nh = clamp_dimensions(w, h, max_w, max_h, min_size=128, multiple=8)
        nfps = max(1, min(rate, max_fps))
        nsecs = max(1, min(secs, max_secs))
        return dict(
            tier=tier,
            width=nw,
            height=nh,
            fps=nfps,
            seconds=nsecs,
            max_seconds=max_secs,
            max_shot_seconds=max_shot,
            steps=steps,
            offload=offload,
            vae_tiling=True,
            vae_slicing=True,
            prefer_storyboard=prefer_storyboard,
            release_between_shots=release_between,
            release_after=release_after,
            usable_mib=snap["usable_mib"],
            downgraded=(nw != w or nh != h or nfps != rate or nsecs != secs or prefer_storyboard),
        )

    def status(self):
        snap = self.snapshot()
        return dict(
            memory=snap,
            active_job=self.active_job,
            loaded_models=self.loaded_models(),
            idle_timeout_seconds=self.effective_idle_timeout(snap),
            oom_events=self.oom_events,
            recommendations=dict(
                image=self.recommend_image_settings(),
                video=self.recommend_video_settings(seconds=12, has_video_gen=True, has_storyboard_fallback=True),
            ),
        )


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--profile", choices=VALID_PROFILES, default="auto")
    p.add_argument("--vidya-precision", choices=["int4", "int8", "fp16"], default="int4")
    p.add_argument("--vidya-context", type=int, default=4096)
    p.add_argument("--cpu-llm", action="store_true", help="Estimate GPU headroom when Vidya 8B runs on CPU")
    p.add_argument("--reserve-mib", type=int, default=None)
    args = p.parse_args()
    mgr = MediaBudgetManager(
        profile=args.profile,
        reserve_mib=args.reserve_mib,
        vidya_resident=(False if args.cpu_llm else None),
        vidya_precision=args.vidya_precision,
        vidya_context=args.vidya_context,
    )
    print(json.dumps(mgr.status(), indent=2))


if __name__ == "__main__":
    main()
