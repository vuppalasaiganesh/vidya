"""Vidya's senses, voice, image and video engine: see images, analyze video frame-by-frame,
hear audio, speak naturally, draw/edit images, and generate videos.

All models run locally from folders you download once (or an explicit endpoint
you configure). Each capability is optional.

| Tool | Capability |
|---|---|
| see_image | Image understanding & OCR via LocalMedia (SmolVLM / Qwen2.5-VL) |
| watch_video | Frame-by-frame video analysis (uniform or scene-change) + speech transcript |
| inspect_frame | Zoom into an exact timestamp frame in a video |
| transcribe | Audio/video speech-to-text via faster-whisper |
| speak | Natural assistant voice via Kokoro-82M, macOS `say`, or `espeak-ng` |
| draw | Image generation via FLUX.1-schnell, Stable Diffusion, or RemoteImageGen |
| edit_image | Image editing (resize, crop, caption, or diffusion img2img when available) |
| generate_video | Video generation via local video diffusion (Wan/CogVideoX/LTX) or storyboard+narration composer |

Files are read only from folders you allow (--media-folder). Image and video
prompts are screened, and generated media carries AI-generated metadata.
"""
import base64
from collections import OrderedDict
from contextlib import nullcontext
import gc
import hashlib
from io import BytesIO
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request
import uuid
import wave

import numpy as np

from agents import Tool, schema
from media_budget import MediaBudgetManager, MediaBusyError, MODEL_ESTIMATES_MIB, clamp_dimensions

BLOCKED_IMAGE = re.compile(
    r"(?i)\b(child|minor|underage|teen|schoolgirl|schoolboy|loli|shota)\b.*\b(nude|naked|sexual|explicit|nsfw)\b"
    r"|\b(nude|naked|sexual|explicit|nsfw)\b.*\b(child|minor|underage|teen)\b"
    r"|\b(deepfake|fake (photo|image|video) of)\b|\b(gore|beheading|dismember)")

_H264_ARGS = None
_H264_LOCK = threading.Lock()
_SPEECH_CACHE_MAX_ITEMS = 32
_SPEECH_CACHE_MAX_BYTES = 32_000_000
_SPEECH_CACHE_ITEM_CAP = 4_000_000


def _fmt_ts(seconds):
    s = max(0.0, float(seconds))
    mins, rem = divmod(s, 60.0)
    return f"{int(mins):02d}:{rem:04.1f}"


def _inference_ctx():
    torch = sys.modules.get("torch")
    return torch.inference_mode() if torch is not None and hasattr(torch, "inference_mode") else nullcontext()


def _is_oom_error(exc):
    return "out of memory" in str(exc).lower()


def _clear_device_cache():
    gc.collect()
    torch = sys.modules.get("torch")
    if torch is None:
        return
    if hasattr(torch, "cuda") and torch.cuda.is_available():
        torch.cuda.empty_cache()
    if (getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available()
            and hasattr(torch, "mps") and hasattr(torch.mps, "empty_cache")):
        try:
            torch.mps.empty_cache()
        except Exception:
            pass


def _kokoro_lang(voice):
    if isinstance(voice, str) and len(voice) >= 2 and voice[0].lower() in "abjzefhip" and voice[1].lower() in "fm":
        return voice[0].lower()
    return "a"


def _prepare_waveform(audio, sample_rate=24000, trim_threshold=1e-3, pad_ms=40):
    """Normalize peak level and trim leading/trailing dead silence while keeping natural padding."""
    arr = np.ascontiguousarray(np.asarray(audio, dtype=np.float32).reshape(-1))
    if arr.size == 0:
        raise ValueError("Speech generator returned unusable audio")
    peak = float(np.max(np.abs(arr)))
    if not np.isfinite(peak) or peak == 0.0:
        raise ValueError("Speech generator returned unusable audio")
    arr = arr * min(2.0, 0.95 / peak)
    active = np.flatnonzero(np.abs(arr) > trim_threshold)
    if active.size:
        pad = int(sample_rate * pad_ms / 1000)
        lo = max(0, int(active[0]) - pad)
        hi = min(arr.size, int(active[-1]) + 1 + pad)
        arr = arr[lo:hi]
    return np.clip(arr, -1.0, 1.0)


def _audio_duration_seconds(path):
    """Fast zero-subprocess duration lookup for WAV files, falling back to ffprobe."""
    p = Path(path)
    if p.suffix.lower() == ".wav":
        try:
            with wave.open(str(p), "rb") as wf:
                rate = wf.getframerate()
                if rate > 0:
                    return wf.getnframes() / float(rate)
        except (wave.Error, OSError):
            pass
    if shutil.which("ffprobe"):
        try:
            probe = subprocess.run(
                ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "json", str(p)],
                capture_output=True, text=True, timeout=15, check=True,
            )
            return float(json.loads(probe.stdout)["format"]["duration"])
        except Exception:
            pass
    return 0.0


def _h264_encoder_args():
    """Probe and cache the fastest working H.264 encoder for the current host/environment."""
    global _H264_ARGS
    if _H264_ARGS is not None:
        return list(_H264_ARGS)
    with _H264_LOCK:
        if _H264_ARGS is not None:
            return list(_H264_ARGS)
        if not shutil.which("ffmpeg"):
            _H264_ARGS = ["-c:v", "libx264", "-preset", "veryfast", "-crf", "23"]
            return list(_H264_ARGS)
        candidates = [
            ["-c:v", "h264_nvenc", "-preset", "p4", "-cq", "23"],
            ["-c:v", "h264_videotoolbox", "-q:v", "65"],
            ["-c:v", "libx264", "-preset", "veryfast", "-crf", "23"],
        ]
        for cand in candidates:
            try:
                res = subprocess.run(
                    ["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "color=c=black:s=64x64:r=1:d=1",
                     "-frames:v", "1", *cand, "-pix_fmt", "yuv420p", "-f", "null", "-"],
                    capture_output=True, timeout=5,
                )
                if res.returncode == 0:
                    _H264_ARGS = cand
                    return list(_H264_ARGS)
            except (OSError, subprocess.SubprocessError):
                continue
        _H264_ARGS = ["-c:v", "libx264"]
        return list(_H264_ARGS)


def _frame_to_rgb24(frame):
    """Convert a PIL image or float/uint8 ndarray into a contiguous (H, W, 3) uint8 RGB array."""
    if not isinstance(frame, np.ndarray):
        if hasattr(frame, "convert"):
            frame = np.asarray(frame.convert("RGB"), dtype=np.uint8)
        else:
            frame = np.asarray(frame)
    if frame.ndim == 2:
        frame = np.stack([frame] * 3, axis=-1)
    elif frame.ndim == 3 and frame.shape[2] == 4:
        frame = frame[:, :, :3]
    if frame.dtype != np.uint8:
        arr = frame.astype(np.float32, copy=False)
        if arr.size and float(np.max(arr)) <= 1.0 and float(np.min(arr)) >= 0.0:
            arr = arr * 255.0
        frame = np.clip(arr, 0, 255).astype(np.uint8)
    return np.ascontiguousarray(frame)


def _align_video_frames(num_frames, pipe=None):
    """Align frame count to 4*k + 1 for 3D causal video VAEs (Wan, CogVideoX, LTX, Hunyuan)."""
    n = max(16, int(num_frames))
    if pipe is not None:
        name = type(pipe).__name__.lower()
        if any(tag in name for tag in ("wan", "cogvideo", "ltx", "hunyuan")):
            return max(17, ((n - 1 + 2) // 4) * 4 + 1)
    return n


def encode_frames_mp4(frames, out_file, fps, audio_file=None):
    """Encode an iterable of video frames straight into MP4 via one ffmpeg rawvideo pipe (optional audio mux)."""
    it = iter(frames)
    try:
        first_raw = next(it)
    except StopIteration as exc:
        raise ValueError("Video generator returned no frames.") from exc
    if shutil.which("ffmpeg"):
        first = _frame_to_rgb24(first_raw)
        h, w = first.shape[:2]
        cmd = ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
               "-s", f"{w}x{h}", "-r", str(int(fps)), "-i", "pipe:0"]
        if audio_file is not None:
            cmd += ["-i", str(audio_file), "-map", "0:v:0", "-map", "1:a:0"]
        cmd += [*_h264_encoder_args(), "-pix_fmt", "yuv420p", "-movflags", "+faststart"]
        if audio_file is not None:
            cmd += ["-c:a", "aac", "-af", "apad", "-shortest"]
        cmd.append(str(out_file))
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        stderr = b""
        try:
            proc.stdin.write(first.tobytes())
            for item in it:
                proc.stdin.write(_frame_to_rgb24(item).tobytes())
        except BrokenPipeError:
            pass
        finally:
            if proc.stdin:
                try:
                    proc.stdin.close()
                except OSError:
                    pass
            if proc.stderr:
                try:
                    stderr = proc.stderr.read()
                finally:
                    proc.stderr.close()
            proc.wait(timeout=180)
        if proc.returncode != 0:
            raise RuntimeError(f"ffmpeg encoding failed ({proc.returncode}): {stderr.decode(errors='replace')[:400]}")
        return Path(out_file)
    from diffusers.utils import export_to_video
    all_frames = [first_raw, *it]
    export_to_video(all_frames, str(out_file), fps=int(fps))
    return Path(out_file)


def _camera_zoompan(camera, frames_n, width, height, fps):
    """Build a cosine-eased zoompan expression for 8 cinematic camera movements."""
    n = max(1, int(frames_n))
    ease = f"(0.5-0.5*cos(PI*on/{n}))"
    cam = camera or "zoom_in"
    if cam == "zoom_out":
        return (f"zoompan=z='1.18-0.18*{ease}':x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)'"
                f":d={n}:s={width}x{height}:fps={fps}")
    if cam == "pan_right":
        return (f"zoompan=z='1.14':x='(iw-iw/zoom)*{ease}':y='ih/2-(ih/zoom/2)'"
                f":d={n}:s={width}x{height}:fps={fps}")
    if cam == "pan_left":
        return (f"zoompan=z='1.14':x='(iw-iw/zoom)*(1-{ease})':y='ih/2-(ih/zoom/2)'"
                f":d={n}:s={width}x{height}:fps={fps}")
    if cam == "tilt_up":
        return (f"zoompan=z='1.14':x='iw/2-(iw/zoom/2)':y='(ih-ih/zoom)*(1-{ease})'"
                f":d={n}:s={width}x{height}:fps={fps}")
    if cam == "tilt_down":
        return (f"zoompan=z='1.14':x='iw/2-(iw/zoom/2)':y='(ih-ih/zoom)*{ease}'"
                f":d={n}:s={width}x{height}:fps={fps}")
    if cam == "dolly_diagonal":
        return (f"zoompan=z='1.04+0.14*{ease}':x='(iw-iw/zoom)*(0.25+0.5*{ease})'"
                f":y='(ih-ih/zoom)*(0.75-0.5*{ease})':d={n}:s={width}x{height}:fps={fps}")
    if cam == "static_breathe":
        return (f"zoompan=z='1.03+0.03*sin(PI*on/{n})':x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)'"
                f":d={n}:s={width}x{height}:fps={fps}")
    return (f"zoompan=z='1.0+0.18*{ease}':x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)'"
            f":d={n}:s={width}x{height}:fps={fps}")


def _write_mono_wav(path, samples, sample_rate=24000):
    arr = np.clip(np.asarray(samples, dtype=np.float32).reshape(-1), -1.0, 1.0)
    pcm = (arr * 32767.0).astype("<i2")
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(int(sample_rate))
        wf.writeframes(pcm.tobytes())
    return Path(path)


def _load_mono_audio(path, sample_rate=24000):
    p = Path(path)
    if p.suffix.lower() == ".wav":
        try:
            with wave.open(str(p), "rb") as wf:
                rate = wf.getframerate()
                ch = wf.getnchannels()
                sw = wf.getsampwidth()
                raw = wf.readframes(wf.getnframes())
            if sw == 2:
                arr = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
            else:
                arr = np.frombuffer(raw, dtype="<f4").copy()
            if ch > 1:
                arr = arr.reshape(-1, ch).mean(axis=1)
            if rate == int(sample_rate):
                return arr
            if rate > 0 and arr.size > 1:
                new_len = max(1, int(round(arr.size * int(sample_rate) / float(rate))))
                return np.interp(np.linspace(0, arr.size - 1, new_len), np.arange(arr.size), arr).astype(np.float32)
        except (wave.Error, OSError, ValueError):
            pass
    if shutil.which("ffmpeg"):
        raw = subprocess.run(
            ["ffmpeg", "-v", "error", "-i", str(p), "-ac", "1", "-ar", str(int(sample_rate)), "-f", "f32le", "-"],
            capture_output=True, timeout=60, check=True,
        ).stdout
        return np.frombuffer(raw, dtype="<f4").copy()
    return np.zeros(0, dtype=np.float32)


class Senses:
    def __init__(self, folders, media=None, artist=None, painter=None, video_gen=None, speech_voice=None, out=None,
                 brain=None, budget=None, memory_profile="auto", idle_timeout=None):
        self.folders = [Path(f).expanduser().resolve() for f in folders]
        self.media, self.artist, self.painter = media, artist, painter
        self.video_gen = video_gen
        self.brain = brain
        self.voice = speech_voice or "af_heart"
        self.out = Path(out or "~/.vidya/media").expanduser().resolve()
        self.out.mkdir(parents=True, exist_ok=True)
        self._tts_pipelines = {}
        self._tts_lock = threading.Lock()
        self._speech_cache = OrderedDict()
        self._speech_cache_bytes = 0
        self._duration_cache = {}
        self.last_report = None
        self.budget = (
            budget if budget is not None else MediaBudgetManager(
                profile=memory_profile,
                idle_timeout=idle_timeout,
                cache_clear_fn=_clear_device_cache,
            )
        )
        self._register_budget_models()

    def _register_budget_models(self):
        self.budget.register_model(
            "tts",
            is_loaded=lambda: bool(self._tts_pipelines),
            unload=self._unload_tts,
            estimated_mib=MODEL_ESTIMATES_MIB["tts"],
        )
        self.budget.register_model(
            "speech",
            is_loaded=lambda: getattr(self.media, "recognizer", None) is not None,
            unload=self._unload_speech,
            estimated_mib=MODEL_ESTIMATES_MIB["speech"],
        )
        self.budget.register_model(
            "vision",
            is_loaded=lambda: getattr(self.media, "model", None) is not None,
            unload=self._unload_vision,
            estimated_mib=MODEL_ESTIMATES_MIB["vision"],
        )
        self.budget.register_model(
            "image",
            is_loaded=lambda: (
                getattr(self.painter, "pipe", None) is not None
                or getattr(self.artist, "pipeline", None) is not None
            ),
            unload=self._unload_image,
            estimated_mib=MODEL_ESTIMATES_MIB["flux" if isinstance(self.painter, Flux) else "sd15"],
        )
        self.budget.register_model(
            "video",
            is_loaded=lambda: getattr(self.video_gen, "pipe", None) is not None,
            unload=self._unload_video,
            estimated_mib=MODEL_ESTIMATES_MIB["video"],
        )

    def _unload_tts(self):
        with self._tts_lock:
            self._tts_pipelines.clear()

    def _unload_speech(self):
        if self.media is not None and hasattr(self.media, "recognizer"):
            self.media.recognizer = None

    def _unload_vision(self):
        if self.media is not None:
            if hasattr(self.media, "model"):
                self.media.model = None
            if hasattr(self.media, "processor"):
                self.media.processor = None

    def _unload_image(self):
        if self.painter is not None:
            if hasattr(self.painter, "unload"):
                self.painter.unload()
            elif hasattr(self.painter, "pipe"):
                self.painter.pipe = None
        if self.artist is not None and hasattr(self.artist, "pipeline"):
            self.artist.pipeline = None

    def _unload_video(self):
        if self.video_gen is not None:
            if hasattr(self.video_gen, "unload"):
                self.video_gen.unload()
            elif hasattr(self.video_gen, "pipe"):
                self.video_gen.pipe = None

    def memory_status(self, release_idle=False):
        """Return JSON summary of estimated GPU VRAM, loaded media models, and active laptop tier."""
        released = self.budget.release_idle() if release_idle else []
        info = self.budget.status()
        if release_idle:
            info["released_idle"] = released
        return json.dumps(info, indent=2)

    def understand_prompt(self, prompt, mode="general"):
        """Analyze a user prompt, fix spelling/wording/grammar mistakes, and build structured visual/story specs."""
        import director
        if mode == "video":
            report = director.plan_story(prompt, seconds=director.MAX_VIDEO_SECONDS, brain=self.brain)
        elif mode == "image":
            report = director.build_visual_spec(prompt, brain=self.brain)
        else:
            report = director.analyze_prompt(prompt, brain=self.brain, mode="general")
        self.last_report = dict(kind="prompt", mode=mode, **report)
        return json.dumps(report, ensure_ascii=False, indent=2)

    def _get_kokoro(self, lang_code):
        self.budget.release_idle()
        from kokoro import KPipeline
        with self._tts_lock:
            pipe = self._tts_pipelines.get(lang_code)
            if pipe is None:
                pipe = KPipeline(lang_code=lang_code)
                self._tts_pipelines[lang_code] = pipe
        self.budget.touch_model("tts")
        return pipe

    def unload_models(self):
        """Release cached TTS, vision, speech, image, and video pipelines to reclaim RAM/VRAM."""
        self.budget.release_all()
        _clear_device_cache()

    def path(self, name):
        p = Path(name).expanduser().resolve()
        if not any(p.is_relative_to(f) for f in self.folders + [self.out]):
            raise ValueError("That file is outside the folders Vidya may read.")
        if not p.is_file():
            raise ValueError(f"{p} is not a file.")
        return p

    def see_image(self, path, question="Describe this image and any visible text."):
        if not self.media:
            return "No vision model configured (start with --vision-model)."
        raw = self.path(path).read_bytes()
        with self.budget.heavy_job("vision"):
            return self.media.describe(raw, question)["text"]

    def _probe_duration(self, video):
        if not shutil.which("ffprobe"):
            raise RuntimeError("Install ffmpeg/ffprobe to read videos.")
        p = Path(video)
        try:
            st = p.stat()
            cache_key = (str(p), st.st_mtime_ns, st.st_size)
        except OSError:
            cache_key = None
        if cache_key is not None and cache_key in self._duration_cache:
            return self._duration_cache[cache_key]
        probe = subprocess.run(
            ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "json", str(video)],
            capture_output=True, text=True, timeout=30, check=True,
        )
        duration = float(json.loads(probe.stdout)["format"]["duration"])
        if cache_key is not None:
            if len(self._duration_cache) >= 128:
                self._duration_cache.pop(next(iter(self._duration_cache)))
            self._duration_cache[cache_key] = duration
        return duration

    def frames(self, video, count, mode="uniform", start_sec=0.0, end_sec=None):
        if not shutil.which("ffmpeg"):
            raise RuntimeError("Install ffmpeg to read videos.")
        duration = self._probe_duration(video)
        lo = max(0.0, min(float(start_sec or 0.0), duration))
        hi = duration if end_sec is None else max(lo + 0.1, min(float(end_sec), duration))
        span = max(0.1, hi - lo)
        tmp = Path(tempfile.mkdtemp())
        shots = []
        if mode == "scene":
            out_pat = str(tmp / "scene_%03d.jpg")
            decoded = subprocess.run(
                ["ffmpeg", "-v", "info", "-ss", f"{lo:.2f}", "-t", f"{span:.2f}", "-i", str(video),
                 "-vf", f"select='gt(scene,0.3)',showinfo,scale=768:-2", "-vsync", "vfr",
                 "-frames:v", str(count), out_pat],
                timeout=90, check=True, stderr=subprocess.PIPE, text=True,
            )
            times = re.findall(r"pts_time:\s*([-+0-9.eE]+)", decoded.stderr)
            found = sorted(tmp.glob("scene_*.jpg"))
            if found and len(times) >= len(found):
                for i, file in enumerate(found):
                    at = lo + float(times[i])
                    shots.append((at, file))
                return duration, shots, tmp
        # Single-pass batch extraction for typical clips avoids spawning N separate ffmpeg processes.
        if count >= 2 and span <= max(120.0, count * 15.0):
            rate = count / span
            subprocess.run(
                ["ffmpeg", "-v", "error", "-ss", f"{lo:.2f}", "-t", f"{span:.2f}", "-i", str(video),
                 "-vf", f"fps={rate:.6f},scale=768:-2", "-frames:v", str(count), str(tmp / "batch_%03d.jpg")],
                timeout=90, check=True,
            )
            found = sorted(tmp.glob("batch_*.jpg"))[:count]
            if found:
                for i, file in enumerate(found):
                    at = lo + span * (i + 0.5) / len(found)
                    shots.append((at, file))
                return duration, shots, tmp
        for i in range(count):
            at = lo + span * (i + 0.5) / count
            file = tmp / f"{i:03d}.jpg"
            subprocess.run(
                ["ffmpeg", "-v", "error", "-ss", f"{at:.2f}", "-i", str(video), "-frames:v", "1",
                 "-vf", "scale=768:-2", str(file)],
                timeout=60, check=True,
            )
            shots.append((at, file))
        return duration, shots, tmp

    def audio_samples(self, file, seconds=60, start=0):
        raw = subprocess.run(
            ["ffmpeg", "-v", "error", "-ss", str(start), "-i", str(file), "-t", str(seconds), "-ac", "1", "-ar", "16000",
             "-f", "f32le", "-"],
            capture_output=True, timeout=120, check=True,
        ).stdout
        return raw

    def watch_video(self, path, question="Describe what happens frame by frame.", frames=8,
                    mode="uniform", start_sec=0.0, end_sec=None, dedupe=False,
                    include_telemetry=False, contact_sheet=False):
        video = self.path(path)
        if not self.media and not include_telemetry:
            return "No vision model configured (start with --vision-model)."
        n_frames = max(2, min(int(frames), 32))
        duration, shots, tmp = self.frames(video, n_frames, mode=mode, start_sec=start_sec, end_sec=end_sec)
        timed_raw = []
        sheet_path = None
        telemetry = None
        ctx = self.budget.heavy_job("vision") if self.media else nullcontext()
        with ctx:
            try:
                notes = []
                prev_sig = None
                for at, f in shots:
                    raw = f.read_bytes()
                    if include_telemetry or contact_sheet:
                        timed_raw.append((at, raw))
                    if not self.media:
                        continue
                    if dedupe:
                        try:
                            from PIL import Image
                            sig = np.asarray(Image.open(BytesIO(raw)).convert("L").resize((16, 16)), dtype=np.float32)
                            if prev_sig is not None and float(np.mean(np.abs(sig - prev_sig))) < 2.0:
                                notes.append(f"[{_fmt_ts(at)}] (unchanged from previous frame)")
                                continue
                            prev_sig = sig
                        except Exception:
                            prev_sig = None
                    notes.append(f"[{_fmt_ts(at)}] {self.media.describe(raw, question)['text']}")
            finally:
                shutil.rmtree(tmp, ignore_errors=True)
            audio_arr = None
            speech = ""
            if getattr(self.media, "speech", None) or include_telemetry:
                try:
                    start = max(0., float(start_sec or 0))
                    end = min(duration, float(end_sec) if end_sec is not None else duration, start+60)
                    if end > start:
                        raw = self.audio_samples(video, end-start, start)
                        if include_telemetry and raw:
                            audio_arr = np.frombuffer(raw, dtype="<f4").copy()
                        if getattr(self.media, "speech", None):
                            self.budget.touch_model("speech")
                            speech = f"\nSpeech [{_fmt_ts(start)}–{_fmt_ts(end)}]: " + self.media.transcribe(raw)["text"]
                except Exception as exc:
                    if getattr(self.media, "speech", None):
                        speech = f"\n(No speech transcribed: {exc})"
        if contact_sheet and timed_raw:
            import director
            sheet_png = director.build_contact_sheet(timed_raw)
            sheet_path = self.out / f"sheet-{uuid.uuid4().hex[:12]}.png"
            sheet_path.write_bytes(sheet_png)
        if include_telemetry and timed_raw:
            import director
            telemetry = director.analyze_video_frames(timed_raw, duration=duration, audio_samples=audio_arr, audio_sr=16000)
            self.last_report = dict(
                kind="video_analysis", file=str(video), telemetry=telemetry,
                contact_sheet=str(sheet_path) if sheet_path else None,
            )
            if not notes:
                notes = [
                    f"[Scene {sc['scene']} {_fmt_ts(sc['start_sec'])}–{_fmt_ts(sc['end_sec'])}] "
                    f"motion={sc['motion']} brightness={sc['avg_brightness']} color={sc['dominant_color']} "
                    f"sharpest={_fmt_ts(sc['sharpest_timestamp'])}"
                    for sc in telemetry["scenes"]
                ]
        extra = f"\nContact sheet: {sheet_path}" if sheet_path else ""
        return f"Video ({duration:.1f}s, {len(notes)} frames, mode={mode}):\n" + "\n".join(notes) + speech + extra

    def inspect_frame(self, path, timestamp_sec, question="Describe every detail and visible text in this frame."):
        video = self.path(path)
        if not self.media:
            return "No vision model configured (start with --vision-model)."
        if not shutil.which("ffmpeg"):
            raise RuntimeError("Install ffmpeg to inspect video frames.")
        at = max(0.0, float(timestamp_sec))
        tmp = Path(tempfile.mkdtemp())
        frame_file = tmp / "frame.jpg"
        try:
            subprocess.run(
                ["ffmpeg", "-v", "error", "-ss", f"{at:.2f}", "-i", str(video), "-frames:v", "1",
                 "-vf", "scale=1024:-2", str(frame_file)],
                timeout=60, check=True,
            )
            with self.budget.heavy_job("vision"):
                desc = self.media.describe(frame_file.read_bytes(), question)["text"]
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
        return f"Frame at {_fmt_ts(at)}: {desc}"

    def transcribe(self, path):
        if not self.media or not getattr(self.media, "speech", None):
            return "No speech model configured (start with --speech-model)."
        raw = self.audio_samples(self.path(path))
        with self.budget.heavy_job("speech"):
            return self.media.transcribe(raw)["text"]

    def _cache_speech(self, key, suffix, data):
        if len(data) > _SPEECH_CACHE_ITEM_CAP:
            return
        with self._tts_lock:
            old = self._speech_cache.pop(key, None)
            if old is not None:
                self._speech_cache_bytes -= len(old[1])
            self._speech_cache[key] = (suffix, data)
            self._speech_cache_bytes += len(data)
            while (len(self._speech_cache) > _SPEECH_CACHE_MAX_ITEMS
                   or self._speech_cache_bytes > _SPEECH_CACHE_MAX_BYTES):
                _, (_, dropped) = self._speech_cache.popitem(last=False)
                self._speech_cache_bytes -= len(dropped)

    def speak(self, text, voice=None, play=False, speed=1.0):
        if type(speed) not in (int, float) or not .5 <= speed <= 2:
            raise ValueError("Choose a speech speed between 0.5 and 2.")
        if not 0 < len(text) <= 4000:
            raise ValueError("Speak between 1 and 4,000 characters.")
        chosen = voice or self.voice
        cache_key = hashlib.sha256(f"{chosen}\0{float(speed):.3f}\0{text}".encode("utf-8")).hexdigest()
        with self._tts_lock:
            cached = self._speech_cache.get(cache_key)
            if cached is not None:
                self._speech_cache.move_to_end(cache_key)
        if cached is not None:
            suffix, data = cached
            file = self.out / f"speech-{uuid.uuid4().hex}{suffix}"
            file.write_bytes(data)
            if play:
                _play_audio(file)
            return f"Saved speech to {file}"
        file = self.out / f"speech-{uuid.uuid4().hex}.wav"
        try:
            pipe = self._get_kokoro(_kokoro_lang(chosen))
            import soundfile
            with _inference_ctx():
                chunks = [np.asarray(a, dtype=np.float32) for _, _, a in pipe(text, voice=chosen, speed=speed)
                          if a is not None and len(a)]
            if not chunks:
                raise ValueError("Speech generator returned unusable audio")
            audio = _prepare_waveform(chunks[0] if len(chunks) == 1 else np.concatenate(chunks), sample_rate=24000)
            try:
                soundfile.write(file, audio, 24000, subtype="PCM_16")
            except TypeError:
                soundfile.write(file, audio, 24000)
        except ImportError:
            if shutil.which("say"):
                file = file.with_suffix(".aiff")
                cmd = ["say", "-o", str(file), "-r", str(round(175*speed))]
                if chosen and chosen != "af_heart":
                    cmd += ["-v", chosen]
                subprocess.run(cmd, input=text, text=True, check=True, timeout=120)
            elif shutil.which("espeak-ng"):
                subprocess.run(["espeak-ng", "-s", str(round(175*speed)), "-w", str(file), "--stdin"], input=text, text=True, check=True, timeout=120)
            else:
                raise RuntimeError("Install kokoro (pip install kokoro soundfile) for speech output.")
        self._cache_speech(cache_key, file.suffix, file.read_bytes())
        if play:
            _play_audio(file)
        return f"Saved speech to {file}"

    def speak_stream(self, text, voice=None, speed=1.0):
        """Yield (sample_rate, float32_chunk) incrementally as speech chunks are synthesized."""
        if type(speed) not in (int, float) or not .5 <= speed <= 2:
            raise ValueError("Choose a speech speed between 0.5 and 2.")
        if not 0 < len(text) <= 4000:
            raise ValueError("Speak between 1 and 4,000 characters.")
        chosen = voice or self.voice
        try:
            pipe = self._get_kokoro(_kokoro_lang(chosen))
            with _inference_ctx():
                for _, _, chunk in pipe(text, voice=chosen, speed=speed):
                    if chunk is not None and len(chunk):
                        yield 24000, _prepare_waveform(chunk, sample_rate=24000)
            return
        except ImportError:
            pass
        parts = [p.strip() for p in re.split(r"(?<=[.!?])\s+", text) if p.strip()] or [text]
        for part in parts:
            saved = self.speak(part, voice=chosen, play=False, speed=speed)
            path = Path(saved.removeprefix("Saved speech to ").strip())
            try:
                if path.suffix.lower() == ".wav":
                    with wave.open(str(path), "rb") as wf:
                        rate = wf.getframerate()
                        raw = wf.readframes(wf.getnframes())
                        width = wf.getsampwidth()
                        if width == 2:
                            samples = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
                        else:
                            samples = np.frombuffer(raw, dtype="<f4").copy()
                        yield rate, samples
            finally:
                path.unlink(missing_ok=True)

    def draw(self, prompt, width=768, height=768, seed=None, negative_prompt=None, retries=2, auto_fix=True,
             low_memory=False, aspect=None):
        import director
        if BLOCKED_IMAGE.search(str(prompt or "")):
            return "Refused: that image request is not allowed."
        aspect_presets = {
            "1:1": (768, 768), "16:9": (896, 512), "9:16": (512, 896),
            "4:3": (768, 576), "3:4": (576, 768), "21:9": (1024, 448),
        }
        if aspect and str(aspect).strip() in aspect_presets:
            width, height = aspect_presets[str(aspect).strip()]
        if auto_fix:
            spec = director.build_visual_spec(prompt, brain=self.brain, negative_prompt=negative_prompt)
            if BLOCKED_IMAGE.search(spec["corrected"]) or BLOCKED_IMAGE.search(spec["enhanced"]):
                return "Refused: that image request is not allowed."
        else:
            spec = dict(original=prompt, corrected=prompt, enhanced=prompt,
                        negative_prompt=negative_prompt, fixes=[], entities={})
        maker = self.painter or self.artist
        if maker is None:
            return "No image model configured (start with --art-model)."

        model_kind = "flux" if isinstance(maker, Flux) else "sd15"
        min_dim = 256 if (maker is self.artist and int(width) >= 256 and int(height) >= 256) else 128

        with self.budget.heavy_job("image", required_mib=MODEL_ESTIMATES_MIB[model_kind]):
            img_plan = self.budget.recommend_image_settings(
                width=width, height=height, retries=retries, low_memory=low_memory,
                min_size=min_dim, model_kind=model_kind,
            )
            if isinstance(maker, Flux) and maker.pipe is None and img_plan["offload"] in ("sequential", "model"):
                maker.offload = img_plan["offload"]
            eff_w, eff_h = img_plan["width"], img_plan["height"]
            eff_retries = img_plan["retries"]
            qa_media = None if img_plan["skip_vlm_critique"] else self.media

            def _render_once(render_prompt, render_seed, neg_override=None, rw=None, rh=None):
                neg = neg_override if neg_override is not None else spec["negative_prompt"]
                cur_w = eff_w if rw is None else rw
                cur_h = eff_h if rh is None else rh
                try:
                    return maker.render(render_prompt, width=cur_w, height=cur_h, seed=render_seed,
                                        negative_prompt=neg)
                except TypeError:
                    return maker.render(render_prompt)

            try:
                best_png = _render_once(spec["enhanced"], seed)
            except RuntimeError as exc:
                if not _is_oom_error(exc):
                    raise
                self.budget.handle_oom()
                eff_w, eff_h = clamp_dimensions(eff_w, eff_h, 512, 512, min_size=min_dim, multiple=8)
                eff_retries = 0
                qa_media = None
                img_plan = dict(img_plan, width=eff_w, height=eff_h, retries=0,
                                skip_vlm_critique=True, oom_recovered=True)
                if isinstance(maker, Flux):
                    maker.offload = "sequential"
                best_png = _render_once(spec["enhanced"], seed, rw=eff_w, rh=eff_h)

            best_qa = director.analyze_image(best_png, spec=spec, media=qa_media)
            seed_offsets = (97, 193, 307)
            for attempt in range(max(0, int(eff_retries))):
                if best_qa["ok"]:
                    break
                fixes_hint = []
                neg_extra = []
                issues = best_qa["issues"]
                if any(k in issues for k in ("underexposed", "overexposed", "blown_highlights")):
                    fixes_hint.append("well-lit balanced exposure, natural dynamic range")
                if "flat_low_contrast" in issues or "blurry_or_blank" in issues:
                    fixes_hint.append("crisp sharp details, clear contrast")
                if "high_frequency_noise" in issues:
                    fixes_hint.append("clean coherent smooth surfaces")
                    neg_extra.append("grainy static, noise artifacts, corrupted pixels")
                if "color_mismatch" in issues:
                    fixes_hint.append("pure monochrome black and white grayscale")
                if "desaturated_color_mismatch" in issues:
                    fixes_hint.append("rich vivid natural colors")
                if "semantic_mismatch" in issues or "spatial_layout_mismatch" in issues:
                    fixes_hint.append(f"clearly showing {spec['entities'].get('subject', spec['corrected'])[:120]}")
                extra = ", ".join(fixes_hint) or "crisp sharp details, balanced lighting"
                refined = (spec["enhanced"] + ", " + extra)[:580]
                neg_used = spec["negative_prompt"]
                if neg_extra:
                    neg_used = ", ".join(p for p in (neg_used, *neg_extra) if p)[:580]
                offset = seed_offsets[attempt] if attempt < len(seed_offsets) else (attempt + 1) * 97
                retry_seed = (0 if seed is None else int(seed)) + offset
                try:
                    cand_png = _render_once(refined, retry_seed, neg_override=neg_used)
                except RuntimeError as exc:
                    if _is_oom_error(exc):
                        self.budget.handle_oom()
                        break
                    raise
                if cand_png != best_png:
                    cand_qa = director.analyze_image(cand_png, spec=spec, media=qa_media)
                    if cand_qa["score"] > best_qa["score"]:
                        best_png, best_qa = cand_png, cand_qa

        from PIL import Image, PngImagePlugin
        info = PngImagePlugin.PngInfo()
        info.add_text("Description", "AI-generated by Vidya: " + spec["corrected"][:300])
        info.add_text("OriginalPrompt", str(spec["original"])[:300])
        info.add_text("CorrectedPrompt", str(spec["corrected"])[:300])
        info.add_text("QualityScore", str(best_qa["score"]))
        file = self.out / f"image-{uuid.uuid4().hex}.png"
        Image.open(BytesIO(best_png)).save(file, pnginfo=info)
        self.last_report = dict(kind="image", file=str(file), spec=spec, quality=best_qa, budget=img_plan)
        return f"Saved image to {file}"

    def edit_image(self, path, operation, width=None, height=None, grayscale=False, rotate=0,
                   prompt=None, preset="cinematic", box=None, extra_paths=None):
        src = self.path(path)
        from PIL import Image, ImageDraw, ImageEnhance, ImageFilter, ImageOps
        img = ImageOps.exif_transpose(Image.open(src)).convert("RGB")
        op = str(operation).lower().strip()
        if op == "resize" and (width or height):
            w = int(width or img.width)
            h = int(height or img.height)
            img = img.resize((max(16, min(w, 4096)), max(16, min(h, 4096))))
        elif op == "crop":
            if box and len(box) == 4:
                x1, y1, x2, y2 = [int(v) for v in box]
                x1 = max(0, min(x1, img.width - 1))
                y1 = max(0, min(y1, img.height - 1))
                x2 = max(x1 + 1, min(x2, img.width))
                y2 = max(y1 + 1, min(y2, img.height))
                img = img.crop((x1, y1, x2, y2))
            else:
                tw = max(16, min(int(width or img.width // 2), img.width))
                th = max(16, min(int(height or img.height // 2), img.height))
                x0 = (img.width - tw) // 2
                y0 = (img.height - th) // 2
                img = img.crop((x0, y0, x0 + tw, y0 + th))
        elif op == "rotate" and rotate:
            img = img.rotate(float(rotate), expand=True)
        elif op == "grayscale" or grayscale:
            img = ImageOps.grayscale(img).convert("RGB")
        elif op == "autocontrast":
            img = ImageOps.autocontrast(img)
        elif op == "flip_horizontal":
            img = ImageOps.mirror(img)
        elif op == "sharpen":
            img = img.filter(ImageFilter.UnsharpMask(radius=1.6, percent=140, threshold=2))
        elif op == "enhance":
            img = ImageOps.autocontrast(img, cutoff=1)
            img = ImageEnhance.Color(img).enhance(1.08)
            img = img.filter(ImageFilter.UnsharpMask(radius=1.2, percent=115, threshold=3))
        elif op == "color_grade":
            arr = np.asarray(img, dtype=np.float32) / 255.0
            mode = str(preset or "cinematic").lower().strip()
            if mode == "noir":
                luma = 0.2126 * arr[:, :, 0] + 0.7152 * arr[:, :, 1] + 0.0722 * arr[:, :, 2]
                luma = np.clip((luma - 0.5) * 1.35 + 0.5, 0.0, 1.0)
                arr = np.stack([luma, luma, luma], axis=-1)
            elif mode == "warm":
                arr[:, :, 0] = np.clip(arr[:, :, 0] * 1.08 + 0.02, 0.0, 1.0)
                arr[:, :, 1] = np.clip(arr[:, :, 1] * 1.02, 0.0, 1.0)
                arr[:, :, 2] = np.clip(arr[:, :, 2] * 0.90, 0.0, 1.0)
            elif mode == "cool":
                arr[:, :, 0] = np.clip(arr[:, :, 0] * 0.91, 0.0, 1.0)
                arr[:, :, 1] = np.clip(arr[:, :, 1] * 1.01, 0.0, 1.0)
                arr[:, :, 2] = np.clip(arr[:, :, 2] * 1.10 + 0.02, 0.0, 1.0)
            else:
                # Cinematic teal shadows + warm highlights with gentle S-curve contrast
                luma = 0.2126 * arr[:, :, 0] + 0.7152 * arr[:, :, 1] + 0.0722 * arr[:, :, 2]
                arr = np.clip((arr - 0.5) * 1.12 + 0.5, 0.0, 1.0)
                arr[:, :, 0] = np.clip(arr[:, :, 0] + 0.05 * luma - 0.02 * (1.0 - luma), 0.0, 1.0)
                arr[:, :, 2] = np.clip(arr[:, :, 2] + 0.05 * (1.0 - luma) - 0.02 * luma, 0.0, 1.0)
            img = Image.fromarray(np.clip(arr * 255.0, 0, 255).astype(np.uint8), mode="RGB")
        elif op == "remove_background":
            arr = np.asarray(img, dtype=np.float32)
            # Sample image border pixels to estimate the backdrop color and build a soft alpha matte.
            border = np.concatenate([arr[0, :, :], arr[-1, :, :], arr[:, 0, :], arr[:, -1, :]], axis=0)
            bg = np.median(border, axis=0)
            dist = np.linalg.norm(arr - bg[None, None, :], axis=2)
            alpha = np.clip((dist - 22.0) / 28.0, 0.0, 1.0)
            rgba = np.dstack([arr.astype(np.uint8), (alpha * 255.0).astype(np.uint8)])
            img = Image.fromarray(rgba, mode="RGBA")
        elif op == "overlay_text":
            caption = str(prompt or "Vidya").strip()[:160]
            rgba = img.convert("RGBA")
            bar_h = max(36, int(rgba.height * 0.14))
            overlay = Image.new("RGBA", rgba.size, (0, 0, 0, 0))
            d = ImageDraw.Draw(overlay)
            d.rectangle([0, rgba.height - bar_h, rgba.width, rgba.height], fill=(10, 14, 24, 196))
            d.text((16, rgba.height - bar_h + max(8, (bar_h - 14) // 2)), caption, fill=(248, 250, 252, 255))
            img = Image.alpha_composite(rgba, overlay).convert("RGB")
        elif op == "vignette":
            arr = np.asarray(img, dtype=np.float32)
            h_i, w_i = arr.shape[:2]
            yy, xx = np.mgrid[0:h_i, 0:w_i]
            nx = (xx - w_i * 0.5) / max(1.0, w_i * 0.5)
            ny = (yy - h_i * 0.5) / max(1.0, h_i * 0.5)
            rad = np.sqrt(nx * nx + ny * ny)
            mask = np.clip(1.0 - 0.55 * np.maximum(0.0, rad - 0.45) ** 1.6, 0.25, 1.0)
            img = Image.fromarray(np.clip(arr * mask[:, :, None], 0, 255).astype(np.uint8), mode="RGB")
        elif op == "pixelate":
            block = max(4, min(64, int(width or 12)))
            small = img.resize((max(4, img.width // block), max(4, img.height // block)), Image.Resampling.BILINEAR)
            img = small.resize((img.width, img.height), Image.Resampling.NEAREST)
        elif op == "collage":
            items = [img]
            for extra in list(extra_paths or [])[:8]:
                items.append(ImageOps.exif_transpose(Image.open(self.path(extra))).convert("RGB"))
            cols = max(1, min(3, math.ceil(math.sqrt(len(items)))))
            rows = (len(items) + cols - 1) // cols
            tw = max(64, min(1024, int(width or 320)))
            th = max(64, min(1024, int(height or 240)))
            pad = 8
            canvas = Image.new("RGB", (cols * tw + (cols + 1) * pad, rows * th + (rows + 1) * pad), (15, 23, 42))
            for idx, tile in enumerate(items):
                r_i, c_i = divmod(idx, cols)
                canvas.paste(ImageOps.fit(tile, (tw, th)), (pad + c_i * (tw + pad), pad + r_i * (th + pad)))
            img = canvas
        elif op == "restyle":
            import director
            req = str(prompt or "").strip()
            if not req:
                raise ValueError("Pass a prompt describing the restyle.")
            spec = director.build_visual_spec(req, brain=self.brain)
            if BLOCKED_IMAGE.search(req) or BLOCKED_IMAGE.search(spec["corrected"]):
                return "Refused: that image edit request is not allowed."
            maker = self.painter or self.artist
            if maker is not None and hasattr(maker, "img2img"):
                buf = BytesIO()
                img.save(buf, format="PNG")
                with self.budget.heavy_job("image"):
                    out_png = maker.img2img(buf.getvalue(), spec["enhanced"], negative_prompt=spec["negative_prompt"])
                img = Image.open(BytesIO(out_png)).convert("RGB")
            else:
                low = spec["corrected"].lower()
                if any(k in low for k in ("noir", "monochrome", "black and white")):
                    img = ImageOps.autocontrast(ImageOps.grayscale(img).convert("RGB"), cutoff=1)
                elif any(k in low for k in ("sketch", "line art", "pencil")):
                    img = ImageOps.invert(img.convert("L").filter(ImageFilter.FIND_EDGES)).convert("RGB")
                else:
                    img = ImageEnhance.Color(ImageOps.autocontrast(img, cutoff=1)).enhance(1.15)
        else:
            raise ValueError(
                "Supported edit operations: resize, crop, rotate, grayscale, autocontrast, "
                "flip_horizontal, sharpen, enhance, color_grade, remove_background, overlay_text, "
                "vignette, pixelate, collage, restyle."
            )
        file = self.out / f"edited-{uuid.uuid4().hex[:12]}.png"
        img.save(file, format="PNG")
        return f"Saved edited image to {file} ({img.width}x{img.height})"

    def generate_video(self, prompt, seconds=4, fps=16, image_path=None, narration=None, width=768, height=512,
                       image_paths=None, seed=None, consistent=True, ambience=False, captions=False, pace="auto",
                       low_memory=False):
        import director
        if BLOCKED_IMAGE.search(str(prompt or "")):
            return "Refused: that video request is not allowed."
        if type(fps) is not int or not 1 <= fps <= 60:
            raise ValueError("Use 1–60 frames per second")
        if any(type(n) is not int or n % 8 or not 128 <= n <= 1920 for n in (width, height)):
            raise ValueError("Use dimensions divisible by eight from 128 to 1920")
        secs = max(1, min(int(seconds), director.MAX_VIDEO_SECONDS))
        story = director.plan_story(prompt, seconds=secs, brain=self.brain, seed=seed, narration=narration, pace=pace)
        if BLOCKED_IMAGE.search(story["corrected"]) or any(BLOCKED_IMAGE.search(s["prompt"]) for s in story["shots"]):
            return "Refused: that video request is not allowed."
        out_file = self.out / f"video-{uuid.uuid4().hex}.mp4"

        audio_file = None
        temp_files = []
        temp_keyframes = []
        consistency = None
        captions_file = None
        with self.budget.heavy_job("video", required_mib=MODEL_ESTIMATES_MIB["video"]):
            has_sb = bool((image_paths or image_path or self.painter or self.artist) and shutil.which("ffmpeg"))
            vid_plan = self.budget.recommend_video_settings(
                width=width, height=height, seconds=secs, fps=fps, low_memory=low_memory,
                has_video_gen=(self.video_gen is not None), has_storyboard_fallback=has_sb,
            )
            eff_w, eff_h = vid_plan["width"], vid_plan["height"]
            eff_fps = vid_plan["fps"]
            max_allowed_secs = min(director.MAX_VIDEO_SECONDS, vid_plan["max_seconds"])
            secs = min(secs, max_allowed_secs)
            if secs != story["seconds"] or vid_plan["max_shot_seconds"] < 4:
                story = director.plan_story(
                    prompt, seconds=secs, brain=self.brain,
                    max_shot_seconds=vid_plan["max_shot_seconds"],
                    seed=seed, narration=narration, pace=pace,
                )
                if BLOCKED_IMAGE.search(story["corrected"]) or any(BLOCKED_IMAGE.search(s["prompt"]) for s in story["shots"]):
                    return "Refused: that video request is not allowed."

            try:
                if narration:
                    narr_text = story["narration"] or narration
                    spoken = self.speak(narr_text)
                    if spoken.startswith("Saved speech to "):
                        audio_file = Path(spoken.removeprefix("Saved speech to ").strip())
                        temp_files.append(audio_file)
                        audio_dur = _audio_duration_seconds(audio_file)
                        if audio_dur > max_allowed_secs:
                            secs = max_allowed_secs
                            story = director.plan_story(
                                prompt, seconds=secs, brain=self.brain,
                                max_shot_seconds=vid_plan["max_shot_seconds"],
                                seed=seed, narration=narration, pace=pace,
                            )
                            fit_speed = min(2.0, max(1.05, round(audio_dur / max(1.0, max_allowed_secs - 0.4), 2)))
                            audio_file.unlink(missing_ok=True)
                            spoken2 = self.speak(narr_text, speed=fit_speed)
                            if spoken2.startswith("Saved speech to "):
                                audio_file = Path(spoken2.removeprefix("Saved speech to ").strip())
                                temp_files.append(audio_file)
                            else:
                                audio_file = None
                        elif audio_dur > secs:
                            secs = min(max_allowed_secs, max(secs, math.ceil(audio_dur)))
                            story = director.plan_story(
                                prompt, seconds=secs, brain=self.brain,
                                max_shot_seconds=vid_plan["max_shot_seconds"],
                                seed=seed, narration=narration, pace=pace,
                            )

                if ambience:
                    bg = director.synthesize_soundscape(story, secs, sample_rate=24000, seed=story["base_seed"])
                    if audio_file is not None and audio_file.exists():
                        voice_samples = _load_mono_audio(audio_file, sample_rate=24000)
                        mixed = director.mix_audio_tracks(voice_samples, bg, sample_rate=24000, duck_db=-11.0)
                    else:
                        mixed = bg
                    master_wav = _write_mono_wav(self.out / f"mix-{uuid.uuid4().hex}.wav", mixed, sample_rate=24000)
                    temp_files.append(master_wav)
                    audio_file = master_wav

                # 1. Native local video diffusion backend (Wan / CogVideoX / LTX-Video / SVD)
                if self.video_gen is not None and not vid_plan["prefer_storyboard"]:
                    ref_bytes = self.path(image_path).read_bytes() if image_path else None
                    if (isinstance(self.video_gen, LocalVideoGen) and self.video_gen.pipe is None
                            and vid_plan["offload"] in ("sequential", "model")):
                        self.video_gen.offload = vid_plan["offload"]

                    def _run_diffusion(rw, rh, rfps, rsteps):
                        extra_steps = dict(steps=rsteps) if (rsteps is not None and isinstance(self.video_gen, LocalVideoGen)) else {}
                        if consistent and len(story["shots"]) > 1 and hasattr(self.video_gen, "render_story"):
                            self.video_gen.render_story(
                                story, out_file, fps=rfps, image=ref_bytes, width=rw, height=rh,
                                audio_file=audio_file, **extra_steps,
                            )
                            return getattr(self.video_gen, "last_consistency", None)
                        if hasattr(self.video_gen, "render_to_file"):
                            self.video_gen.render_to_file(
                                story["shots"][0]["prompt"], out_file, seconds=secs, fps=rfps, image=ref_bytes,
                                width=rw, height=rh, audio_file=audio_file, seed=story["base_seed"], **extra_steps,
                            )
                            return None
                        mp4_bytes = self.video_gen.render(story["shots"][0]["prompt"], seconds=secs, fps=rfps,
                                                          image=ref_bytes, width=rw, height=rh)
                        if audio_file is not None:
                            with tempfile.TemporaryDirectory() as tmp:
                                silent = Path(tmp) / "silent.mp4"
                                silent.write_bytes(mp4_bytes)
                                subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(silent), "-i", str(audio_file),
                                                "-map", "0:v:0", "-map", "1:a:0", "-c:v", "copy", "-movflags", "+faststart",
                                                "-c:a", "aac", "-af", "apad", "-shortest", str(out_file)],
                                               check=True, timeout=180)
                        else:
                            out_file.write_bytes(mp4_bytes)
                        return None

                    fell_back_to_storyboard = False
                    try:
                        consistency = _run_diffusion(eff_w, eff_h, eff_fps, vid_plan["steps"])
                    except RuntimeError as exc:
                        if not _is_oom_error(exc):
                            raise
                        self.budget.handle_oom()
                        if has_sb:
                            vid_plan = dict(vid_plan, prefer_storyboard=True, oom_recovered=True)
                            fell_back_to_storyboard = True
                        else:
                            eff_w, eff_h = clamp_dimensions(eff_w, eff_h, 448, 256, min_size=128, multiple=8)
                            eff_fps = min(eff_fps, 8)
                            vid_plan = dict(vid_plan, width=eff_w, height=eff_h, fps=eff_fps, oom_recovered=True)
                            if isinstance(self.video_gen, LocalVideoGen):
                                self.video_gen.offload = "sequential"
                            consistency = _run_diffusion(eff_w, eff_h, eff_fps, 12)

                    if not fell_back_to_storyboard:
                        if captions:
                            captions_file = out_file.with_suffix(".vtt")
                            captions_file.write_text(director.build_webvtt(story, total_seconds=secs), encoding="utf-8")
                        self.last_report = dict(
                            kind="video", file=str(out_file), story=story, consistency=consistency,
                            ambience=bool(ambience), captions_file=str(captions_file) if captions_file else None,
                            budget=vid_plan,
                        )
                        return f"Saved generated video to {out_file}"

                # 2. Storyboard / Ken Burns composer using image_paths, image_path, or coherent multi-beat keyframes
                if not shutil.which("ffmpeg"):
                    return "No video model configured and ffmpeg is not installed. Configure --video-model or install ffmpeg."
                imgs = []
                kf_arrays = []
                if image_paths:
                    imgs = [self.path(p) for p in list(image_paths)[:8]]
                elif image_path:
                    imgs = [self.path(image_path)]
                elif (self.painter or self.artist) is not None:
                    shot_list = story["shots"] if consistent else story["shots"][:1]
                    from PIL import Image
                    ref_img = None
                    for idx, shot in enumerate(shot_list):
                        saved = self.draw(shot["prompt"], width=eff_w, height=eff_h,
                                          seed=shot["seed"], negative_prompt=story["negative_prompt"],
                                          retries=1, auto_fix=False, low_memory=low_memory)
                        if saved.startswith("Saved image to "):
                            kf = Path(saved.removeprefix("Saved image to ").strip())
                            loaded = Image.open(kf).convert("RGB")
                            if idx == 0:
                                ref_img = loaded
                                kf_arrays.append(np.asarray(loaded, dtype=np.uint8))
                            elif ref_img is not None:
                                matched = director.match_color_palette(loaded, ref_img, strength=0.65)
                                matched.save(kf, format="PNG")
                                kf_arrays.append(np.asarray(matched, dtype=np.uint8))
                            imgs.append(kf)
                            if idx > 0:
                                temp_keyframes.append(kf)
                    if kf_arrays:
                        consistency = director.evaluate_video_consistency(kf_arrays)
                if not imgs:
                    return "No video model configured (pass --video-model, --art-model, or an input image_path)."

                enc = _h264_encoder_args()
                if len(imgs) == 1:
                    total_frames = secs * eff_fps
                    cam = story["shots"][0]["camera"] if story["shots"] else "zoom_in"
                    vf = (f"scale={eff_w}:{eff_h}:force_original_aspect_ratio=increase,crop={eff_w}:{eff_h},"
                          f"{_camera_zoompan(cam, total_frames, eff_w, eff_h, eff_fps)},format=yuv420p")
                    cmd = ["ffmpeg", "-v", "error", "-y", "-i", str(imgs[0])]
                    if audio_file is not None:
                        cmd += ["-i", str(audio_file)]
                    cmd += ["-vf", vf, "-t", str(secs), *enc, "-pix_fmt", "yuv420p", "-movflags", "+faststart"]
                    if audio_file is not None:
                        cmd += ["-c:a", "aac", "-af", "apad", "-shortest"]
                    cmd.append(str(out_file))
                else:
                    cmd = ["ffmpeg", "-v", "error", "-y"]
                    for img in imgs:
                        cmd += ["-i", str(img)]
                    if audio_file is not None:
                        cmd += ["-i", str(audio_file)]
                    if len(story["shots"]) == len(imgs):
                        shot_secs = [float(s["seconds"]) for s in story["shots"]]
                        cameras = [s["camera"] for s in story["shots"]]
                        transitions = [s.get("transition", "fade") for s in story["shots"]]
                    else:
                        even = secs / float(len(imgs))
                        shot_secs = [even] * len(imgs)
                        cam_cycle = ("zoom_in", "pan_right", "dolly_diagonal", "zoom_out")
                        cameras = [cam_cycle[i % len(cam_cycle)] for i in range(len(imgs))]
                        transitions = ["fade"] * len(imgs)
                    fade = 0.35 if min(shot_secs) >= 1.0 else 0.0
                    filters = []
                    for idx, (s_dur, cam) in enumerate(zip(shot_secs, cameras)):
                        padded_dur = s_dur + (fade if idx < len(imgs) - 1 else 0.0)
                        shot_frames = max(1, round(padded_dur * eff_fps))
                        filters.append(
                            f"[{idx}:v]scale={eff_w}:{eff_h}:force_original_aspect_ratio=increase,crop={eff_w}:{eff_h},"
                            f"{_camera_zoompan(cam, shot_frames, eff_w, eff_h, eff_fps)},format=yuv420p,settb=AVTB[v{idx}]"
                        )
                    if fade > 0.0:
                        prev_label = "v0"
                        offset = 0.0
                        for idx in range(1, len(imgs)):
                            offset += shot_secs[idx - 1]
                            out_label = "v" if idx == len(imgs) - 1 else f"xf{idx}"
                            trans = transitions[idx - 1] if transitions[idx - 1] in ("fade", "smoothleft", "smoothright") else "fade"
                            filters.append(
                                f"[{prev_label}][v{idx}]xfade=transition={trans}:duration={fade:.2f}:offset={offset:.2f}[{out_label}]"
                            )
                            prev_label = out_label
                    else:
                        concat_in = "".join(f"[v{i}]" for i in range(len(imgs)))
                        filters.append(f"{concat_in}concat=n={len(imgs)}:v=1:a=0,format=yuv420p[v]")
                    cmd += ["-filter_complex", ";".join(filters), "-map", "[v]"]
                    if audio_file is not None:
                        cmd += ["-map", f"{len(imgs)}:a:0", "-c:a", "aac", "-af", "apad", "-shortest"]
                    cmd += ["-t", str(secs), *enc, "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(out_file)]
                subprocess.run(cmd, check=True, timeout=180)
                if captions:
                    captions_file = out_file.with_suffix(".vtt")
                    captions_file.write_text(director.build_webvtt(story, total_seconds=secs), encoding="utf-8")
                self.last_report = dict(
                    kind="video", file=str(out_file), story=story, consistency=consistency,
                    ambience=bool(ambience), captions_file=str(captions_file) if captions_file else None,
                    budget=vid_plan,
                )
                return f"Saved generated video to {out_file}"
            finally:
                for tf in temp_files:
                    tf.unlink(missing_ok=True)
                for kf in temp_keyframes:
                    kf.unlink(missing_ok=True)

    def analyze_media(self, path, question=None, frames=8, compare_path=None):
        """Universal deep inspector for image, audio, or video files (works offline + enriches with VLM/Whisper)."""
        import director
        src = self.path(path)
        ext = src.suffix.lower()
        img_exts = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".gif"}
        aud_exts = {".wav", ".mp3", ".flac", ".m4a", ".ogg", ".aiff", ".aac"}
        vid_exts = {".mp4", ".mov", ".mkv", ".webm", ".avi", ".m4v"}

        if ext in img_exts:
            raw = src.read_bytes()
            report = dict(modality="image", file=str(src), **director.inspect_image_details(raw))
            if compare_path:
                other = self.path(compare_path).read_bytes()
                report["comparison"] = director.compare_images_perceptual(raw, other)
            if self.media and getattr(self.media, "vision", None):
                with self.budget.heavy_job("vision"):
                    report["vision"] = self.media.describe(raw, question or "Describe this image, layout, and visible text.")["text"]
            self.last_report = report
            return json.dumps(report, ensure_ascii=False, indent=2)

        if ext in aud_exts:
            sr = 24000
            if ext == ".wav":
                try:
                    with wave.open(str(src), "rb") as wf:
                        sr = wf.getframerate() or 24000
                except (wave.Error, OSError):
                    sr = 24000
            samples = _load_mono_audio(src, sample_rate=sr)
            report = dict(modality="audio", file=str(src), **director.analyze_audio_signal(samples, sample_rate=sr))
            if self.media and getattr(self.media, "speech", None):
                try:
                    raw16 = self.audio_samples(src)
                    with self.budget.heavy_job("speech"):
                        report["transcript"] = self.media.transcribe(raw16)["text"]
                except Exception as exc:
                    report["transcript_note"] = str(exc)
            self.last_report = report
            return json.dumps(report, ensure_ascii=False, indent=2)

        if ext in vid_exts:
            n_frames = max(2, min(int(frames), 24))
            duration, shots, tmp = self.frames(src, n_frames, mode="uniform")
            timed = []
            try:
                for at, f in shots:
                    timed.append((at, f.read_bytes()))
            finally:
                shutil.rmtree(tmp, ignore_errors=True)
            audio_arr = None
            transcript = None
            if shutil.which("ffmpeg"):
                try:
                    raw16 = self.audio_samples(src, seconds=min(60, max(1, int(math.ceil(duration)))))
                    if raw16:
                        audio_arr = np.frombuffer(raw16, dtype="<f4").copy()
                        if self.media and getattr(self.media, "speech", None):
                            with self.budget.heavy_job("speech"):
                                transcript = self.media.transcribe(raw16)["text"]
                except Exception:
                    pass
            telemetry = director.analyze_video_frames(timed, duration=duration, audio_samples=audio_arr, audio_sr=16000)
            sheet_file = None
            if timed:
                sheet_file = self.out / f"sheet-{uuid.uuid4().hex[:12]}.png"
                sheet_file.write_bytes(director.build_contact_sheet(timed))
            vlm_notes = None
            if self.media and getattr(self.media, "vision", None) and timed:
                with self.budget.heavy_job("vision"):
                    vlm_notes = [
                        dict(timestamp=round(at, 2), text=self.media.describe(raw, question or "Summarize this frame.")["text"])
                        for at, raw in timed[:6]
                    ]
            report = dict(
                modality="video", file=str(src), contact_sheet=str(sheet_file) if sheet_file else None,
                transcript=transcript, vision_notes=vlm_notes, **telemetry,
            )
            self.last_report = report
            return json.dumps(report, ensure_ascii=False, indent=2)

        raise ValueError(f"Unsupported media file type: {ext or 'unknown'}")

    def generate_audio(self, prompt, kind="music", seconds=6.0, bpm=None, key="C", effect=None, seed=0):
        """Synthesize procedural music tracks, game/UI SFX, or ambient soundscapes to a 24 kHz WAV file."""
        import director
        if BLOCKED_IMAGE.search(str(prompt or "")):
            return "Refused: that audio request is not allowed."
        k = str(kind or "music").lower().strip()
        if k == "sfx":
            fx_name = effect or str(prompt or "coin").strip().split()[0].lower()
            samples = director.synthesize_sfx(fx_name, duration=seconds if seconds != 6.0 else None, sample_rate=24000, seed=seed)
        elif k == "ambience":
            samples = director.synthesize_soundscape(prompt, seconds=max(1.0, min(60.0, float(seconds))), sample_rate=24000, seed=seed)
        else:
            samples = director.synthesize_music(prompt, seconds=max(1.0, min(60.0, float(seconds))),
                                                bpm=bpm, key=key, sample_rate=24000, seed=seed)
        out_file = _write_mono_wav(self.out / f"audio-{k}-{uuid.uuid4().hex[:12]}.wav", samples, sample_rate=24000)
        self.last_report = dict(kind="audio", mode=k, file=str(out_file),
                                analysis=director.analyze_audio_signal(samples, sample_rate=24000))
        return f"Saved audio to {out_file}"

    def speak_dialogue(self, script, ambience=False, music_style=None, speed=1.0):
        """Synthesize a multi-speaker podcast or dialogue script with distinct voices and optional ducked music bed."""
        import director
        turns = director.parse_dialogue_script(script)
        sr = 24000
        pause = np.zeros(int(0.28 * sr), dtype=np.float32)
        parts = []
        temps = []
        try:
            for speaker, voice, line in turns:
                saved = self.speak(line, voice=voice, play=False, speed=speed)
                if not saved.startswith("Saved speech to "):
                    continue
                p = Path(saved.removeprefix("Saved speech to ").strip())
                temps.append(p)
                arr = _load_mono_audio(p, sample_rate=sr)
                if arr.size:
                    parts.append(arr)
                    parts.append(pause)
            if not parts:
                raise RuntimeError("No dialogue audio segments could be synthesized.")
            voice_track = np.concatenate(parts[:-1]) if len(parts) > 1 else parts[0]
            total_sec = voice_track.size / float(sr)
            if music_style:
                bed = director.synthesize_music(music_style, seconds=total_sec + 0.5, sample_rate=sr) * 0.22
                master = director.mix_audio_tracks(voice_track, bed, sample_rate=sr, duck_db=-12.0)
            elif ambience:
                bed = director.synthesize_soundscape(script, seconds=total_sec + 0.5, sample_rate=sr)
                master = director.mix_audio_tracks(voice_track, bed, sample_rate=sr, duck_db=-11.0)
            else:
                master = np.clip(voice_track, -1.0, 1.0)
            out_file = _write_mono_wav(self.out / f"dialogue-{uuid.uuid4().hex[:12]}.wav", master, sample_rate=sr)
        finally:
            for tf in temps:
                tf.unlink(missing_ok=True)
        self.last_report = dict(kind="dialogue", file=str(out_file), turns=len(turns), duration_sec=round(master.size / float(sr), 2))
        return f"Saved dialogue audio to {out_file}"

    def generate_svg(self, prompt, kind="auto", data=None, title=None, width=800, height=480):
        """Generate clean, accessible, XSS-safe vector SVG charts, flowcharts, logos, sprites, or illustrations."""
        import director
        if BLOCKED_IMAGE.search(str(prompt or "")):
            return "Refused: that SVG request is not allowed."
        svg = director.generate_svg_graphic(prompt, kind=kind, data=data, title=title, width=width, height=height)
        file = self.out / f"graphic-{uuid.uuid4().hex[:12]}.svg"
        file.write_text(svg, encoding="utf-8")
        self.last_report = dict(kind="svg", file=str(file), graphic_kind=kind, chars=len(svg))
        return f"Saved SVG to {file}"

    def generate_motion_video(self, prompt, seconds=5, fps=20, width=640, height=360, style="kinetic",
                              data=None, music=True):
        """Generate a zero-diffusion animated motion-graphics, data-chart, or audio-waveform video."""
        import director
        from PIL import Image, ImageDraw
        if BLOCKED_IMAGE.search(str(prompt or "")):
            return "Refused: that video request is not allowed."
        secs = max(1, min(int(seconds), 30))
        rate = max(6, min(int(fps), 30))
        w = max(256, min(int(width) // 8 * 8, 1280))
        h = max(192, min(int(height) // 8 * 8, 720))
        info = director.analyze_prompt(str(prompt or "Vidya Motion"))
        title = info["corrected"][:72]
        n_frames = secs * rate
        sr = 24000
        audio_samples = director.synthesize_music(title, seconds=secs, sample_rate=sr) if music else None
        audio_file = None
        if audio_samples is not None:
            audio_file = _write_mono_wav(self.out / f"motion-audio-{uuid.uuid4().hex[:10]}.wav", audio_samples, sample_rate=sr)

        chart_items = director._parse_chart_data(data, title) if style == "chart" else []
        palette = [(56, 189, 248), (52, 211, 153), (167, 139, 250), (245, 158, 11), (244, 114, 182)]
        frames = []
        try:
            for i in range(n_frames):
                prog = i / float(max(1, n_frames - 1))
                ease = 0.5 - 0.5 * math.cos(math.pi * min(1.0, prog * 1.4))
                img = Image.new("RGB", (w, h), (12, 18, 32))
                draw = ImageDraw.Draw(img)
                # Subtle animated parallax orbs
                for orb in range(6):
                    ox = int(((orb * 137 + i * (2 + orb % 3)) % (w + 80)) - 40)
                    oy = int((h * (0.2 + 0.13 * orb) + math.sin(prog * 6.28 + orb) * 18) % h)
                    col = palette[orb % len(palette)]
                    r = 10 + (orb % 3) * 6
                    draw.ellipse([ox - r, oy - r, ox + r, oy + r], fill=(col[0] // 3, col[1] // 3, col[2] // 3))

                if style == "chart" and chart_items:
                    draw.text((28, 22), title, fill=(248, 250, 252))
                    max_v = max(max(abs(v) for _, v in chart_items), 1.0)
                    slot = (w - 80) / max(1, len(chart_items))
                    bw = max(14, int(slot * 0.6))
                    base_y = h - 52
                    for bi, (lbl, val) in enumerate(chart_items):
                        bh = int(((max(0.0, val) / max_v) * (h - 130)) * ease)
                        bx = int(40 + bi * slot + (slot - bw) * 0.5)
                        draw.rectangle([bx, base_y - bh, bx + bw, base_y], fill=palette[bi % len(palette)])
                        draw.text((bx, base_y + 10), str(lbl)[:10], fill=(203, 213, 225))
                elif style == "waveform" and audio_samples is not None:
                    draw.text((28, 22), title, fill=(248, 250, 252))
                    bars = 32
                    win_start = int(prog * max(0, audio_samples.size - 1024))
                    chunk = audio_samples[win_start:win_start + 1024]
                    if chunk.size:
                        step = max(1, chunk.size // bars)
                        bw = max(6, (w - 80) // bars - 4)
                        cy = h // 2 + 12
                        for bi in range(bars):
                            amp = float(np.mean(np.abs(chunk[bi * step:(bi + 1) * step])))
                            bh = max(8, int(min(1.0, amp * 3.5) * (h * 0.36)))
                            bx = 40 + bi * (bw + 4)
                            draw.rectangle([bx, cy - bh, bx + bw, cy + bh], fill=palette[bi % len(palette)])
                else:
                    # Kinetic title & story card animation
                    card_x = int(40 + (1.0 - ease) * 60)
                    draw.rounded_rectangle([card_x, h // 4, w - 40, 3 * h // 4], radius=18,
                                           fill=(24, 34, 54), outline=(56, 189, 248), width=3)
                    draw.rectangle([card_x + 24, h // 4 + 26, card_x + 24 + int((w - 130) * prog), h // 4 + 34],
                                   fill=(52, 211, 153))
                    draw.text((card_x + 24, h // 2 - 14), title, fill=(248, 250, 252))
                    draw.text((card_x + 24, h // 2 + 18), f"Frame {i + 1}/{n_frames}  •  Vidya Motion Studio", fill=(148, 163, 184))
                frames.append(img)

            if shutil.which("ffmpeg"):
                out_file = self.out / f"motion-{uuid.uuid4().hex[:12]}.mp4"
                encode_frames_mp4(frames, out_file, fps=rate, audio_file=audio_file)
            else:
                out_file = self.out / f"motion-{uuid.uuid4().hex[:12]}.gif"
                frames[0].save(out_file, save_all=True, append_images=frames[1:], duration=int(1000 / rate), loop=0)
        finally:
            if audio_file is not None:
                audio_file.unlink(missing_ok=True)
        self.last_report = dict(kind="motion_video", style=style, file=str(out_file), seconds=secs, fps=rate)
        return f"Saved motion video to {out_file}"

    def tools(self):
        return [
            Tool("see_image", "Look at an image file and answer a question about it.",
                 schema(["path"], path=("string", "Image file"), question=("string", "Question")),
                 self.see_image, "read", untrusted=True),
            Tool("watch_video", "Analyze a video frame-by-frame (uniform or scene-change) plus speech transcript.",
                 schema(["path"], path=("string", "Video file"), question=("string", "Question"),
                        frames=("integer", "Frames to sample, 2-32"),
                        mode=("string", "uniform or scene", {"enum": ["uniform", "scene"]}),
                        start_sec=("number", "Optional start timestamp in seconds"),
                        end_sec=("number", "Optional end timestamp in seconds")),
                 self.watch_video, "read", untrusted=True),
            Tool("inspect_frame", "Inspect a single exact timestamp in a video file in high detail.",
                 schema(["path", "timestamp_sec"], path=("string", "Video file"),
                        timestamp_sec=("number", "Timestamp in seconds"),
                        question=("string", "Question about this frame")),
                 self.inspect_frame, "read", untrusted=True),
            Tool("analyze_media", "Deep offline + VLM/Whisper analyzer for any image, audio, or video file (scenes, camera motion, BPM, key, palette, layout, contact sheet).",
                 schema(["path"], path=("string", "Image, audio, or video file"),
                        question=("string", "Optional VLM question"),
                        frames=("integer", "Frames to sample for video (2-24)"),
                        compare_path=("string", "Optional second image path for visual diff")),
                 self.analyze_media, "read", untrusted=True),
            Tool("transcribe", "Turn speech in an audio or video file into text.",
                 schema(["path"], path=("string", "Audio or video file")), self.transcribe, "read", untrusted=True),
            Tool("speak", "Turn text into a spoken audio file (and optionally play it aloud).",
                 schema(["text"], text=("string", "Text to speak"), voice=("string", "Voice name"),
                        speed=("number", "Speech rate multiplier 0.5 to 2"), play=("boolean", "Play audio immediately")),
                 self.speak, "write"),
            Tool("speak_dialogue", "Synthesize a multi-speaker podcast or dialogue script ('Speaker: line') with distinct voices and optional ducked music.",
                 schema(["script"], script=("string", "Multi-line 'Speaker: text' script"),
                        ambience=("boolean", "Add ducked ambient soundscape"),
                        music_style=("string", "Optional background music style: cinematic|lofi|synthwave|ambient"),
                        speed=("number", "Speech speed 0.5-2.0")),
                 self.speak_dialogue, "write"),
            Tool("generate_audio", "Generate procedural music tracks (cinematic, lofi, synthwave, chiptune, upbeat, ambient), game/UI SFX, or ambient soundscapes.",
                 schema(["prompt"], prompt=("string", "Music style/mood or SFX name"),
                        kind=("string", "music, sfx, or ambience", {"enum": ["music", "sfx", "ambience"]}),
                        seconds=("number", "Duration in seconds (1-60)"),
                        bpm=("number", "Optional tempo BPM (55-190)"),
                        key=("string", "Optional musical key e.g. C, A, F#"),
                        effect=("string", "SFX preset when kind=sfx: coin|jump|laser|explosion|powerup|hit|click|success|error|whoosh|notification|thunder")),
                 self.generate_audio, "write"),
            Tool("draw", "Generate an image from a text description.",
                 schema(["prompt"], prompt=("string", "Image description"),
                        width=("integer", "Width px"), height=("integer", "Height px"),
                        aspect=("string", "Optional preset: 1:1|16:9|9:16|4:3|3:4|21:9"),
                        negative_prompt=("string", "Features to avoid"), seed=("integer", "Optional random seed"),
                        low_memory=("boolean", "Use lower-memory settings for 8 GB / 12 GB laptop GPUs")),
                 self.draw, "write"),
            Tool("edit_image", "Edit an existing image (resize, crop, rotate, grayscale, autocontrast, flip_horizontal, sharpen, enhance, color_grade, remove_background, overlay_text, vignette, pixelate, collage, restyle).",
                 schema(["path", "operation"], path=("string", "Image path"),
                        operation=("string", "resize|crop|rotate|grayscale|autocontrast|flip_horizontal|sharpen|enhance|color_grade|remove_background|overlay_text|vignette|pixelate|collage|restyle"),
                        width=("integer", "New width or pixel block size"), height=("integer", "New height"),
                        rotate=("number", "Degrees to rotate"),
                        preset=("string", "Color grade preset: cinematic|warm|cool|noir"),
                        prompt=("string", "Prompt or caption text for restyle/overlay_text")),
                 self.edit_image, "write"),
            Tool("generate_svg", "Generate crisp vector SVG charts (bar, line, pie, donut), flowcharts, logos, game sprites, or illustrations.",
                 schema(["prompt"], prompt=("string", "Graphic description or 'A -> B -> C' flow"),
                        kind=("string", "auto|bar|line|pie|donut|flowchart|sprite|logo|illustration"),
                        title=("string", "Optional graphic title"),
                        width=("integer", "Width px"), height=("integer", "Height px")),
                 self.generate_svg, "write"),
            Tool("understand_prompt", "Identify and fix spelling, wording and grammar mistakes in a prompt, and extract structured image/video intent.",
                 schema(["prompt"], prompt=("string", "User prompt"),
                        mode=("string", "general, image, or video", {"enum": ["general", "image", "video"]})),
                 self.understand_prompt, "read"),
            Tool("generate_video", "Generate a story-consistent MP4 video (up to 12 seconds) with prompt repair, multi-shot continuity, optional narration, ambient soundscape, and captions.",
                 schema(["prompt"], prompt=("string", "Video description"),
                        seconds=("integer", "Duration in seconds (1-12, multi-shot story consistency)"),
                        fps=("integer", "Frames per second"),
                        image_path=("string", "Optional starting keyframe image"),
                        image_paths=("array", "Optional list of 2-8 storyboard keyframe images", dict(items=dict(type="string"))),
                        narration=("string", "Optional spoken voiceover script"),
                        ambience=("boolean", "Mix scene-matched ambient soundscape with voiceover ducking"),
                        captions=("boolean", "Write synchronized WebVTT (.vtt) subtitle track"),
                        pace=("string", "auto, fast, cinematic, or slow", {"enum": ["auto", "fast", "cinematic", "slow"]}),
                        seed=("integer", "Optional random seed"),
                        low_memory=("boolean", "Use lower-memory settings for 8 GB / 12 GB laptop GPUs")),
                 self.generate_video, "write"),
            Tool("generate_motion_video", "Generate an animated motion-graphics, data-chart, or audio-waveform video with procedural music (no GPU diffusion weights required).",
                 schema(["prompt"], prompt=("string", "Video title or description"),
                        seconds=("integer", "Duration in seconds (1-30)"),
                        fps=("integer", "Frames per second (6-30)"),
                        style=("string", "kinetic, chart, or waveform", {"enum": ["kinetic", "chart", "waveform"]}),
                        music=("boolean", "Include procedural background music")),
                 self.generate_motion_video, "write"),
        ]


def _play_audio(file):
    for player in ("afplay", "ffplay", "aplay"):
        if shutil.which(player):
            cmd = [player, "-nodisp", "-autoexit", str(file)] if player == "ffplay" else [player, str(file)]
            subprocess.run(cmd, check=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            return True
    return False


class Flux:
    """FLUX.1-schnell (Apache-2.0) from a local diffusers folder, 4 steps, prompt-screened."""
    def __init__(self, folder, device="auto", offload="auto"):
        self.folder, self.device, self.offload, self.pipe = Path(folder).expanduser(), device, offload, None

    def render(self, prompt, width=768, height=768, seed=None, negative_prompt=None):
        import torch
        from diffusers import FluxPipeline
        if self.pipe is None:
            from gpu_backend import select_device
            dev = self.device if isinstance(self.device, torch.device) else select_device(str(self.device))
            dtype = torch.float32 if dev.type == "cpu" else torch.float16
            if dev.type == "cuda" and torch.cuda.is_bf16_supported(including_emulation=False):
                dtype = torch.bfloat16
            pipe = FluxPipeline.from_pretrained(str(self.folder), local_files_only=True, torch_dtype=dtype)
            for opt in ("enable_vae_tiling", "enable_vae_slicing"):
                if hasattr(pipe, opt):
                    getattr(pipe, opt)()
            if dev.type == "cuda":
                low_vram = False
                if self.offload == "auto":
                    try:
                        low_vram = torch.cuda.get_device_properties(0).total_memory < 10 * 1024**3
                    except Exception:
                        low_vram = False
                if (self.offload == "sequential" or low_vram) and hasattr(pipe, "enable_sequential_cpu_offload"):
                    pipe.enable_sequential_cpu_offload()
                elif self.offload != "none" and hasattr(pipe, "enable_model_cpu_offload"):
                    pipe.enable_model_cpu_offload()
                else:
                    pipe.to(dev)
                    if hasattr(pipe, "enable_attention_slicing"):
                        pipe.enable_attention_slicing("auto")
            else:
                pipe.to(dev)
                if hasattr(pipe, "enable_attention_slicing"):
                    pipe.enable_attention_slicing("auto")
            self.pipe = pipe
        gen = torch.Generator(device="cpu").manual_seed(int(seed)) if seed is not None else None
        with torch.inference_mode():
            image = self.pipe(prompt, num_inference_steps=4, guidance_scale=0.0,
                              height=int(height), width=int(width), generator=gen).images[0]
        buffer = BytesIO()
        image.save(buffer, format="PNG")
        return buffer.getvalue()

    def unload(self):
        self.pipe = None
        _clear_device_cache()


class RemoteImageGen:
    """OpenAI-compatible /v1/images/generations client (local ComfyUI bridge, A1111, or hosted API)."""
    def __init__(self, endpoint, model="default", api_key=None, timeout=120):
        self.endpoint = endpoint.rstrip("/")
        self.model = model
        self.api_key = os.path.expandvars(api_key) if api_key else None
        self.timeout = timeout

    def render(self, prompt, width=1024, height=1024, seed=None, negative_prompt=None):
        body = {"model": self.model, "prompt": prompt, "size": f"{int(width)}x{int(height)}",
                "response_format": "b64_json"}
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        req = urllib.request.Request(self.endpoint, data=json.dumps(body).encode(), headers=headers, method="POST")
        with urllib.request.urlopen(req, timeout=self.timeout) as res:
            data = json.loads(res.read())["data"][0]
        return base64.b64decode(data["b64_json"])


class LocalVideoGen:
    """Local diffusers video pipeline (Wan2.1 / CogVideoX / LTX-Video) with VRAM tiling and single-pass encoding."""
    def __init__(self, folder, device="auto", steps=None, guidance_scale=None, offload="auto"):
        self.folder = Path(folder).expanduser()
        self.device = device
        self.steps = steps
        self.guidance_scale = guidance_scale
        self.offload = offload
        self.pipe = None
        self._device = None

    def _load(self):
        if self.pipe is not None:
            return self.pipe
        import torch
        from diffusers import DiffusionPipeline
        from gpu_backend import select_device
        dev = self.device if isinstance(self.device, torch.device) else select_device(str(self.device))
        self._device = dev
        dtype = torch.float32 if dev.type == "cpu" else torch.float16
        if dev.type == "cuda" and torch.cuda.is_bf16_supported(including_emulation=False):
            dtype = torch.bfloat16
        pipe = DiffusionPipeline.from_pretrained(
            str(self.folder), local_files_only=True, torch_dtype=dtype, use_safetensors=True)
        for opt, vae_opt in (("enable_vae_tiling", "enable_tiling"), ("enable_vae_slicing", "enable_slicing")):
            if hasattr(pipe, opt):
                getattr(pipe, opt)()
            elif hasattr(pipe, "vae") and hasattr(pipe.vae, vae_opt):
                getattr(pipe.vae, vae_opt)()
        if dev.type == "cuda":
            low_vram = False
            if self.offload == "auto":
                try:
                    low_vram = torch.cuda.get_device_properties(0).total_memory < 14 * 1024**3
                except Exception:
                    low_vram = False
            if (self.offload == "sequential" or low_vram) and hasattr(pipe, "enable_sequential_cpu_offload"):
                pipe.enable_sequential_cpu_offload()
            elif self.offload != "none" and hasattr(pipe, "enable_model_cpu_offload"):
                pipe.enable_model_cpu_offload()
            else:
                pipe.to(dev)
        else:
            pipe.to(dev)
            if hasattr(pipe, "enable_attention_slicing"):
                pipe.enable_attention_slicing("auto")
        self.pipe = pipe
        return pipe

    def _generate_frames(self, prompt, seconds=4, fps=16, image=None, width=768, height=512, seed=None, steps=None):
        import torch
        pipe = self._load()
        num_frames = _align_video_frames(max(16, int(seconds) * int(fps)), pipe)
        kwargs = dict(prompt=prompt, num_frames=num_frames, width=int(width), height=int(height))
        chosen_steps = steps if steps is not None else self.steps
        if chosen_steps is not None:
            kwargs["num_inference_steps"] = int(chosen_steps)
        if self.guidance_scale is not None:
            kwargs["guidance_scale"] = float(self.guidance_scale)
        if seed is not None:
            kwargs["generator"] = torch.Generator(device="cpu").manual_seed(int(seed))
        if image is not None:
            from PIL import Image, ImageOps
            src = Image.open(BytesIO(image)).convert("RGB")
            kwargs["image"] = ImageOps.fit(src, (int(width), int(height)))
        with torch.inference_mode():
            return pipe(**kwargs).frames[0]

    def render_to_file(self, prompt, out_file, seconds=4, fps=16, image=None, width=768, height=512,
                       audio_file=None, seed=None, steps=None):
        import director
        frames = self._generate_frames(prompt, seconds=seconds, fps=fps, image=image,
                                       width=width, height=height, seed=seed, steps=steps)
        stable = director.stabilize_temporal_consistency(frames, strength=0.55)
        return encode_frames_mp4(stable, out_file, fps=int(fps), audio_file=audio_file)

    def render_story(self, story, out_file, fps=16, image=None, width=768, height=512,
                     audio_file=None, steps=None):
        """Render a multi-shot 1-12s story with last-frame chaining, Lab palette matching, deflicker, and motion-aligned dissolves."""
        import director
        from PIL import Image
        shot_lists = []
        ref_frame = None
        cond_image = image
        for idx, shot in enumerate(story["shots"]):
            try:
                raw_frames = list(self._generate_frames(
                    shot["prompt"], seconds=shot["seconds"], fps=fps, image=cond_image,
                    width=width, height=height, seed=shot["seed"], steps=steps,
                ))
            except (TypeError, ValueError):
                if cond_image is None:
                    raise
                raw_frames = list(self._generate_frames(
                    shot["prompt"], seconds=shot["seconds"], fps=fps, image=None,
                    width=width, height=height, seed=shot["seed"], steps=steps,
                ))
            rgb_frames = [_frame_to_rgb24(f) for f in raw_frames]
            if not rgb_frames:
                continue
            if ref_frame is None:
                ref_frame = rgb_frames[len(rgb_frames) // 2]
            else:
                rgb_frames = [director.match_color_palette(f, ref_frame, strength=0.65) for f in rgb_frames]
            rgb_frames = director.stabilize_temporal_consistency(rgb_frames, strength=0.55)
            shot_lists.append(rgb_frames)
            buf = BytesIO()
            Image.fromarray(rgb_frames[-1], mode="RGB").save(buf, format="PNG")
            cond_image = buf.getvalue()
            if len(story["shots"]) > 1:
                _clear_device_cache()
        self.last_consistency = director.evaluate_video_consistency(shot_lists)
        merged = director.blend_frames(shot_lists, overlap=min(4, max(2, int(fps) // 4)), align_motion=True)
        return encode_frames_mp4(merged, out_file, fps=int(fps), audio_file=audio_file)

    def render(self, prompt, seconds=4, fps=16, image=None, width=768, height=512, seed=None, steps=None):
        with tempfile.TemporaryDirectory() as folder:
            tmp = Path(folder) / "clip.mp4"
            self.render_to_file(prompt, tmp, seconds=seconds, fps=fps, image=image,
                                width=width, height=height, seed=seed, steps=steps)
            return tmp.read_bytes()

    def unload(self):
        self.pipe = None
        _clear_device_cache()
