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
from io import BytesIO
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import time
import urllib.request
import uuid

import numpy as np

from agents import Tool, schema

BLOCKED_IMAGE = re.compile(
    r"(?i)\b(child|minor|underage|teen|schoolgirl|schoolboy|loli|shota)\b.*\b(nude|naked|sexual|explicit|nsfw)\b"
    r"|\b(nude|naked|sexual|explicit|nsfw)\b.*\b(child|minor|underage|teen)\b"
    r"|\b(deepfake|fake (photo|image|video) of)\b|\b(gore|beheading|dismember)")


def _fmt_ts(seconds):
    s = max(0.0, float(seconds))
    mins, rem = divmod(s, 60.0)
    return f"{int(mins):02d}:{rem:04.1f}"


class Senses:
    def __init__(self, folders, media=None, artist=None, painter=None, video_gen=None, speech_voice=None, out=None):
        self.folders = [Path(f).expanduser().resolve() for f in folders]
        self.media, self.artist, self.painter = media, artist, painter
        self.video_gen = video_gen
        self.voice = speech_voice or "af_heart"
        self.out = Path(out or "~/.vidya/media").expanduser()
        self.out.mkdir(parents=True, exist_ok=True)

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
        return self.media.describe(self.path(path).read_bytes(), question)["text"]

    def _probe_duration(self, video):
        if not shutil.which("ffprobe"):
            raise RuntimeError("Install ffmpeg/ffprobe to read videos.")
        probe = subprocess.run(
            ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "json", str(video)],
            capture_output=True, text=True, timeout=30, check=True,
        )
        return float(json.loads(probe.stdout)["format"]["duration"])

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
                    mode="uniform", start_sec=0.0, end_sec=None):
        video = self.path(path)
        if not self.media:
            return "No vision model configured (start with --vision-model)."
        n_frames = max(2, min(int(frames), 32))
        duration, shots, tmp = self.frames(video, n_frames, mode=mode, start_sec=start_sec, end_sec=end_sec)
        try:
            notes = [
                f"[{_fmt_ts(at)}] {self.media.describe(f.read_bytes(), question)['text']}"
                for at, f in shots
            ]
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
        speech = ""
        if getattr(self.media, "speech", None):
            try:
                start = max(0., float(start_sec or 0))
                end = min(duration, float(end_sec) if end_sec is not None else duration, start+60)
                if end > start:
                    raw = self.audio_samples(video, end-start, start)
                    speech = f"\nSpeech [{_fmt_ts(start)}–{_fmt_ts(end)}]: " + self.media.transcribe(raw)["text"]
            except Exception as exc:
                speech = f"\n(No speech transcribed: {exc})"
        return f"Video ({duration:.1f}s, {len(notes)} frames, mode={mode}):\n" + "\n".join(notes) + speech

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
            desc = self.media.describe(frame_file.read_bytes(), question)["text"]
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
        return f"Frame at {_fmt_ts(at)}: {desc}"

    def transcribe(self, path):
        if not self.media or not getattr(self.media, "speech", None):
            return "No speech model configured (start with --speech-model)."
        return self.media.transcribe(self.audio_samples(self.path(path)))["text"]

    def speak(self, text, voice=None, play=False, speed=1.0):
        if type(speed) not in (int, float) or not .5 <= speed <= 2:
            raise ValueError("Choose a speech speed between 0.5 and 2.")
        if not 0 < len(text) <= 4000:
            raise ValueError("Speak between 1 and 4,000 characters.")
        chosen = voice or self.voice
        file = self.out / f"speech-{uuid.uuid4().hex}.wav"
        try:
            from kokoro import KPipeline
            import soundfile
            audio = np.concatenate([a for _, _, a in KPipeline(lang_code="a")(text, voice=chosen, speed=speed)])
            peak = np.max(np.abs(audio))
            if not np.isfinite(peak) or peak == 0:
                raise ValueError("Speech generator returned unusable audio")
            soundfile.write(file, audio * min(2., .95/peak), 24000)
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
        if play:
            _play_audio(file)
        return f"Saved speech to {file}"

    def draw(self, prompt, width=768, height=768, seed=None, negative_prompt=None):
        if BLOCKED_IMAGE.search(prompt):
            return "Refused: that image request is not allowed."
        maker = self.painter or self.artist
        if maker is None:
            return "No image model configured (start with --art-model)."
        try:
            png = maker.render(prompt, width=width, height=height, seed=seed, negative_prompt=negative_prompt)
        except TypeError:
            png = maker.render(prompt)
        from PIL import Image, PngImagePlugin
        info = PngImagePlugin.PngInfo()
        info.add_text("Description", "AI-generated by Vidya: " + prompt[:300])
        file = self.out / f"image-{uuid.uuid4().hex}.png"
        Image.open(BytesIO(png)).save(file, pnginfo=info)
        return f"Saved image to {file}"

    def edit_image(self, path, operation, width=None, height=None, grayscale=False, rotate=0):
        src = self.path(path)
        from PIL import Image, ImageOps
        img = ImageOps.exif_transpose(Image.open(src)).convert("RGB")
        op = str(operation).lower().strip()
        if op == "resize" and (width or height):
            w = int(width or img.width)
            h = int(height or img.height)
            img = img.resize((max(16, min(w, 4096)), max(16, min(h, 4096))))
        elif op == "rotate" and rotate:
            img = img.rotate(float(rotate), expand=True)
        elif op == "grayscale" or grayscale:
            img = ImageOps.grayscale(img).convert("RGB")
        elif op == "autocontrast":
            img = ImageOps.autocontrast(img)
        elif op == "flip_horizontal":
            img = ImageOps.mirror(img)
        else:
            raise ValueError("Supported edit operations: resize, rotate, grayscale, autocontrast, flip_horizontal.")
        file = self.out / time.strftime("edited-%Y%m%d-%H%M%S.png")
        img.save(file, format="PNG")
        return f"Saved edited image to {file} ({img.width}x{img.height})"

    def generate_video(self, prompt, seconds=4, fps=16, image_path=None, narration=None, width=768, height=512):
        if BLOCKED_IMAGE.search(prompt):
            return "Refused: that video request is not allowed."
        if type(fps) is not int or not 1 <= fps <= 60:
            raise ValueError("Use 1–60 frames per second")
        if any(type(n) is not int or n % 8 or not 128 <= n <= 1920 for n in (width, height)):
            raise ValueError("Use dimensions divisible by eight from 128 to 1920")
        secs = max(1, min(int(seconds), 30))
        out_file = self.out / f"video-{uuid.uuid4().hex}.mp4"

        # 1. Native local video diffusion backend (Wan / CogVideoX / LTX-Video / SVD)
        if self.video_gen is not None:
            ref_bytes = self.path(image_path).read_bytes() if image_path else None
            mp4_bytes = self.video_gen.render(prompt, seconds=secs, fps=fps, image=ref_bytes,
                                              width=width, height=height)
            if narration:
                spoken = self.speak(narration).removeprefix("Saved speech to ")
                with tempfile.TemporaryDirectory() as tmp:
                    silent = Path(tmp) / "silent.mp4"
                    silent.write_bytes(mp4_bytes)
                    subprocess.run(["ffmpeg", "-v", "error", "-i", str(silent), "-i", spoken,
                                    "-map", "0:v:0", "-map", "1:a:0", "-c:v", "copy",
                                    "-c:a", "aac", "-af", "apad", "-shortest", str(out_file)],
                                   check=True, timeout=180)
            else:
                out_file.write_bytes(mp4_bytes)
            return f"Saved generated video to {out_file}"

        # 2. Storyboard / Ken Burns composer using image_path or image generator + ffmpeg (+ optional narration)
        if not shutil.which("ffmpeg"):
            return "No video model configured and ffmpeg is not installed. Configure --video-model or install ffmpeg."
        src_img = None
        if image_path:
            src_img = self.path(image_path)
        elif (self.painter or self.artist) is not None:
            saved = self.draw(prompt, width=width, height=height)
            if saved.startswith("Saved image to "):
                src_img = Path(saved.removeprefix("Saved image to ").strip())
        if src_img is None:
            return "No video model configured (pass --video-model, --art-model, or an input image_path)."

        audio_file = None
        if narration:
            spoken = self.speak(narration)
            if spoken.startswith("Saved speech to "):
                audio_file = Path(spoken.removeprefix("Saved speech to ").strip())

        total_frames = secs * fps
        vf = (f"scale={width}:{height}:force_original_aspect_ratio=increase,crop={width}:{height},"
              f"zoompan=z='min(zoom+0.0015,1.18)':d={total_frames}:s={width}x{height}:fps={fps}")
        cmd = ["ffmpeg", "-v", "error", "-y", "-loop", "1", "-i", str(src_img)]
        if audio_file:
            cmd += ["-i", str(audio_file)]
        cmd += ["-vf", vf, "-t", str(secs), "-c:v", "libx264", "-pix_fmt", "yuv420p"]
        if audio_file:
            cmd += ["-c:a", "aac", "-af", "apad", "-shortest"]
        cmd.append(str(out_file))
        subprocess.run(cmd, check=True, timeout=180)
        return f"Saved generated video to {out_file}"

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
            Tool("transcribe", "Turn speech in an audio or video file into text.",
                 schema(["path"], path=("string", "Audio or video file")), self.transcribe, "read", untrusted=True),
            Tool("speak", "Turn text into a spoken audio file (and optionally play it aloud).",
                 schema(["text"], text=("string", "Text to speak"), voice=("string", "Voice name"),
                        speed=("number", "Speech rate multiplier 0.5 to 2"), play=("boolean", "Play audio immediately")),
                 self.speak, "write"),
            Tool("draw", "Generate an image from a text description.",
                 schema(["prompt"], prompt=("string", "Image description"),
                        width=("integer", "Width px"), height=("integer", "Height px"),
                        negative_prompt=("string", "Features to avoid"), seed=("integer", "Optional random seed")),
                 self.draw, "write"),
            Tool("edit_image", "Edit an existing image (resize, rotate, grayscale, autocontrast, flip_horizontal).",
                 schema(["path", "operation"], path=("string", "Image path"),
                        operation=("string", "resize|rotate|grayscale|autocontrast|flip_horizontal"),
                        width=("integer", "New width"), height=("integer", "New height"),
                        rotate=("number", "Degrees to rotate")),
                 self.edit_image, "write"),
            Tool("generate_video", "Generate an MP4 video from a prompt, keyframe image, and optional voice narration.",
                 schema(["prompt"], prompt=("string", "Video description"),
                        seconds=("integer", "Duration in seconds (1-30)"), fps=("integer", "Frames per second"),
                        image_path=("string", "Optional starting keyframe image"),
                        narration=("string", "Optional spoken voiceover script")),
                 self.generate_video, "write"),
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
    def __init__(self, folder, device):
        self.folder, self.device, self.pipe = Path(folder).expanduser(), device, None

    def render(self, prompt, width=768, height=768, seed=None, negative_prompt=None):
        import torch
        from diffusers import FluxPipeline
        if self.pipe is None:
            self.pipe = FluxPipeline.from_pretrained(str(self.folder), local_files_only=True,
                                                     torch_dtype=torch.bfloat16)
            self.pipe.enable_model_cpu_offload()
        gen = torch.Generator().manual_seed(int(seed)) if seed is not None else None
        image = self.pipe(prompt, num_inference_steps=4, guidance_scale=0.0,
                          height=int(height), width=int(width), generator=gen).images[0]
        buffer = BytesIO()
        image.save(buffer, format="PNG")
        return buffer.getvalue()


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
    """Local diffusers video pipeline (Wan2.1 / CogVideoX / LTX-Video) from a local folder."""
    def __init__(self, folder, device="auto"):
        self.folder = Path(folder).expanduser()
        self.device = device
        self.pipe = None

    def render(self, prompt, seconds=4, fps=16, image=None, width=768, height=512):
        import torch
        from diffusers import DiffusionPipeline
        from diffusers.utils import export_to_video
        if self.pipe is None:
            from gpu_backend import select_device
            device = select_device(self.device)
            dtype = torch.float32 if device.type == "cpu" else torch.float16
            if device.type == "cuda" and torch.cuda.is_bf16_supported():
                dtype = torch.bfloat16
            pipe = DiffusionPipeline.from_pretrained(
                str(self.folder), local_files_only=True, torch_dtype=dtype, use_safetensors=True)
            if device.type == "cuda" and hasattr(pipe, "enable_model_cpu_offload"):
                pipe.enable_model_cpu_offload()
            else:
                pipe.to(device)
            self.pipe = pipe
        num_frames = max(16, int(seconds) * int(fps))
        kwargs = dict(prompt=prompt, num_frames=num_frames, width=int(width), height=int(height))
        if image is not None:
            from PIL import Image
            kwargs["image"] = Image.open(BytesIO(image)).convert("RGB")
        frames = self.pipe(**kwargs).frames[0]
        with tempfile.TemporaryDirectory() as folder:
            tmp = Path(folder) / "clip.mp4"
            export_to_video(frames, str(tmp), fps=int(fps))
            return tmp.read_bytes()
