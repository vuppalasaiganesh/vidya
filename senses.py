"""Vidya's senses and voice: see images, watch videos, hear audio, speak, draw.

All models run locally from folders you download once; nothing here fetches
model files or sends media anywhere. Each capability is optional.

| Tool | Model (local folder) | License |
|---|---|---|
| see_image | SmolVLM or Qwen2.5-VL via LocalMedia | Apache-2.0 |
| watch_video | the vision model on sampled frames, plus speech for the audio track | as above |
| transcribe | faster-whisper | MIT |
| speak | Kokoro-82M (`pip install kokoro`), else the system voice | Apache-2.0 |
| draw | Stable Diffusion with its safety checker (artwork.py), or FLUX.1-schnell | CreativeML / Apache-2.0 |

Files are read only from folders you allow (--media-folder). Image prompts
are screened, and generated images carry an "AI-generated" note in their
metadata.
"""
import json
import re
import shutil
import subprocess
import tempfile
import time
from pathlib import Path

import numpy as np

from agents import Tool, schema

BLOCKED_IMAGE = re.compile(
    r"(?i)\b(child|minor|underage|teen|schoolgirl|schoolboy|loli|shota)\b.*\b(nude|naked|sexual|explicit|nsfw)\b"
    r"|\b(nude|naked|sexual|explicit|nsfw)\b.*\b(child|minor|underage|teen)\b"
    r"|\b(deepfake|fake (photo|image) of)\b|\b(gore|beheading|dismember)")


class Senses:
    def __init__(self, folders, media=None, artist=None, painter=None, speech_voice=None, out=None):
        self.folders = [Path(f).expanduser().resolve() for f in folders]
        self.media, self.artist, self.painter, self.voice = media, artist, painter, speech_voice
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

    def frames(self, video, count):
        if not shutil.which("ffmpeg"):
            raise RuntimeError("Install ffmpeg to read videos.")
        probe = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "json", str(video)],
                               capture_output=True, text=True, timeout=30)
        duration = float(json.loads(probe.stdout)["format"]["duration"])
        tmp = Path(tempfile.mkdtemp())
        shots = []
        for i in range(count):
            at = duration * (i + 0.5) / count
            file = tmp / f"{i}.jpg"
            subprocess.run(["ffmpeg", "-v", "error", "-ss", f"{at:.2f}", "-i", str(video), "-frames:v", "1",
                            "-vf", "scale=768:-2", str(file)], timeout=60, check=True)
            shots.append((at, file))
        return duration, shots, tmp

    def audio_samples(self, file, seconds=60):
        raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(file), "-t", str(seconds), "-ac", "1", "-ar", "16000",
                              "-f", "f32le", "-"], capture_output=True, timeout=120, check=True).stdout
        return raw

    def watch_video(self, path, question="What happens in this video?", frames=6):
        video = self.path(path)
        if not self.media:
            return "No vision model configured (start with --vision-model)."
        duration, shots, tmp = self.frames(video, max(2, min(int(frames), 16)))
        try:
            notes = [f"{at:.0f}s: {self.media.describe(f.read_bytes(), question)['text']}" for at, f in shots]
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
        speech = ""
        if self.media.speech:
            try:
                speech = "\nSpeech (first minute): " + self.media.transcribe(self.audio_samples(video))["text"]
            except Exception as exc:
                speech = f"\n(No speech transcribed: {exc})"
        return f"Video of {duration:.0f}s. Frames:\n" + "\n".join(notes) + speech

    def transcribe(self, path):
        if not self.media or not self.media.speech:
            return "No speech model configured (start with --speech-model)."
        return self.media.transcribe(self.audio_samples(self.path(path)))["text"]

    def speak(self, text, voice="af_heart"):
        if not 0 < len(text) <= 4000:
            raise ValueError("Speak between 1 and 4,000 characters.")
        file = self.out / time.strftime("speech-%Y%m%d-%H%M%S.wav")
        try:
            from kokoro import KPipeline
            import soundfile
            audio = np.concatenate([a for _, _, a in KPipeline(lang_code="a")(text, voice=voice)])
            soundfile.write(file, audio, 24000)
        except ImportError:
            if shutil.which("say"):
                file = file.with_suffix(".aiff")
                subprocess.run(["say", "-o", str(file), text], check=True, timeout=120)
            elif shutil.which("espeak-ng"):
                subprocess.run(["espeak-ng", "-w", str(file), text], check=True, timeout=120)
            else:
                raise RuntimeError("Install kokoro (pip install kokoro soundfile) for speech output.")
        return f"Saved speech to {file}"

    def draw(self, prompt):
        if BLOCKED_IMAGE.search(prompt):
            return "Refused: that image request is not allowed."
        maker = self.painter or self.artist
        if maker is None:
            return "No image model configured (start with --art-model)."
        png = maker.render(prompt)
        from PIL import Image, PngImagePlugin
        from io import BytesIO
        info = PngImagePlugin.PngInfo()
        info.add_text("Description", "AI-generated by Vidya: " + prompt[:300])
        file = self.out / time.strftime("image-%Y%m%d-%H%M%S.png")
        Image.open(BytesIO(png)).save(file, pnginfo=info)
        return f"Saved image to {file}"

    def tools(self):
        return [
            Tool("see_image", "Look at an image file and answer a question about it.",
                 schema(["path"], path=("string", "Image file"), question=("string", "Question")),
                 self.see_image, "read", untrusted=True),
            Tool("watch_video", "Watch a video file: sampled frames plus speech.",
                 schema(["path"], path=("string", "Video file"), question=("string", "Question"),
                        frames=("integer", "Frames to sample, 2-16")), self.watch_video, "read", untrusted=True),
            Tool("transcribe", "Turn speech in an audio or video file into text.",
                 schema(["path"], path=("string", "Audio or video file")), self.transcribe, "read", untrusted=True),
            Tool("speak", "Turn text into a spoken audio file.", schema(["text"], text=("string", "Text")),
                 self.speak, "write"),
            Tool("draw", "Generate an image from a description.", schema(["prompt"], prompt=("string", "Description")),
                 self.draw, "write"),
        ]


class Flux:
    """FLUX.1-schnell (Apache-2.0) from a local diffusers folder, 4 steps, prompt-screened."""
    def __init__(self, folder, device):
        self.folder, self.device, self.pipe = Path(folder).expanduser(), device, None

    def render(self, prompt):
        import torch
        from diffusers import FluxPipeline
        from io import BytesIO
        if self.pipe is None:
            self.pipe = FluxPipeline.from_pretrained(str(self.folder), local_files_only=True,
                                                     torch_dtype=torch.bfloat16)
            self.pipe.enable_model_cpu_offload()
        image = self.pipe(prompt, num_inference_steps=4, guidance_scale=0.0, height=768, width=768).images[0]
        buffer = BytesIO()
        image.save(buffer, format="PNG")
        return buffer.getvalue()
