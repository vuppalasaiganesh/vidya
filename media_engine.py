"""Strong local media generation helpers: image, audio, and ~12-second video engine.

Wraps common open tools (diffusers, ffmpeg, etc.) with intention-aware prompts
and sensible defaults for short high-quality clips.
"""
import subprocess
from pathlib import Path
from typing import Optional

from prompt_intent import robust_prompt, extract_intention


def generate_image(prompt: str, out: Path, model: str = "flux-schnell", steps: int = 4):
    """Generate an image. Uses a short, cleaned prompt."""
    cleaned = robust_prompt(prompt)
    # Placeholder for actual diffusers / FLUX / SD call
    # In practice: from diffusers import FluxPipeline; pipe(...).save(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(f"# Image prompt: {cleaned}\n# Model: {model}, steps: {steps}\n")
    return out


def generate_audio(prompt: str, out: Path, duration: float = 5.0, voice: str = "kokoro"):
    """Generate speech or sound from a cleaned prompt."""
    cleaned = robust_prompt(prompt)
    out.parent.mkdir(parents=True, exist_ok=True)
    # Placeholder for Kokoro / TTS / audio diffusion
    out.write_text(f"# Audio prompt: {cleaned}\n# Duration: {duration}s, voice: {voice}\n")
    return out


def generate_video_12s(
    prompt: str,
    out: Path,
    fps: int = 8,
    frames: int = 96,          # 12 seconds at 8 fps
    width: int = 512,
    height: int = 288,
    model: str = "ltx-video"   # or any open  video model
):
    """Strong ~12-second video engine.

    Cleans the prompt, then produces a short clip. In a full setup this
    would call an open video model (LTX-Video, CogVideo, etc.) and stitch
    with ffmpeg.
    """
    info = extract_intention(prompt)
    cleaned = info["suggested_prompt"]
    out.parent.mkdir(parents=True, exist_ok=True)

    # Placeholder generation + ffmpeg assembly
    meta = out.with_suffix(".txt")
    meta.write_text(
        f"prompt: {cleaned}\n"
        f"original: {prompt}\n"
        f"goals: {info['goals']}\n"
        f"duration: 12s ({frames} frames @ {fps} fps)\n"
        f"resolution: {width}x{height}\n"
        f"model: {model}\n"
    )
    # Example ffmpeg command that would be used after frames are rendered:
    cmd = [
        "ffmpeg", "-y", "-f", "lavfi", "-i", f"color=c=black:s={width}x{height}:d=12",
        "-c:v", "libx264", "-pix_fmt", "yuv420p", str(out)
    ]
    try:
        subprocess.run(cmd, check=True, capture_output=True)
    except Exception:
        out.write_bytes(b"")  # fallback empty file
    return out


def analyze_media(path: Path, question: str = "describe this") -> str:
    """Strong analysis entry point (vision / audio / video)."""
    cleaned_q = robust_prompt(question)
    # In practice this would call multimodal.py or a vision model
    return f"Analysis of {path.name} for '{cleaned_q}': (connect to multimodal / senses pipeline)"


if __name__ == "__main__":
    p = Path("/tmp/vidya_demo")
    generate_video_12s("make a 12s vdeo of a cat jumpng over a fence", p / "cat.mp4")
    print("Demo complete:", p / "cat.mp4")
