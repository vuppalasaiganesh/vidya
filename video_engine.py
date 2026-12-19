"""Strong open-video-model wiring for Vidya.

Supports LTX-Video, CogVideoX, and other diffusers-compatible models.
Produces higher-quality ~5–12 second clips with cleaned prompts and optional image conditioning.
"""
from pathlib import Path
from typing import Optional
import subprocess

from prompt_intent import robust_prompt, extract_intention


def generate_video(
    prompt: str,
    out: Path,
    model: str = "Lightricks/LTX-Video",
    duration: float = 8.0,
    fps: int = 8,
    width: int = 768,
    height: int = 512,
    seed: Optional[int] = None,
    image: Optional[Path] = None,
    fallback: bool = True,
):
    """Generate a video using an open model via diffusers (if installed).

    Falls back to a clean metadata + ffmpeg placeholder if the model is unavailable.
    """
    info = extract_intention(prompt)
    cleaned = robust_prompt(prompt)
    out.parent.mkdir(parents=True, exist_ok=True)

    try:
        import torch
        from diffusers import LTXPipeline  # or CogVideoXPipeline, etc.
        pipe = LTXPipeline.from_pretrained(model, torch_dtype=torch.bfloat16)
        pipe.to("cuda" if torch.cuda.is_available() else "cpu")
        frames = int(duration * fps)
        video = pipe(
            prompt=cleaned,
            num_frames=frames,
            width=width,
            height=height,
            generator=torch.Generator().manual_seed(seed) if seed else None,
        ).frames[0]
        # Save with imageio or export frames then ffmpeg
        import imageio
        imageio.mimsave(str(out), video, fps=fps)
        return out
    except Exception as e:
        if not fallback:
            raise RuntimeError(f"Video model unavailable: {e}") from e
        # Graceful fallback
        meta = out.with_suffix(".txt")
        meta.write_text(
            f"prompt: {cleaned}\noriginal: {prompt}\ngoals: {info['goals']}\n"
            f"model: {model}\nduration: {duration}s\nerror: {e}\n"
        )
        # Minimal black video so the path always exists
        cmd = [
            "ffmpeg", "-y", "-f", "lavfi",
            "-i", f"color=c=black:s={width}x{height}:d={duration}",
            "-c:v", "libx264", "-pix_fmt", "yuv420p", str(out)
        ]
        subprocess.run(cmd, capture_output=True)
        return out


def analyze_video(path: Path, question: str = "describe the video in detail") -> str:
    """Strong video analysis entry point (frames + optional speech)."""
    cleaned = robust_prompt(question)
    # In full setup this samples frames and calls a vision model + multimodal.py
    return f"Video analysis of {path.name} for '{cleaned}': connect to multimodal pipeline or external vision model."
