"""Optional, offline Stable Diffusion 1.x generation from a trusted local bundle."""
from io import BytesIO
from pathlib import Path
import secrets


class Artist:
    def __init__(self, folder, device):
        self.folder = Path(folder).expanduser().resolve() if folder else None
        self.device = device
        self.pipeline = None
        self.last_spec = None

    def render(self, prompt, width=512, height=512, seed=None, negative_prompt=None, polish=True):
        if any(type(n) is not int or n % 8 or not 256 <= n <= 1024 for n in (width, height)):
            raise ValueError("Use dimensions divisible by eight from 256 to 1024.")
        if seed is not None and (type(seed) is not int or not 0 <= seed < 2**32):
            raise ValueError("Choose an unsigned 32-bit seed.")
        if negative_prompt is not None and (not isinstance(negative_prompt, str) or len(negative_prompt) > 600):
            raise ValueError("Use a negative prompt of at most 600 characters.")
        if not self.folder or not (self.folder/"model_index.json").is_file():
            raise ValueError("Configure --art-model with a local Stable Diffusion pipeline.")
        if not isinstance(prompt, str) or not 0 < len(prompt.strip()) <= 600:
            raise ValueError("Enter an image prompt of 1 to 600 characters.")
        render_prompt = prompt.strip()
        render_neg = negative_prompt
        if polish:
            import director
            from senses import BLOCKED_IMAGE
            spec = director.build_visual_spec(render_prompt, negative_prompt=negative_prompt, max_chars=580)
            if BLOCKED_IMAGE.search(render_prompt) or BLOCKED_IMAGE.search(spec["corrected"]):
                raise ValueError("Image withheld by the local safety check.")
            self.last_spec = spec
            render_prompt = spec["enhanced"]
            render_neg = spec["negative_prompt"]
        import torch
        if self.pipeline is None:
            from diffusers import StableDiffusionPipeline
            pipe = StableDiffusionPipeline.from_pretrained(
                str(self.folder), local_files_only=True, use_safetensors=True,
                torch_dtype=torch.float16 if self.device.type in ("cuda", "mps") else torch.float32)
            if pipe.safety_checker is None:
                raise ValueError("Choose a pipeline with a bundled safety checker.")
            pipe.enable_attention_slicing()
            if hasattr(pipe, "enable_vae_slicing"):
                pipe.enable_vae_slicing()
            self.pipeline = pipe.to(self.device)
        with torch.inference_mode():
            result = self.pipeline(render_prompt, height=height, width=width, num_inference_steps=25,
                negative_prompt=render_neg,
                generator=torch.Generator(device="cpu").manual_seed(secrets.randbits(32) if seed is None else seed))
        if result.nsfw_content_detected is None or result.nsfw_content_detected[0]:
            raise ValueError("Image withheld by the local safety check.")
        buffer = BytesIO()
        result.images[0].save(buffer, format="PNG")
        return buffer.getvalue()
