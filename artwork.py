"""Optional, offline Stable Diffusion 1.x generation from a trusted local bundle."""
from io import BytesIO
from pathlib import Path
import secrets


class Artist:
    def __init__(self, folder, device):
        self.folder = Path(folder).expanduser().resolve() if folder else None
        self.device = device
        self.pipeline = None

    def render(self, prompt):
        if not self.folder or not (self.folder/"model_index.json").is_file():
            raise ValueError("Configure --art-model with a local Stable Diffusion pipeline.")
        if not isinstance(prompt, str) or not 0 < len(prompt.strip()) <= 600:
            raise ValueError("Enter an image prompt of 1 to 600 characters.")
        import torch
        if self.pipeline is None:
            from diffusers import StableDiffusionPipeline
            pipe = StableDiffusionPipeline.from_pretrained(
                str(self.folder), local_files_only=True, use_safetensors=True,
                torch_dtype=torch.float16 if self.device.type == "cuda" else torch.float32)
            if pipe.safety_checker is None:
                raise ValueError("Choose a pipeline with a bundled safety checker.")
            pipe.enable_attention_slicing()
            self.pipeline = pipe.to(self.device)
        with torch.inference_mode():
            result = self.pipeline(prompt.strip(), height=512, width=512, num_inference_steps=25,
                generator=torch.Generator(device="cpu").manual_seed(secrets.randbits(32)))
        if result.nsfw_content_detected is None or result.nsfw_content_detected[0]:
            raise ValueError("Image withheld by the local safety check.")
        buffer = BytesIO()
        result.images[0].save(buffer, format="PNG")
        return buffer.getvalue()
