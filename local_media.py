"""Optional offline companions. Never resolve user-supplied model IDs or URLs."""
from io import BytesIO
from pathlib import Path

import numpy as np


def model_path(folder, required):
    if folder is None:
        return None
    path = Path(folder).expanduser().resolve()
    if not path.is_dir() or any(not (path / name).is_file() for name in required):
        raise ValueError(f"Incomplete local model directory: {path}")
    return str(path)


def samples(raw):
    if not 1600*4 <= len(raw) <= 16000*60*4 or len(raw) % 4:
        raise ValueError("Record between 0.1 and 60 seconds.")
    audio = np.frombuffer(raw, dtype="<f4")
    if not np.isfinite(audio).all() or np.max(np.abs(audio)) > 1.01:
        raise ValueError("Invalid mono audio samples.")
    return audio.copy()


def picture(raw):
    from PIL import Image, ImageOps
    try:
        with Image.open(BytesIO(raw), formats=("JPEG", "PNG", "WEBP")) as source:
            if source.width*source.height > 12_000_000 or getattr(source, "is_animated", False):
                raise ValueError
            image = ImageOps.exif_transpose(source).convert("RGB")
            image.thumbnail((1536, 1536))
            return image
    except (Image.DecompressionBombError, OSError, SyntaxError, ValueError) as exc:
        raise ValueError("Use a still JPEG, PNG or WebP up to 12 megapixels.") from exc


class LocalMedia:
    def __init__(self, speech=None, vision=None):
        # A missing tokenizer can trigger a hub lookup in some speech runtimes.
        self.speech = model_path(speech, ("model.bin", "tokenizer.json", "config.json"))
        self.vision = model_path(vision, ("config.json", "tokenizer.json", "preprocessor_config.json"))
        self.recognizer = self.processor = self.model = None

    def transcribe(self, raw):
        if not self.speech:
            raise ValueError("Start Vidya with --speech-model to enable dictation.")
        audio = samples(raw)
        if self.recognizer is None:
            from faster_whisper import WhisperModel
            self.recognizer = WhisperModel(self.speech, device="cpu", compute_type="int8",
                                           local_files_only=True)
        segments, info = self.recognizer.transcribe(audio, beam_size=3, vad_filter=True)
        text = "".join(segment.text for segment in segments).strip()
        if not text:
            raise ValueError("No speech detected. Try again closer to the microphone.")
        return {"text": text, "language": info.language}

    def describe(self, raw, question, limit=192):
        if not self.vision:
            raise ValueError("Start Vidya with --vision-model to enable image questions.")
        if not isinstance(question, str) or len(question) > 1500:
            raise ValueError("Keep the image question under 1,500 characters.")
        question = question.strip() or "Describe this image and any clearly visible text."
        if any(marker in question for marker in ("<image>", "<fake_token_around_image>", "<global-img>")):
            raise ValueError("Remove reserved image tokens.")
        image = picture(raw)
        import torch
        if self.model is None:
            from transformers import AutoProcessor, AutoModelForImageTextToText
            opts = dict(local_files_only=True, trust_remote_code=False)
            self.processor = AutoProcessor.from_pretrained(self.vision, **opts)
            self.model = AutoModelForImageTextToText.from_pretrained(
                self.vision, use_safetensors=True, torch_dtype=torch.float32,
                attn_implementation="eager", **opts).eval()
        turns = [{"role": "user", "content": [{"type": "image"},
                  {"type": "text", "text": question}]}]
        prompt = self.processor.apply_chat_template(turns, add_generation_prompt=True, tokenize=False)
        inputs = self.processor(text=prompt, images=[image], return_tensors="pt")
        with torch.inference_mode():
            output = self.model.generate(**inputs, max_new_tokens=limit, do_sample=False)
        result = self.processor.batch_decode(output[:, inputs["input_ids"].shape[1]:],
                                              skip_special_tokens=True)[0].strip()
        if not result:
            raise ValueError("No image description returned. Try a more specific question.")
        return {"text": result}
