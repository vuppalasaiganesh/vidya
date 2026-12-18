"""Request-local rolling media for native timeline inference."""
from collections import deque
import base64
import numpy as np
import json

import torch

from safety import STOP_FILE, has_secret, screen


class RollingMedia:
    def __init__(self):
        self.frames = deque(maxlen=16)
        self.audio = deque(maxlen=100)
        self.now = -1

    def push(self, at, frames=None, audio=None, times=None):
        if type(at) not in (int, float) or not 0 <= at < 1e10:
            raise ValueError("Use nonnegative seconds")
        tick = round(at*16000)
        if tick < self.now:
            raise ValueError("Overlapping or out-of-order packet")
        samples = 0 if audio is None else audio.size(-1)
        if audio is not None and not 1600 <= samples <= 160000:
            raise ValueError("Audio packets must span 0.1 to 10 seconds")
        n = 0 if frames is None else frames.size(1)
        if times is None:
            times = [(i+.5)*samples/n/16000 for i in range(n)] if samples else [0.]*n
        if (not isinstance(times, list) or len(times) != n or n > 16
                or any(type(t) not in (float, int) or not 0 <= t <= 10 for t in times)):
            raise ValueError("Expected one frame timestamp per image")
        offsets = [round(t*16000) for t in times]
        if (any(a >= b for a, b in zip(offsets, offsets[1:]))
                or (samples and offsets and offsets[-1] > samples)):
            raise ValueError("Frame times must increase within the packet")
        end = tick + max(samples, offsets[-1] if offsets else 0)
        if end <= self.now and (samples or n):
            raise ValueError("Repeated packet")
        self.now = end
        if samples:
            self.audio.append((tick, audio))
        for i, offset in enumerate(offsets):
            stamp = tick+offset
            if self.frames and self.frames[-1][0] == stamp:
                self.frames.pop()
            self.frames.append((stamp, frames[:, i].clone()))
        while self.frames and self.frames[0][0] < end-160000:
            self.frames.popleft()
        while self.audio and self.audio[0][0]+self.audio[0][1].size(-1) <= end-160000:
            self.audio.popleft()

    def window(self):
        if not self.frames and not self.audio:
            raise ValueError("No recent media")
        start = max(self.now-160000, min(q[0][0] for q in (self.frames, self.audio) if q))
        audio = frames = times = None
        if self.audio:
            audio = self.audio[0][1].new_zeros((1, 1, max(1600, self.now-start)))
            for stamp, part in self.audio:
                skip = max(0, start-stamp)
                dest = max(0, stamp-start)
                audio[..., dest:dest+part.size(-1)-skip] = part[..., skip:]
        if self.frames:
            frames = torch.stack([img for _, img in self.frames], dim=1)
            times = [(stamp-start)/16000 for stamp, _ in self.frames]
        return frames, audio, times


def inline(event, device):
    frames = audio = None
    if "rgb" in event:
        images = event["rgb"]
        if not isinstance(images, list) or not 1 <= len(images) <= 16:
            raise ValueError("Expected one to sixteen RGB frames")
        raw = [base64.b64decode(img, validate=True) for img in images]
        if any(len(img) != 128*128*3 for img in raw):
            raise ValueError("Use 128 by 128 RGB24 images")
        pixels = np.frombuffer(b"".join(raw), dtype=np.uint8).reshape(len(images),128,128,3)
        frames = torch.tensor(pixels, device=device).permute(0,3,1,2)[None].float()/127.5-1
    if "pcm" in event:
        raw = base64.b64decode(event["pcm"], validate=True)
        if len(raw)%2 or not 3200 <= len(raw) <= 320000:
            raise ValueError("Expected 0.1 to 10 seconds of mono PCM16")
        audio = torch.tensor(np.frombuffer(raw, dtype="<i2"), device=device)[None,None].float()/32768
    return frames, audio


@torch.inference_mode()
def consume(lines, root, device, net, encoder, tok, emit):
    """Read bounded JSON packets synchronously. Backpressure prevents an unbounded queue."""
    from multimodal import answer, media
    buffer = RollingMedia()
    for line in lines:
        if STOP_FILE.exists():
            break
        if not line.strip():
            continue
        if len(line) > 1600000:
            raise ValueError("Oversized media event")
        event = json.loads(line)
        if event == {"reset": True}:
            buffer = RollingMedia()
            emit({"reset": True})
            continue
        if not isinstance(event, dict) or set(event)-{"at", "frames", "audio", "frame_seconds", "question", "pcm", "rgb"}:
            raise ValueError("Unknown media event")
        if "pcm" in event or "rgb" in event:
            if "frames" in event or "audio" in event:
                raise ValueError("Choose inline or file-backed media")
            frames, audio = inline(event, device)
        else:
            frames, audio = media(event, root, device, 16)
        buffer.push(event.get("at"), frames, audio, event.get("frame_seconds"))
        if "question" not in event:
            continue
        question = event["question"]
        if (not isinstance(question, str) or not 0 < len(question.strip()) <= 1500
                or "<eos>" in question or screen(question) or has_secret(question)):
            raise ValueError("Invalid or sensitive question")
        frames, audio, times = buffer.window()
        ids = tok.encode(question.strip()).ids[:32]
        query = net.tokens(torch.tensor([ids], device=device, dtype=torch.long))
        prefix = encoder(frames, audio, query, times)
        reply = answer(net, prefix, tok, question)
        if not STOP_FILE.exists():
            emit(dict(at=buffer.now/16000, frames=len(times or []), answer=reply))
