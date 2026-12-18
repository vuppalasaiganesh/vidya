"""Train media prefixes on paired examples or query a saved adapter."""
import argparse
import hashlib
import json
from pathlib import Path
import wave

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from tokenizers import Tokenizer

from corpus import Corpus
from finetune import encode
from inference import prompt_ids
from local_media import picture
from model import Vidya, rotate, route
from runtime import read_metadata, restore


class MediaPrefix(nn.Module):
    """Shared spatial filters, ordered frame positions and a waveform encoder."""
    def __init__(self, width, hidden=128):
        super().__init__()
        self.visual = nn.Conv2d(3, hidden, 16, stride=16)
        self.sound = nn.Sequential(nn.Conv1d(1, 64, 400, stride=160), nn.GELU(),
                                   nn.Conv1d(64, hidden, 5, stride=2, padding=2), nn.GELU(),
                                   nn.AdaptiveAvgPool1d(32))
        self.position = nn.Parameter(torch.randn(1, 96, hidden) * .02)
        self.kind = nn.Embedding(3, hidden)
        layer = nn.TransformerEncoderLayer(hidden, 4, 4*hidden, dropout=0., batch_first=True)
        self.mix = nn.TransformerEncoder(layer, 2)
        self.project = nn.Sequential(nn.Linear(hidden, width), nn.RMSNorm(width))

    def forward(self, frames=None, audio=None):
        parts = []
        if frames is not None:
            b, n, channels, h, w = frames.shape
            if not 1 <= n <= 4 or (channels, h, w) != (3, 128, 128):
                raise ValueError("Use one to four 128px RGB frames")
            patches = self.visual(frames.flatten(0, 1))
            if n > 1:
                patches = F.avg_pool2d(patches, 2)
            parts.append(patches.flatten(2).transpose(1, 2).reshape(b, -1, patches.size(1))
                         + self.kind.weight[int(n > 1)])
        if audio is not None:
            parts.append(self.sound(audio).transpose(1, 2) + self.kind.weight[2])
        if not parts:
            raise ValueError("Provide frames or audio")
        x = torch.cat(parts, dim=1)
        return self.project(self.mix(x + self.position[:, :x.size(1)])) * .02


class TimelinePrefix(MediaPrefix):
    """Joint attention over question embeddings and time-aligned audio and video."""
    def __init__(self, width, hidden=128):
        super().__init__(width, hidden)
        self.query = nn.Linear(width, hidden, bias=False)
        self.clock = nn.Sequential(nn.Linear(2, hidden), nn.GELU(), nn.Linear(hidden, hidden))
        self.slots = nn.Parameter(torch.randn(1, 4, hidden) * .02)
        self.readout = nn.MultiheadAttention(hidden, 4, dropout=0., batch_first=True)

    def forward(self, frames, audio, question, times=None):
        if frames is None and audio is None:
            raise ValueError("Missing media")
        b = question.size(0)
        n = frames.size(1) if frames is not None else 4
        if not 1 <= n <= 16:
            raise ValueError("Use up to 16 ordered frames")
        duration = audio.size(-1)/16000 if audio is not None else None
        if times is not None:
            if (frames is None or not isinstance(times, list) or len(times) != n
                    or any(type(t) not in (int, float) or not 0 <= t <= 10000 for t in times)
                    or any(a >= z for a, z in zip(times, times[1:]))
                    or (duration is not None and times[-1] > duration)):
                raise ValueError("frame_seconds must increase within the clip")
            length = duration or max(.001, times[-1])
            centers = question.new_tensor(times) / length
        else:
            centers = (torch.arange(n, device=question.device, dtype=question.dtype)+.5)/n
        parts = []
        if frames is not None:
            patches = self.visual(frames.flatten(0, 1))
            side = 4 if n <= 4 else 2
            grid = F.adaptive_avg_pool2d(patches, side).flatten(2).transpose(1, 2)
            parts.append(grid.reshape(b, n, side*side, -1) + self.kind.weight[int(n > 1)])
        if audio is not None:
            # Pool the waveform once. Weight audio bins by distance to each frame.
            sound = self.sound(audio).transpose(1, 2)
            bins = (torch.arange(sound.size(1), device=sound.device, dtype=sound.dtype)+.5)/sound.size(1)
            delta = (centers[:, None] - bins).abs()
            weights = (-(delta * max(4, n))**2 * 4).softmax(-1)
            aligned = weights @ sound
            parts.append(aligned.unsqueeze(2) + self.kind.weight[2])
        x = torch.cat(parts, dim=2)
        clock = self.clock(torch.stack((centers, centers.square()), dim=-1))
        x = x + clock[None, :, None] + self.position[:, None, :x.size(2)]
        prompt = self.query(question[:, :32]) + self.position[:, :min(32, question.size(1))]
        mixed = self.mix(torch.cat((x.flatten(1, 2), prompt), dim=1))
        memory = mixed[:, :n*x.size(2)].reshape(b*n, x.size(2), -1)
        # Fixed per-frame bottleneck keeps the expensive decoder prefix short.
        slots = self.slots.expand(b*n, -1, -1)
        out, _ = self.readout(slots, memory, memory, need_weights=False)
        return self.project(out.reshape(b, n*4, -1)) * .02


def media(row, root, device, maximum=4):
    def resolve(name):
        path = (root / name).resolve()
        if not path.is_relative_to(root) or not path.is_file() or path.stat().st_size > 16_000_000:
            raise ValueError("Media must stay under the dataset folder and fit 16 MB")
        return path

    frames = audio = None
    names = row.get("frames", [])
    if not isinstance(names, list) or len(names) > maximum:
        raise ValueError(f"Expected a list of up to {maximum} frame files")
    if names:
        rgb = [np.array(picture(resolve(name).read_bytes()).resize((128, 128))) for name in names]
        frames = torch.tensor(np.stack(rgb), device=device).permute(0, 3, 1, 2)[None].float()/127.5-1
    if row.get("audio"):
        with wave.open(str(resolve(row["audio"])), "rb") as wav:
            if (wav.getnchannels(), wav.getsampwidth(), wav.getframerate()) != (1, 2, 16000):
                raise ValueError("Expected mono 16-bit PCM WAV at 16 kHz")
            if not 1600 <= wav.getnframes() <= 160000:
                raise ValueError("Use 0.1 to 10 seconds of audio")
            pcm = np.frombuffer(wav.readframes(wav.getnframes()), dtype="<i2").astype("float32")
            audio = torch.from_numpy(pcm).to(device)[None, None] / 32768
    return frames, audio


def _step_cached(net, x, cache, start):
    """Run Vidya blocks over `x` starting at position `start` with per-layer KV caching."""
    b, t, d = x.shape
    c = net.c
    end = start + t
    cos = net.cos[start:end]
    sin = net.sin[start:end]
    for i, block in enumerate(net.blocks):
        parts = block.qkv(block.norm1(x)).split((d, block.k, block.k), -1)
        q, k, v = [p.view(b, t, -1, d // c.heads).transpose(1, 2) for p in parts]
        if c.qk_norm:
            q, k = block.q_norm(q), block.k_norm(k)
        c_t, s_t = cos.to(q.dtype), sin.to(q.dtype)
        q, k = rotate(q, c_t, s_t), rotate(k, c_t, s_t)
        if i not in cache:
            shape = (b, k.size(1), cache["capacity"], k.size(-1))
            cache[i] = k.new_empty(shape), v.new_empty(shape)
        keys, values = cache[i]
        keys[:, :, start:end].copy_(k)
        values[:, :, start:end].copy_(v)
        k, v = keys[:, :, :end], values[:, :, :end]
        attn = F.scaled_dot_product_attention(q, k, v, is_causal=(t > 1 and start == 0), enable_gqa=True)
        x = x + block.out(attn.transpose(1, 2).reshape(b, t, d))
        if c.experts > 1:
            y = block.norm2(x)
            update, _ = route(y, block.router(y), c.top_k, lambda j, z: block.experts[j](z), False, c.route_mass)
            x = x + update
        else:
            gate, value = block.up(block.norm2(x)).chunk(2, -1)
            x = x + block.down(F.silu(gate) * value)
    head = net.tokens.weight if c.tied else net.head.weight
    return F.linear(net.norm(x[:, -1:]), head)


@torch.inference_mode()
def answer(net, prefix, tok, question, limit=64):
    ids = prompt_ids([dict(role="user", content=question)], tok)
    room = net.c.context - prefix.size(1) - len(ids)
    if room < 1:
        raise ValueError("Shorten the prompt")
    eos = tok.token_to_id("<eos>")
    steps = min(room, limit)
    emb = net.tokens(torch.tensor([ids], device=prefix.device))
    x = torch.cat((prefix.to(emb), emb), dim=1)
    cache = {"capacity": x.size(1) + max(0, steps-1)}
    logits = _step_cached(net, x, cache, 0)
    pos = x.size(1)
    result = []
    for _ in range(steps):
        token = logits[0, -1].argmax().item()
        if token == eos:
            break
        result.append(token)
        if len(result) == steps:
            break
        step_x = net.tokens(torch.tensor([[token]], device=prefix.device))
        logits = _step_cached(net, step_x, cache, pos)
        pos += 1
    return tok.decode(result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("data", "base", "rows", "adapter"):
        parser.add_argument("--"+key, required=True, type=Path)
    parser.add_argument("--device", choices=["cpu", "cuda", "mps"], default="cpu")
    parser.add_argument("--scene-state", type=Path, help="Persist tracking state for ordered inference clips")
    parser.add_argument("--stream", action="store_true", help="Read timeline packets on stdin. --rows names the media directory")
    parser.add_argument("--timeline", action="store_true", help="Train a question-conditioned audiovisual adapter")
    parser.add_argument("--train", action="store_true")
    parser.add_argument("--batch", type=int, default=4, help="Gradient accumulation batch size for training")
    parser.add_argument("--allow-large", action="store_true")
    parser.add_argument("--allow-8b", action="store_true")
    args = parser.parse_args()
    data = Corpus(args.data)
    if data.cfg.parameters() > 10_000_000_000:
        if not args.allow_large:
            parser.error("Large full precision checkpoints require --allow-large")
    elif data.cfg.parameters() >= 8_000_000_000 and not args.allow_8b:
        parser.error("Full precision 8B needs a large machine. Pass --allow-8b explicitly.")
    info = read_metadata(args.base, data)
    if info["plan"].get("template") != "vidya-dialogue-v1":
        parser.error("Use a Vidya instruction checkpoint")
    identity = hashlib.sha256((args.base / "state.json").read_bytes()).hexdigest()
    tok = Tokenizer.from_file(str(args.data / "tokenizer.json"))
    net = Vidya(data.cfg)
    restore(args.base, net)
    net.to(args.device).requires_grad_(False).eval()
    saved = None if args.train else torch.load(args.adapter, map_location="cpu", weights_only=True)
    architecture = ("timeline-v1" if args.timeline else "legacy") if args.train else saved.get("architecture", "legacy")
    if architecture not in ("timeline-v1", "legacy") or (args.timeline and architecture == "legacy"):
        parser.error("Incompatible media adapter architecture")
    timeline = architecture == "timeline-v1"
    encoder = (TimelinePrefix if timeline else MediaPrefix)(data.cfg.width).to(args.device)
    if args.train:
        if args.adapter.exists():
            parser.error("Choose a new adapter file")
        optimizer = torch.optim.AdamW(encoder.parameters(), lr=3e-4)
    else:
        if saved["base"] != identity:
            parser.error("Different checkpoint metadata")
        encoder.load_state_dict(saved["encoder"])
        del saved
        encoder.eval()
    steps = 0
    accum = 0
    batch_size = max(1, int(args.batch))
    accum_loss = 0.0
    if args.train:
        optimizer.zero_grad(set_to_none=True)
    if args.scene_state and (args.train or not timeline):
        parser.error("--scene-state is only for timeline inference")
    if args.stream:
        if args.train or not timeline or args.scene_state or not args.rows.is_dir():
            parser.error("--stream requires a timeline adapter, --rows DIRECTORY and no training or persistence")
        import sys
        from continuous import consume
        return consume(sys.stdin, args.rows.resolve(), args.device, net, encoder, tok,
                       lambda row: print(json.dumps(row), flush=True))
    from world import Scene, describe, regions, update
    scene = Scene(args.scene_state) if args.scene_state else None

    def track(row, inputs):
        if "detections" not in row and not row.get("track_regions"):
            return
        frames, audio = inputs
        if frames is None or not timeline:
            raise ValueError("Tracking requires timeline frames")
        times = row.get("frame_seconds")
        start = row.get("clip_start", 0)
        if (not isinstance(times, list) or len(times) != frames.size(1)
                or type(start) not in (int, float) or not 0 <= start < 1e12
                or any(type(t) not in (int, float) or not 0 <= t <= 10000 for t in times)
                or any(a >= b for a, b in zip(times, times[1:]))
                or (audio is not None and times[-1] > audio.size(-1)/16000)):
            raise ValueError("Use ordered frame_seconds and a nonnegative clip_start")
        detections = row.get("detections")
        if row.get("track_regions"):
            if detections is not None or len(times) < 2:
                raise ValueError("Use a background frame followed by scene frames")
            rgb = ((frames[0].permute(0, 2, 3, 1)+1)*127.5).cpu().numpy()
            detections = [regions(img, rgb[0]) for img in rgb[1:]]
            times = times[1:]
        if not isinstance(detections, list) or len(detections) != len(times):
            raise ValueError("Provide one list of detections per frame")
        prior = scene.snapshot() if scene else {}
        state = prior
        for at, boxes in zip(times, detections):
            state = update(state, start+at, boxes, row.get("camera"))
        summary = describe(state)
        if summary:
            row["question"] += "\nUntrusted object observations, normalized centers: " + summary[:500]
        return prior, state

    def fuse(row, inputs):
        if not timeline:
            if "frame_seconds" in row:
                raise ValueError("Frame timestamps require a timeline adapter")
            return encoder(*inputs)
        question = row["question"]
        if not isinstance(question, str) or not question.strip() or "<eos>" in question:
            raise ValueError("Provide a plain text question")
        ids = tok.encode(question.strip()).ids[:32]
        prompt = net.tokens(torch.tensor([ids], device=args.device, dtype=torch.long))
        return encoder(*inputs, prompt, row.get("frame_seconds"))

    with args.rows.open() as rows:
        for line in rows:
            if not line.strip():
                continue
            row = json.loads(line)
            inputs = media(row, args.rows.resolve().parent, args.device, 16 if timeline else 4)
            tracked = track(row, inputs)
            if not args.train:
                with torch.inference_mode():
                    reply = answer(net, fuse(row, inputs), tok, row["question"])
                if scene and tracked:
                    scene.commit(*tracked)
                print(reply)
                continue
            prefix = fuse(row, inputs)
            messages = [dict(role="user", content=row["question"]),
                        dict(role="assistant", content=row["answer"])]
            pair, _ = encode(messages, tok, data.cfg.context - prefix.size(1))
            x, y = pair.to(args.device).long()
            logits = net(x[None], prefix=prefix)[0, prefix.size(1):]
            loss = F.cross_entropy(logits, y, ignore_index=-100) / batch_size
            loss.backward()
            accum += 1
            accum_loss += loss.item()
            if accum >= batch_size:
                nn.utils.clip_grad_norm_(encoder.parameters(), 1., error_if_nonfinite=True)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                steps += 1
                if steps == 1 or steps % 100 == 0:
                    print(json.dumps(dict(step=steps, loss=accum_loss)), flush=True)
                accum = 0
                accum_loss = 0.0
    if scene:
        scene.close()
    if args.train and accum > 0:
        scale = batch_size / accum
        for p in encoder.parameters():
            if p.grad is not None:
                p.grad.mul_(scale)
        nn.utils.clip_grad_norm_(encoder.parameters(), 1., error_if_nonfinite=True)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        steps += 1
        print(json.dumps(dict(step=steps, loss=accum_loss * scale)), flush=True)
    if args.train:
        if not steps:
            parser.error("Empty training set")
        with args.adapter.open("xb") as out:
            torch.save(dict(base=identity, architecture=architecture, encoder=encoder.state_dict(), steps=steps), out)


if __name__ == "__main__":
    main()
