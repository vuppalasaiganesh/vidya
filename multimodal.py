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
from model import Vidya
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


def media(row, root, device):
    def resolve(name):
        path = (root / name).resolve()
        if not path.is_relative_to(root) or path.stat().st_size > 16_000_000:
            raise ValueError("Media must stay under the dataset folder and fit 16 MB")
        return path

    frames = audio = None
    names = row.get("frames", [])
    if not isinstance(names, list) or len(names) > 4:
        raise ValueError("Expected a list of up to four frame files")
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


@torch.no_grad()
def answer(net, prefix, tok, question, limit=64):
    ids = prompt_ids([dict(role="user", content=question)], tok)
    room = net.c.context - prefix.size(1) - len(ids)
    if room < 1:
        raise ValueError("Shorten the prompt")
    result = []
    for _ in range(min(room, limit)):
        seq = torch.tensor([ids + result], device=prefix.device)
        token = net(seq, prefix=prefix, last_only=True)[0, -1].argmax().item()
        if token == tok.token_to_id("<eos>"):
            break
        result.append(token)
    return tok.decode(result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("data", "base", "rows", "adapter"):
        parser.add_argument("--"+key, required=True, type=Path)
    parser.add_argument("--device", choices=["cpu", "cuda", "mps"], default="cpu")
    parser.add_argument("--train", action="store_true")
    parser.add_argument("--allow-8b", action="store_true")
    args = parser.parse_args()
    data = Corpus(args.data)
    if data.cfg.parameters() >= 8_000_000_000 and not args.allow_8b:
        parser.error("Full precision 8B needs a large machine. Pass --allow-8b explicitly.")
    info = read_metadata(args.base, data)
    if info["plan"].get("template") != "vidya-dialogue-v1":
        parser.error("Use a Vidya instruction checkpoint")
    identity = hashlib.sha256((args.base / "state.json").read_bytes()).hexdigest()
    tok = Tokenizer.from_file(str(args.data / "tokenizer.json"))
    net = Vidya(data.cfg)
    restore(args.base, net)
    net.to(args.device).requires_grad_(False).eval()
    encoder = MediaPrefix(data.cfg.width).to(args.device)
    if args.train:
        if args.adapter.exists():
            parser.error("Choose a new adapter file")
        optimizer = torch.optim.AdamW(encoder.parameters(), lr=3e-4)
    else:
        saved = torch.load(args.adapter, map_location=args.device, weights_only=True)
        if saved["base"] != identity:
            parser.error("Different checkpoint metadata")
        encoder.load_state_dict(saved["encoder"])
        encoder.eval()
    steps = 0
    with args.rows.open() as rows:
        for line in rows:
            if not line.strip():
                continue
            row = json.loads(line)
            inputs = media(row, args.rows.resolve().parent, args.device)
            if not args.train:
                with torch.no_grad():
                    print(answer(net, encoder(*inputs), tok, row["question"]))
                continue
            optimizer.zero_grad(set_to_none=True)
            prefix = encoder(*inputs)
            messages = [dict(role="user", content=row["question"]),
                        dict(role="assistant", content=row["answer"])]
            pair, _ = encode(messages, tok, data.cfg.context - prefix.size(1))
            x, y = pair.to(args.device).long()
            logits = net(x[None], prefix=prefix)[0, prefix.size(1):]
            loss = F.cross_entropy(logits, y, ignore_index=-100)
            loss.backward()
            nn.utils.clip_grad_norm_(encoder.parameters(), 1., error_if_nonfinite=True)
            optimizer.step()
            steps += 1
            if steps == 1 or steps % 100 == 0:
                print(json.dumps(dict(step=steps, loss=loss.item())), flush=True)
    if args.train:
        if not steps:
            parser.error("Empty training set")
        with args.adapter.open("xb") as out:
            torch.save(dict(base=identity, encoder=encoder.state_dict(), steps=steps), out)


if __name__ == "__main__":
    main()
