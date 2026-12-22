"""Single-GPU pilot only. Run inside an interactive cloud notebook."""
import argparse
from dataclasses import asdict
import hashlib
from pathlib import Path
import torch
from torch.nn import functional as F
from tokenizers import Tokenizer, models, pre_tokenizers, trainers, decoders
from model import Vidya, PILOT as C


def prepare(folder):
    raw = (folder / "corpus.txt").read_bytes()
    if not 100_000 <= len(raw) <= 50_000_000:
        raise ValueError("Use a 100 KB to 50 MB UTF-8 pilot corpus.")
    lines = [s for s in raw.decode("utf8").splitlines() if s.strip()]
    if len(lines) < 100:
        raise ValueError("Use at least 100 nonempty documents, one per line.")
    split = int(len(lines)*0.95)
    path = folder / "tokenizer.json"
    if not path.exists():
        if (folder / "latest.pt").exists():
            raise ValueError("Missing checkpoint tokenizer. Restore it before resuming.")
        tok = Tokenizer(models.BPE())
        tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
        tok.decoder = decoders.ByteLevel()
        tok.train_from_iterator(iter(lines[:split]), trainers.BpeTrainer(
            vocab_size=C.vocab, initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
            special_tokens=["<eos>"]))
        tok.save(str(path.with_suffix(".tmp")))
        path.with_suffix(".tmp").replace(path)
    tok = Tokenizer.from_file(str(path))
    def encode(rows):
        ids = []
        for row in rows:
            ids.extend(tok.encode(row).ids)
            ids.append(tok.token_to_id("<eos>"))
        if len(ids) <= C.context:
            raise ValueError("Each split needs more than 256 tokens.")
        return torch.tensor(ids, dtype=torch.int32)
    return (encode(lines[:split]), encode(lines[split:]),
            hashlib.sha256(raw + path.read_bytes()).hexdigest())


def loss(net, data, rng):
    starts = torch.randint(len(data)-C.context, (4, 1), generator=rng)
    ids = data[starts + torch.arange(C.context+1)].long().cuda()
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=torch.cuda.is_bf16_supported(including_emulation=False)):
        logits = net(ids[:, :-1])
        return F.cross_entropy(logits.flatten(0, 1), ids[:, 1:].reshape(-1))


def main(folder, steps):
    if not torch.cuda.is_available():
        raise RuntimeError("Select a cloud GPU runtime. No CPU or Mac training fallback.")
    torch.manual_seed(42)
    train, valid, fingerprint = prepare(folder)
    net = Vidya(C).cuda()
    opt = torch.optim.AdamW(net.parameters(), lr=0.0003)
    rng = torch.Generator().manual_seed(123)
    path = folder / "latest.pt"
    start = 0
    if path.exists():
        state = torch.load(path, map_location="cpu", weights_only=True)
        if state["config"] != asdict(C) or state["fingerprint"] != fingerprint:
            raise ValueError("Corpus, tokenizer or config changed. Use a fresh run folder.")
        net.load_state_dict(state["model"])
        opt.load_state_dict(state["optimizer"])
        rng.set_state(state["rng"])
        start = state["step"]
        del state
    print(f"Starting at step {start} of {steps}", flush=True)
    for step in range(start+1, steps+1):
        net.train()
        opt.zero_grad(set_to_none=True)
        value = loss(net, train, rng)
        value.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        if step % 100 == 0 or step == steps:
            net.eval()
            with torch.no_grad():
                probe = torch.Generator().manual_seed(321)
                score = torch.stack([loss(net, valid, probe) for _ in range(8)]).mean()
            print(f"{step} train={value.item():.4f} validation={score.item():.4f}", flush=True)
            temp = path.with_suffix(".tmp")
            torch.save(dict(step=step, config=asdict(C), fingerprint=fingerprint,
                            model=net.state_dict(), optimizer=opt.state_dict(),
                            rng=rng.get_state()), temp)
            temp.replace(path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("--steps", type=int, default=500)
    args = parser.parse_args()
    main(args.folder, args.steps)
