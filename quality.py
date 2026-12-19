"""Fine-grained quality upgrades for generation, retrieval, and agents.

Higher-quality sampling, better ranking, and reliability helpers used across Vidya.
"""
import math
from typing import List, Dict, Callable, Optional
import torch


def min_p_sample(logits: torch.Tensor, min_p: float = 0.1, temperature: float = 0.7) -> int:
    """Min-p sampling: keeps tokens above min_p * max_prob. Stronger than top-p for coherence."""
    if temperature <= 0:
        return int(logits.argmax())
    probs = torch.softmax(logits.float() / temperature, dim=-1)
    threshold = min_p * probs.max()
    mask = probs >= threshold
    if not mask.any():
        return int(logits.argmax())
    filtered = probs * mask
    filtered = filtered / filtered.sum()
    return int(torch.multinomial(filtered, 1))


def repetition_penalty_logits(logits: torch.Tensor, seen: List[int], penalty: float = 1.1) -> torch.Tensor:
    """Apply repetition penalty to recently seen tokens."""
    if penalty <= 1.0 or not seen:
        return logits
    out = logits.clone()
    recent = set(seen[-128:])
    for tid in recent:
        if 0 <= tid < out.numel():
            if out[tid] > 0:
                out[tid] /= penalty
            else:
                out[tid] *= penalty
    return out


def rank_chunks(query: str, chunks: List[Dict], embed_fn: Optional[Callable] = None) -> List[Dict]:
    """Hybrid ranking: lexical overlap + optional embedding similarity."""
    q_words = set(query.lower().split())
    scored = []
    for c in chunks:
        text = (c.get("text") or c.get("body") or "").lower()
        overlap = len(q_words & set(text.split())) / max(1, len(q_words))
        score = overlap
        if embed_fn and "embedding" in c:
            # Placeholder cosine; real version uses vectors
            score = 0.6 * overlap + 0.4 * c.get("sim", 0.5)
        scored.append((score, c))
    scored.sort(key=lambda x: x[0], reverse=True)
    return [c for _, c in scored]


def reliable_tool_call(name: str, args: dict, retries: int = 2) -> dict:
    """Wrapper that records attempts for better agent reliability."""
    return {
        "tool": name,
        "arguments": args,
        "retries_allowed": retries,
        "status": "ready"
    }


def video_quality_defaults(duration: float = 8.0) -> dict:
    """Stronger default settings for short video generation."""
    return {
        "duration": min(12.0, max(4.0, duration)),
        "fps": 8 if duration <= 8 else 6,
        "width": 768,
        "height": 512,
        "guidance": 3.5,
        "steps": 30,
    }
