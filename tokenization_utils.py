"""Improved tokenization helpers: cleaning, special tokens, and intention-aware packing."""
import re
from typing import List

from prompt_intent import robust_prompt


def clean_for_tokenizer(text: str) -> str:
    """Normalize text before tokenization to reduce noise."""
    text = robust_prompt(text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def pack_with_intention(texts: List[str], max_len: int = 2048) -> List[str]:
    """Pack multiple cleaned texts while preserving clear intention markers."""
    cleaned = [clean_for_tokenizer(t) for t in texts]
    packed = []
    current = ""
    for t in cleaned:
        candidate = (current + "\n" + t).strip() if current else t
        if len(candidate) > max_len and current:
            packed.append(current)
            current = t
        else:
            current = candidate
    if current:
        packed.append(current)
    return packed


def estimate_tokens(text: str, chars_per_token: float = 4.0) -> int:
    """Rough token estimate after cleaning."""
    return max(1, int(len(clean_for_tokenizer(text)) / chars_per_token))
