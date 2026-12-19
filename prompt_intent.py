"""Robust prompt understanding: spelling correction, gibberish recovery, and intention extraction.

Even messy, misspelled, or near-gibberish user input is normalized into a clear intention
before being sent to the model, tools, or RAG.
"""
import re
from difflib import get_close_matches
from typing import Optional


# Common technical / everyday terms for fuzzy correction
LEXICON = {
    "video", "audio", "image", "generate", "create", "make", "draw", "render",
    "analyze", "understand", "explain", "summarize", "search", "find", "code",
    "python", "model", "train", "finetune", "rag", "retrieve", "memory",
    "seconds", "clip", "scene", "prompt", "intention", "token", "correct",
    "spelling", "gibberish", "context", "powerful", "strong", "engine"
}


def normalize_text(text: str) -> str:
    """Basic cleanup: lower, strip extra spaces, remove zero-width chars."""
    text = re.sub(r"[\u200b-\u200d\ufeff]", "", text)
    text = re.sub(r"\s+", " ", text.strip().lower())
    return text


def correct_spelling(word: str, lexicon: set = LEXICON, cutoff: float = 0.6) -> str:
    """Fuzzy-match a single word against the lexicon."""
    if word in lexicon or len(word) < 3:
        return word
    matches = get_close_matches(word, lexicon, n=1, cutoff=cutoff)
    return matches[0] if matches else word


def correct_prompt(text: str) -> str:
    """Correct spelling of words in a prompt using the lexicon."""
    words = re.findall(r"\b\w+\b", normalize_text(text))
    corrected = [correct_spelling(w) for w in words]
    return " ".join(corrected)


def extract_intention(raw: str) -> dict:
    """Recover the user's likely intention from noisy or gibberish input.

    Returns a structured dict with cleaned prompt, detected goals, and confidence.
    """
    cleaned = correct_prompt(raw)
    goals = []
    if any(k in cleaned for k in ("video", "clip", "scene", "seconds")):
        goals.append("video_generation")
    if any(k in cleaned for k in ("audio", "sound", "voice", "speak")):
        goals.append("audio_generation")
    if any(k in cleaned for k in ("image", "picture", "draw", "render", "art")):
        goals.append("image_generation")
    if any(k in cleaned for k in ("analyze", "understand", "explain", "summarize")):
        goals.append("analysis")
    if any(k in cleaned for k in ("search", "find", "rag", "retrieve", "memory")):
        goals.append("retrieval")
    if not goals:
        goals.append("general_chat")

    # Rough confidence: higher if many lexicon hits
    hits = sum(1 for w in cleaned.split() if w in LEXICON)
    confidence = min(1.0, hits / max(3, len(cleaned.split()) * 0.3))

    return {
        "original": raw,
        "cleaned": cleaned,
        "goals": goals,
        "confidence": round(confidence, 2),
        "suggested_prompt": cleaned or raw.strip()
    }


def robust_prompt(raw: str, min_confidence: float = 0.3) -> str:
    """Return a cleaned prompt ready for the model. Falls back to original if too noisy."""
    info = extract_intention(raw)
    if info["confidence"] >= min_confidence:
        return info["suggested_prompt"]
    return raw.strip()


if __name__ == "__main__":
    examples = [
        "mak a 12s vdeo of a cat jumping",
        "genrate imag of mountian sunset",
        "anlyze this gibberish asdfasdf video clip please",
        "serch my memroy for the trainning plan"
    ]
    for ex in examples:
        print(ex, "->", extract_intention(ex))
