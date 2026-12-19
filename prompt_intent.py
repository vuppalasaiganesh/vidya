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


# Ordinary words that sit close to a lexicon word and must never be "corrected".
COMMON = {"red", "mode", "made", "mail", "male", "cod", "core", "cord", "card", "care", "rail", "trail",
          "rain", "gain", "sound", "token", "tokens", "seconds", "second", "stone", "store", "story",
          "pythons", "scenic", "scent", "craft", "create", "creature", "engineer", "context", "contest"}

GOALS = [
    ("video_generation", {"video", "videos", "clip", "clips", "scene", "scenes", "seconds"}),
    ("audio_generation", {"audio", "sound", "voice", "speak", "speech", "music"}),
    ("image_generation", {"image", "images", "picture", "draw", "render", "art", "artwork", "photo"}),
    ("analysis", {"analyze", "analyse", "understand", "explain", "summarize", "summarise"}),
    ("retrieval", {"search", "find", "rag", "retrieve", "memory", "recall"}),
]


def normalize_text(text: str) -> str:
    """Basic cleanup: lower, strip extra spaces, remove zero-width chars."""
    text = re.sub(r"[\u200b-\u200d\ufeff]", "", text)
    text = re.sub(r"\s+", " ", text.strip().lower())
    return text


def tidy(text: str) -> str:
    """Remove zero-width characters and extra spaces, keeping the user's words, case and punctuation."""
    text = re.sub(r"[\u200b-\u200d\ufeff]", "", str(text))
    return re.sub(r"[ \t]+", " ", text).strip()


def correct_spelling(word: str, lexicon: set = LEXICON, cutoff: float = 0.8) -> str:
    """Fix a clear misspelling of a lexicon word ("vdeo" -> "video"); leave every other word alone.

    A real word that merely looks similar ("red", "mode", "rendering") is not changed: the
    match must be close, start with the same letter and be about the same length.
    """
    low = word.lower()
    if low in lexicon or len(low) < 3 or not low.isalpha():
        return word
    if any(low.startswith(w) and len(low) - len(w) <= 3 for w in lexicon):
        return word  # an inflection such as "rendering" or "trained"
    matches = [m for m in get_close_matches(low, lexicon, n=3, cutoff=cutoff)
               if m[0] == low[0] and abs(len(m) - len(low)) <= 2 and low not in COMMON]
    if not matches:
        return word
    return matches[0].capitalize() if word[0].isupper() else matches[0]


def correct_prompt(text: str) -> str:
    """The text with clear misspellings of lexicon words fixed; everything else is kept as written."""
    return re.sub(r"[A-Za-z]+", lambda m: correct_spelling(m.group()), tidy(text))


def extract_intention(raw: str) -> dict:
    """Recover the user's likely intention from noisy input.

    "cleaned" (lower case, typos fixed) is only used to detect goals. "suggested_prompt" keeps
    the user's own words, because models handle typos and a wrong "fix" changes the meaning.
    """
    corrected = correct_prompt(raw)
    cleaned = normalize_text(corrected)
    words = set(re.findall(r"[a-z]+", cleaned))
    goals = []
    for goal, keys in GOALS:
        if words & keys:
            goals.append(goal)
    if not goals:
        goals.append("general_chat")

    # Rough confidence: higher if many lexicon hits
    hits = sum(1 for w in cleaned.split() if w in LEXICON)
    confidence = min(1.0, hits / max(3, len(cleaned.split()) * 0.3))

    return {
        "original": raw,
        "cleaned": cleaned,
        "corrected": corrected,
        "goals": goals,
        "confidence": round(confidence, 2),
        "suggested_prompt": tidy(raw),
    }


def robust_prompt(raw: str, min_confidence: float = 0.3) -> str:
    """The prompt to send on: the user's own words, tidied. Typos are left for the model to read."""
    return tidy(raw)


if __name__ == "__main__":
    examples = [
        "mak a 12s vdeo of a cat jumping",
        "genrate imag of mountian sunset",
        "anlyze this gibberish asdfasdf video clip please",
        "serch my memroy for the trainning plan"
    ]
    for ex in examples:
        print(ex, "->", extract_intention(ex))
