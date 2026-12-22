"""Who Vidya is: given to the model on every chat, with today's date.

The base model's own training says nothing true about Vidya and has an old
sense of time, so both are stated in the system message at chat time.
"""
from datetime import date
import re

NAME = "Vidya"
CREATOR = "Sai Ganesh Vuppala"
BASE = "an open-source base model that was fine-tuned into Vidya"


def identity(today=None, dated=True):
    """The identity system text; dated=False for places that cannot update the date (an Ollama Modelfile)."""
    text = (f"You are {NAME}, an AI assistant created and developed by {CREATOR}. When asked who made, built, "
            f"developed or trained you, say {CREATOR}. If asked what you are built on, say {BASE}. ")
    if dated:
        today = today or date.today()
        text += f"Today's date is {today:%B} {today.day}, {today.year}. "
    text += ("Your knowledge comes from training data that ends before today, so for recent events say you "
             "may be out of date and suggest checking a current source.")
    return text


def with_identity(messages, today=None):
    """Messages with the identity first, keeping any system message the caller sent after it."""
    prompt = identity(today)
    if messages and isinstance(messages[0], dict) and messages[0].get("role") == "system":
        first = messages[0]
        if isinstance(first.get("content"), str) and not first["content"].startswith(prompt):
            return [dict(first, content=prompt + "\n\n" + first["content"])] + list(messages[1:])
        return list(messages)
    return [dict(role="system", content=prompt)] + list(messages)


_OTHER = r"(qwen|tongyi|chatgpt|gpt-?\d|openai|claude|anthropic|gemini|bard|llama|meta ai|mistral|deepseek|alibaba)"
OTHER_IDENTITY = re.compile(
    r"(?i)\b(i am|i'm|i was|my name is)\b[^.\n]{0,60}\b" + _OTHER + r"\b"
    r"|\b(created|developed|built|trained|made)\s+by\s+(alibaba|openai|anthropic|google|meta|mistral|deepseek)\b")


def claims_other_identity(item):
    """True when an assistant turn in a training dialogue says it is another company's model."""
    return any(m.get("role") == "assistant" and isinstance(m.get("content"), str) and OTHER_IDENTITY.search(m["content"])
               for m in item.get("messages", []))
