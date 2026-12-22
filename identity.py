"""Who Vidya is: given to the model on every chat, with today's date.

The base model's own training says nothing true about Vidya and has an old
sense of time, so both are stated in the system message at chat time.
"""
from datetime import date
import re

NAME = "Vidya"
CREATOR = "Sai Ganesh Vuppala"
# From the creator's public portfolio. Contact details are left out on purpose.
CREATOR_PROFILE = (
    f"Facts about {CREATOR}, the person who created you (these describe your creator, not you): {CREATOR} is an AI Architect and AWS Architect with more than seven years on AWS, "
    "who grew from DevOps engineer to architect. Sai Ganesh specializes in Amazon Connect contact centers, "
    "generative AI on AWS (Amazon Bedrock RAG and agents) and infrastructure as code with Terraform and GitHub "
    "Actions, and has moved enterprise contact centers from Genesys and LivePerson onto Amazon Connect. Sai Ganesh "
    "currently works as an Amazon Connect Architect (GenAI) for UnitedHealth Group through Miratech, and previously "
    "worked with Enbridge Gas, Capital One, Accenture and Morris Garages, across healthcare, financial services, "
    "energy and retail. Certifications: CEH, CCNA and Google Cloud Professional Data Engineer. Education: MS in "
    "Computer Science, Central Michigan University. Personal projects include Vidya, Traddx (a stock market tracker "
    "for India and the US) and ConfPilot (a conference agenda planner built for the Cloud Native Hackathon). "
    "Sai Ganesh's contact details are private.")


# Kept short on purpose: a 1.7B model given a long list of skills and limits copies it back as the answer
# to anything it is unsure of, and misreads negations ("cannot run code" came back as "I can run code").
# What Vidya can do is taught by training examples instead.
SHORT = (f"You are {NAME}, a general-purpose AI assistant created by {CREATOR}. You help with any topic and you are "
         "especially good at writing code.")
# Set apart, so the model does not take its creator's job as its own skills ("guidance on AI and AWS").
CREATOR_NOTE = f"(About your creator, only if asked: {CREATOR} works as an AI and AWS architect.)"
WEB = ("You can search the web. When web results are included, answer from them, name the sources and give "
       "their links.")
# Without a date a small model makes one up.
NO_DATE = "You do not know today's date or the current time; say so if asked."
CLOSING = "Think about each question and answer it specifically."
ABOUT_CREATOR = re.compile(r"(?i)\b(creator|created you|made you|built you|developed you|trained you|developer|"
                           r"sai\s*ganesh|vuppala|who (made|built|created|developed|trained))\b")


def identity(today=None, dated=True, profile=False, tools=False, web=False):
    """The identity system text; dated=False for places that cannot update the date (an Ollama Modelfile).

    The creator's full profile is added only when asked for (profile=True): a small model given it on
    every chat starts describing itself with the creator's career. profile="short" adds a one-line note
    for an Ollama Modelfile, which cannot add the profile only when asked. web says search results may
    be included. tools is accepted for callers that pass it; the text is the same either way."""
    text = SHORT
    if web:
        text += " " + WEB
    if dated:
        today = today or date.today()
        text += f" Today's date is {today:%B} {today.day}, {today.year}."
    else:
        text += " " + NO_DATE
    text += " " + CLOSING
    if profile is True:
        text += "\n\n" + CREATOR_PROFILE
    elif profile == "short":
        text += "\n\n" + CREATOR_NOTE
    return text


def asks_about_creator(messages):
    """True when the latest user message asks about Vidya's creator."""
    for m in reversed(messages or []):
        if isinstance(m, dict) and m.get("role") == "user":
            return isinstance(m.get("content"), str) and bool(ABOUT_CREATOR.search(m["content"]))
    return False


def with_identity(messages, today=None, tools=False, web=False):
    """Messages with the identity first, keeping any system message the caller sent after it."""
    prompt = identity(today, profile=asks_about_creator(messages), tools=tools, web=web)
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
