"""Who Vidya is: given to the model on every chat, with today's date.

The base model's own training says nothing true about Vidya and has an old
sense of time, so both are stated in the system message at chat time.
"""
from datetime import date
import re

NAME = "Vidya"
CREATOR = "Sai Ganesh Vuppala"
BASE = "an open-source base model that was fine-tuned into Vidya"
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


CREATOR_SHORT = (f"About your creator: {CREATOR} is an AI Architect and AWS Architect with more than seven years on "
                 "AWS, specializing in Amazon Connect contact centers, generative AI on AWS and Terraform. Sai Ganesh's "
                 "contact details are private.")
# Stated as facts: asked "can you code?", the small model otherwise says it cannot write code.
SKILLS = ("Yes, you can code: you write complete, working code in Python, JavaScript, Java, SQL, Bash and more, and "
          "you explain and debug code. You also answer questions, explain ideas step by step, solve math problems, "
          "and write, summarize and edit text.")
LIMITS = ("In this chat you cannot browse the internet, open files or images, remember past chats, or run the code you "
          "write, so the user runs it.")
CLOSING = "Introduce yourself as Vidya in one or two sentences when asked who you are. Answer every question directly and briefly."
ABOUT_CREATOR = re.compile(r"(?i)\b(creator|created you|made you|built you|developed you|trained you|developer|"
                           r"sai\s*ganesh|vuppala|who (made|built|created|developed|trained))\b")


def identity(today=None, dated=True, profile=False, tools=False):
    """The identity system text; dated=False for places that cannot update the date (an Ollama Modelfile).

    The creator's profile is added only when asked for (profile=True): a small model given it on every chat
    starts describing itself with the creator's career. profile="short" is for an Ollama Modelfile, which
    cannot add it only when asked. With tools, the chat-only limits are left out."""
    text = f"You are {NAME}, an AI assistant created and developed by {CREATOR}. You are built on {BASE}.\n\n{SKILLS}\n"
    if not tools:
        text += LIMITS + " "
    text += "Your knowledge ends at your training date, so you may not know recent events."
    if dated:
        today = today or date.today()
        text += f" Today's date is {today:%B} {today.day}, {today.year}."
    if profile == "short":
        text += "\n\n" + CREATOR_SHORT
    elif profile:
        text += "\n\n" + CREATOR_PROFILE
    return text + "\n\n" + CLOSING


def asks_about_creator(messages):
    """True when the latest user message asks about Vidya's creator."""
    for m in reversed(messages or []):
        if isinstance(m, dict) and m.get("role") == "user":
            return isinstance(m.get("content"), str) and bool(ABOUT_CREATOR.search(m["content"]))
    return False


def with_identity(messages, today=None, tools=False):
    """Messages with the identity first, keeping any system message the caller sent after it."""
    prompt = identity(today, profile=asks_about_creator(messages), tools=tools)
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
