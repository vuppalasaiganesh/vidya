"""Request-local context selection and draft suggestions. No side effects or model calls."""
import math
import re
from collections import Counter

from dialogue import encode_turns, turns
from grounding import normal, terms

COMMON = set("can could please would should what why how when where tell me you my your our about more explain again this these those".split())


def keywords(text):
    return {w for w in terms(normal(text)) - COMMON if len(w) > 2 or w.isdigit()}


def select_context(messages, engine, pins, reserve):
    """Pack whole exchanges, keeping their original roles and chronology."""
    if not isinstance(messages, list) or any(
            not isinstance(m, dict) or set(m) != {"role", "content"} or m["role"] == "tool"
            for m in messages):
        raise ValueError("Smart context requires plain text turns.")
    segments = turns(messages, final="prompt")
    offset = int(segments[0][0] == "system")
    count = (len(segments) - offset - 1) // 2
    if (not isinstance(pins, list) or len(pins) > 32 or
            any(type(i) is not int or not 0 <= i < count for i in pins)
            or len(set(pins)) != len(pins)):
        raise ValueError("Use up to 32 unique zero-based past exchange indices.")
    head = encode_turns(segments[:offset], engine.tok)[0]
    tail = encode_turns(segments[-1:], engine.tok)[0] + engine.tok.encode("assistant\n").ids
    available = engine.cfg.context - len(head) - len(tail)
    room = available - min(reserve, max(1, engine.cfg.context // 4))
    query = keywords(segments[-1][1])
    matches, counts = [], Counter()
    for i in range(count):
        pos = offset + i * 2
        question, answer = segments[pos][1], segments[pos+1][1]
        user = query & keywords(question)
        shared = user | (query & keywords(answer))
        counts.update(shared)
        matches.append((user, shared))

    def priority(i):
        user, shared = matches[i]
        score = sum((1 + (word in user)) * math.log1p(count / counts[word])
                    for word in sorted(shared))
        return i in pins, i == count - 1, score, i

    chosen = {}
    for i in sorted(range(count), key=priority, reverse=True):
        if room <= 0:
            break
        pos = offset + i * 2
        ids = encode_turns(segments[pos:pos+2], engine.tok)[0]
        if len(ids) <= room:
            chosen[i] = ids
            room -= len(ids)
    kept, ids = messages[:offset], head
    for i in sorted(chosen):
        pos = offset + i * 2
        kept.extend(messages[pos:pos+2])
        ids.extend(chosen[i])
    ids.extend(tail)
    info = dict(exchanges=count, kept=len(chosen), missed_pins=sorted(set(pins)-chosen.keys()),
                selected_tokens=len(ids), recalled=sum(i < count-len(chosen) for i in chosen))
    return kept + messages[-1:], ids, info


# Fixed drafts only. Untrusted messages can influence ranking but never supply commands.
RULES = (
    ("debug error exception traceback crash fails failed bug broken",
     "Find the cause", "Which causes are most likely, and what read-only checks would distinguish them?"),
    ("code function develop implement build python javascript api",
     "Cover edge cases", "Draft a small set of tests for the edge cases in this solution."),
    ("compare comparison versus vs choose better options decision",
     "Compare trade-offs", "Compare the options in a table by cost, risk and effort."),
    ("plan launch project roadmap schedule migrate",
     "Plan the first step", "Break the first milestone into small steps with acceptance criteria."),
    ("research evidence sources study papers references",
     "Review sources", "Which conclusions depend on a single source or need more evidence?"),
    ("write rewrite email draft letter edit",
     "Tighten the draft", "Make the draft shorter while preserving names, numbers and commitments."),
    ("learn teach understand explain example",
     "Practice", "Give me one practice question and wait for my answer."),
)


def next_steps(messages, answer, finish, verification=None, audit=None):
    """Use current intent, recent patterns and unresolved warnings to rank up to three drafts."""
    questions = [normal(m["content"][:3000]) for m in messages if m["role"] == "user"][-4:]
    if not questions:
        return []
    drafts = []
    if finish == "length":
        drafts.append(("Continue", "Continue from the last complete sentence without repeating the answer."))
    if (verification or {}).get("flagged") or (audit or {}).get("flagged"):
        drafts.append(("Resolve warnings", "Recheck the last answer. Separate supported claims from assumptions and correct any errors."))
    vocab = [terms(q) for q in questions]
    reply = terms(normal(answer[:3000]))
    ranked = []
    for triggers, title, draft in RULES:
        words = set(triggers.split())
        current = len(words & vocab[-1])
        repeats = sum(bool(words & v) for v in vocab[:-1])
        related = bool(words & reply)
        if current or related and repeats:
            ranked.append((4*current + repeats + related, title, draft))
    drafts.extend((title, draft) for _, title, draft in sorted(ranked, reverse=True))
    if len(answer) > 800:
        drafts.append(("Summarize", "Summarize the answer in three short bullets."))
    return [dict(title=t, draft=d) for t, d in drafts if normal(d) not in questions][:3]
