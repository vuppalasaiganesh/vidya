"""Bounded, local evidence checks. Text overlap never proves factual accuracy."""
import re
import unicodedata

CITE = re.compile(r"\[([0-9]+)\]")
LINK = re.compile(r"https?://[^\s<>\]\)]+")
NUMBER = re.compile(r"(?<!\w)[+-]?\d+(?:,\d{3})*(?:\.\d+)?%?(?!\w)")
QUOTE = re.compile(r'["“]([^"”\n]{8,300})["”]')
STOP = set("a an at for from by is be was were to as with on in of and or that this are it the has have had".split())
NEG = {"no", "not", "never", "without", "cannot"}


def normal(text):
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def terms(text):
    return set(re.findall(r"[^\W_]+", text)) - STOP


def numbers(text):
    return {n.replace(",", "") for n in NUMBER.findall(text)}


def audit_answer(answer, evidence):
    """Inspect visible text against exactly the numbered references supplied to the model."""
    indexed = {}
    for index, row in enumerate(evidence, 1):
        if row.get("kind") == "review" or (row.get("kind") == "tool" and row.get("title") == "Document search"):
            continue
        body = normal(row.get("text") or row.get("excerpt") or "")
        if body:
            indexed[index] = (body, terms(body), numbers(body), row.get("url"))
    issues = []
    count = flagged = 0
    truncated = len(answer) > 32000
    visible = re.sub(r"```.*?(?:```|$)", "", answer[:32000], flags=re.S)
    # Keep trailing citations attached even when written after the period.
    visible = re.sub(r"([.!?]) +((?:\[\d+\] *)+)", r" \2\1 ", visible)
    for line in re.split(r"(?<=[.!?])\s+|\n+", visible):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if count >= 100:
            truncated = True
            break
        count += 1
        markers = CITE.findall(line)
        ids = {int(m) if len(m) <= 6 else -1 for m in markers}
        candidates = [indexed[i] for i in sorted(ids) if i in indexed] if ids else list(indexed.values())
        clean = normal(LINK.sub("", CITE.sub("", line)))
        words = terms(clean)
        figures = numbers(clean)
        reasons = []
        if ids - indexed.keys():
            reasons.append("Citation has no matching evidence")
        if indexed and not ids and (len(words) >= 4 or figures):
            reasons.append("No inline citation")
        if candidates:
            texts, vocab, values, urls = zip(*candidates)
            missing = figures - set().union(*values)
            if missing:
                reasons.append("Figures absent from evidence · " + ", ".join(sorted(missing)[:5])[:100])
            if any(not any(q in text for text in texts) for q in QUOTE.findall(clean)):
                reasons.append("Quotation absent from evidence")
            if any(url.rstrip(".,;:!?") not in urls for url in LINK.findall(line)):
                reasons.append("Link does not match a source")
            if len(words) >= 4 and max(len(words & v) for v in vocab) / len(words) < .35:
                reasons.append("Little wording in common with evidence")
            if len(candidates) == 1 and len(words & vocab[0]) >= 3 and len(texts[0]) <= 240:
                if bool(words & NEG) != bool(vocab[0] & NEG):
                    reasons.append("Possible difference in negation")
        if reasons:
            flagged += 1
            if len(issues) < 12:
                issues.append(dict(claim=line[:260], reasons=reasons))
    state = ("review" if flagged else "no_evidence" if not indexed else
             "incomplete" if truncated or not count else "no_flags")
    return dict(state=state, sources=len(indexed), sentences=count, flagged=flagged,
                issues=issues, truncated=truncated)
