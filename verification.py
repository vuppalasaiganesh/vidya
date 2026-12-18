"""Independent, bounded checks on visible prose. No model, network or code execution."""
import re
from datetime import date
from fractions import Fraction

from grounding import normal, numbers, terms, CITE, LINK

NUM = r"-?[0-9]{1,18}(?:\.[0-9]{1,12})?"
EQUATION = re.compile(
    rf"(?<![\w.,+*/%^-])({NUM})[ \t]*([+*/×÷-])[ \t]*({NUM})[ \t]*=[ \t]*({NUM})"
    r"(?![\w%]|[.,]\d|[ \t]*[+*/×÷^=-])")
DAY = r"(Monday|Tuesday|Wednesday|Thursday|Friday|Saturday|Sunday)"
ISO = r"(\d{4}-\d{2}-\d{2})"
CALENDAR = re.compile(rf"\b(?:{DAY},? +{ISO}|{ISO}(?:,? +(?:is +)?| +\(){DAY}\)?)\b", re.I)
DAYS = "Monday Tuesday Wednesday Thursday Friday Saturday Sunday".split()


def calculate(a, op, b):
    if op == "+":
        return a+b
    if op == "-":
        return a-b
    if op in ("*", "×"):
        return a*b
    return a/b


def verify(answer, evidence=(), question=""):
    """Check literal equations, weekday/date pairs and numeric citation attribution."""
    findings = []
    checked = flagged = 0
    truncated = len(answer) > 32000
    text = re.sub(r"```.*?(?:```|$)|`[^`\n]*`", "", answer[:32000], flags=re.S)
    sources = {}
    for i, row in enumerate(evidence[:32], 1):
        if row.get("kind") in ("review", "tool"):
            continue
        body = row.get("text") or row.get("excerpt") or ""
        if body:
            sources[i] = [(terms(s), numbers(s)) for s in
                          re.split(r"(?<=[.!?])\s+|\n+", normal(body[:8000])) if s]

    def record(kind, claim, error):
        nonlocal checked, flagged, truncated
        if checked >= 80:
            truncated = True
            return
        checked += 1
        flagged += bool(error)
        findings.append(dict(kind=kind, claim=claim[:200], issue=error))

    # A pure calculation may have a bare numeric answer instead of an equation.
    expression = re.fullmatch(
        rf"(?:(?:/calc|what is|calculate)\s+)?({NUM}\s*[+*/×÷-]\s*{NUM})\??",
        question.strip()[:512], flags=re.I) if len(question) <= 512 else None
    result = re.fullmatch(rf"({NUM})[.]?", text.strip())
    if expression and result and not truncated:
        text = expression[1] + " = " + result[1]
    for match in EQUATION.finditer(text):
        if checked >= 80:
            truncated = True
            break
        # Skip suffixes of compound expressions.
        if text[max(0, match.start()-40):match.start()].rstrip(" \t").endswith(tuple("+-*/×÷^%")):
            continue
        a, op, b, result = match.groups()
        try:
            exact = calculate(Fraction(a), op, Fraction(b))
            error = "" if exact == Fraction(result) else f"Exact result is {exact}"
        except ZeroDivisionError:
            error = "Division by zero"
        record("Arithmetic", match.group(), error)
    for match in CALENDAR.finditer(text):
        if checked >= 80:
            truncated = True
            break
        first, after, before, last = match.groups()
        try:
            expected = DAYS[date.fromisoformat(after or before).weekday()]
            error = "" if expected.lower() == (first or last).lower() else f"Expected {expected}"
        except ValueError:
            error = "Invalid calendar date"
        record("Calendar", match.group(), error)
    if sources:
        for line in re.split(r"(?<=[.!?])\s+|\n+", text):
            if checked >= 80:
                truncated = True
                break
            refs = {int(r) for r in CITE.findall(line) if len(r) <= 6} & sources.keys()
            if not refs:
                continue
            clean = normal(CITE.sub("", LINK.sub("", line)))
            values = numbers(clean)
            words = {w for w in terms(clean) if w.isalpha() and len(w) >= 3}
            if values and words:
                found = any(values <= figures and len(words & vocab) >= min(2, len(words))
                            for i in refs for vocab, figures in sources[i])
                record("Attribution", line, "" if found else
                       "No single cited passage pairs these figures with matching terms")
    findings.sort(key=lambda item: not item["issue"])
    return dict(checked=checked, flagged=flagged, findings=findings[:12], truncated=truncated)
