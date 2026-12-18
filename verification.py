"""Independent, bounded checks on visible prose. No model, network or code execution."""
import re
from datetime import date
from fractions import Fraction

from grounding import normal, numbers, terms, CITE, LINK, NUMBER

NUM = r"-?[0-9]{1,18}(?:\.[0-9]{1,12})?"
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


# Accept only small arithmetic trees. Decimal text is converted directly into fractions.
def exact(expression):
    import ast
    expression = expression.strip().replace("×", "*").replace("÷", "/")
    if len(expression) > 180 or not re.fullmatch(r"[0-9.+*/() \t-]+", expression):
        raise ValueError("Unsupported expression")
    try:
        tree = ast.parse(expression, mode="eval")
    except (SyntaxError, RecursionError) as exc:
        raise ValueError("Invalid arithmetic") from exc
    if sum(1 for _ in ast.walk(tree)) > 64:
        raise ValueError("Expression too large")
    ops = {ast.Add: "+", ast.Sub: "-", ast.Mult: "*", ast.Div: "/"}

    def visit(node):
        if isinstance(node, ast.Constant):
            literal = ast.get_source_segment(expression, node)
            if literal and re.fullmatch(NUM, literal):
                return Fraction(literal)
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
            return (-1 if isinstance(node.op, ast.USub) else 1) * visit(node.operand)
        if isinstance(node, ast.BinOp) and type(node.op) in ops:
            return calculate(visit(node.left), ops[type(node.op)], visit(node.right))
        raise ValueError("Unsupported arithmetic")

    return visit(tree.body)


def figure_key(line):
    """Conservative comparison of matching phrases with just one numeric slot."""
    clean = normal(CITE.sub("", LINK.sub("", line))).strip(" .!?")
    if len(clean) > 300 or len([w for w in terms(clean) if w.isalpha()]) < 2:
        return None
    matches = list(NUMBER.finditer(clean))
    if len(matches) != 1:
        return None
    m = matches[0]
    raw = m.group().replace(",", "")
    if len(raw) > 32:
        return None
    key = clean[:m.start()] + ("#%" if raw.endswith("%") else "#") + clean[m.end():]
    return key, Fraction(raw.rstrip("%"))


def verify(answer, evidence=(), question=""):
    """Check literal equations, weekday/date pairs and numeric citation attribution."""
    findings = []
    checked = flagged = 0
    truncated = len(answer) > 32000
    text = re.sub(r"```.*?(?:```|$)|`[^`\n]*`", "", answer[:32000], flags=re.S)
    sources, facts = {}, {}
    truncated |= len(evidence) > 32
    for i, row in enumerate(evidence[:32], 1):
        if row.get("kind") in ("review", "tool"):
            continue
        body = row.get("text") or row.get("excerpt") or ""
        if body:
            truncated |= len(body) > 8000
            passages = re.split(r"(?<=[.!?])\s+|\n+", normal(body[:8000]))
            sources[i] = [(terms(s), numbers(s)) for s in passages if s]
            for passage in passages:
                key = figure_key(passage)
                if key:
                    facts.setdefault(key[0], {}).setdefault(key[1], set()).add(i)

    def record(kind, claim, error):
        nonlocal checked, flagged, truncated
        if checked >= 80:
            truncated = True
            return
        checked += 1
        flagged += bool(error)
        findings.append(dict(kind=kind, claim=claim[:200], issue=error))

    result = re.fullmatch(rf"({NUM})[.]?", text.strip())
    if result and len(question) <= 220 and not truncated:
        expr = re.sub(r"^(?:/calc|what is|calculate)\s+", "", question.strip(), flags=re.I).rstrip("?")
        if re.fullmatch(r"[0-9.+*/×÷() \t-]{1,180}", expr) and re.search(r"[+*/×÷-]", expr[1:]):
            text = expr + " = " + result[1]

    # Scan backwards from the equals sign, bounded independently of sentence length.
    for match in re.finditer(rf"(?<![=<>!])=[ \t]*({NUM})(?![\w%]|[.,]\d|[ \t]*[+*/×÷^=-])", text):
        if checked >= 80:
            truncated = True
            break
        prefix = text[max(0, match.start()-182):match.start()]
        before = re.split(r"(?<=[.!?])\s+|\n+", prefix)[-1]
        left = re.search(r"[0-9.+*/×÷() \t-]+$", before)
        if not left or (left.start() and before[left.start()-1].isalnum() and not left.group()[0].isspace()):
            continue
        expr = left.group().strip()
        if (not re.search(r"[+*/×÷-]", expr[1:]) or
                (left.start() and before[left.start()-1] in ",^%") or
                (not left.start() and len(before) == 182)):
            continue
        try:
            expected = exact(expr)
            error = "" if expected == Fraction(match[1]) else f"Exact result is {expected}"
        except ValueError:
            continue
        except ZeroDivisionError:
            error = "Division by zero"
        record("Arithmetic", expr+" "+match.group(), error)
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
    seen, conflicted = {}, set()
    lines = re.split(r"(?<=[.!?])\s+|\n+", text)
    for line in lines:
        key = figure_key(line)
        if not key:
            continue
        phrase, value = key
        if seen.setdefault(phrase, value) != value:
            record("Consistency", line, "A matching statement in this answer gives a different figure")
        values = facts.get(phrase, {})
        disagreements = sorted(i for v, ids in values.items() if v != value for i in ids)
        if disagreements:
            conflicted.add(line)
            record("Source conflict", line, "Matching wording with different figures in " +
                   ", ".join(f"[{i}]" for i in disagreements[:5]))
    if sources:
        for line in lines:
            if checked >= 80:
                truncated = True
                break
            refs = {int(r) for r in CITE.findall(line) if len(r) <= 6} & sources.keys()
            if not refs or line in conflicted:  # already flagged once as a source conflict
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
    uncertainty = ("review" if flagged else "partial" if truncated else
                   "limited" if checked else "unassessed")
    return dict(checked=checked, flagged=flagged, findings=findings[:12], truncated=truncated,
                uncertainty=uncertainty)
