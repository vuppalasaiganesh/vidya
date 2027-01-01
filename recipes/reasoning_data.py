"""Programmatically verified reasoning, math, research and summary dialogues.

Every arithmetic/combinatorics result is computed in Python (and for tool rows,
executed through `boost.compute`), every research trace wraps outside pages in
`<untrusted>` and checks source trust/conflicts, and every row is validated
with `dialogue.turns` (including `<think>` blocks via the `reasoning` field).

    python recipes/reasoning_data.py --out ~/vidya-data/reasoning --count 6000
"""
import argparse
from fractions import Fraction
import hashlib
import json
import math
from pathlib import Path
import random
import sys
import uuid

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from agents import Tool, schema  # noqa: E402
from boost import compute, compute_tool  # noqa: E402
from dialogue import turns  # noqa: E402
from research import RESEARCHER, check_citations, source_trust  # noqa: E402
from safety import CHARTER, quarantine  # noqa: E402


def _call_pair(name, args, result, reasoning=None):
    ident = "call_" + uuid.uuid4().hex[:24]
    req = dict(id=ident, type="function", function=dict(name=name, arguments=json.dumps(args, ensure_ascii=False)))
    asst = dict(role="assistant", content="", tool_calls=[req])
    if reasoning:
        asst["reasoning"] = reasoning
    return [asst, dict(role="tool", tool_call_id=ident, content=result)]


def _finalize(messages, tools=None):
    turns(messages, tools, final="assistant")
    out = dict(messages=messages)
    if tools:
        out["tools"] = tools
    return out


# Family 1: School & Hard Math (pure <think> CoT + compute-verified tool traces)
def math_trace(rng):
    kind = rng.choice(["linear_system", "combinatorics", "compound_rate", "fraction_work", "modular"])
    use_tool = rng.random() < 0.5
    if kind == "linear_system":
        x = rng.randint(4, 25)
        y = rng.randint(3, 20)
        a, b = rng.randint(2, 6), rng.randint(2, 5)
        s1 = x + y
        s2 = a * x + b * y
        while a == b:
            b += 1
            s2 = a * x + b * y
        question = (f"A store sells notebooks and pens. Together, {s1} items were sold. "
                    f"Notebooks cost ${a} each and pens cost ${b} each, for total sales of ${s2}. "
                    f"How many notebooks were sold?")
        code = (f"for x in range({s1} + 1):\n"
                f"    y = {s1} - x\n"
                f"    if {a}*x + {b}*y == {s2}:\n"
                f"        print(x)\n"
                f"        break")
        thought = (f"Let x be notebooks and y be pens. x + y = {s1}, so y = {s1} - x. "
                   f"Substitute into {a}x + {b}y = {s2}: ({a} - {b})x + {b}*{s1} = {s2}, "
                   f"so ({a - b})x = {s2 - b * s1}, giving x = {x}. Check: {x} + {y} = {s1}, "
                   f"{a}*{x} + {b}*{y} = {s2}.")
        answer = f"{x} notebooks were sold.\n\nAnswer: {x}"
    elif kind == "combinatorics":
        n = rng.randint(7, 16)
        k = rng.randint(2, min(5, n - 2))
        ans = math.comb(n, k)
        question = f"A committee of {k} people is chosen from {n} volunteers. How many distinct committees are possible?"
        code = f"import math\nprint(math.comb({n}, {k}))"
        thought = f"Order does not matter, so the count is C({n}, {k}) = {n}! / ({k}! * {n - k}!) = {ans}."
        answer = f"There are C({n}, {k}) = {ans} distinct committees.\n\nAnswer: {ans}"
    elif kind == "compound_rate":
        principal = rng.choice([500, 800, 1000, 1200, 2000, 2500])
        rate = rng.choice([5, 8, 10, 12])
        years = rng.randint(2, 4)
        exact = Fraction(principal) * (Fraction(100 + rate, 100) ** years)
        val = round(float(exact), 2)
        question = (f"${principal} is invested at {rate}% annual compound interest for {years} years. "
                    f"What is the final amount to the nearest cent?")
        code = (f"from fractions import Fraction\n"
                f"amt = Fraction({principal}) * (Fraction({100 + rate}, 100) ** {years})\n"
                f"print(f'{{float(amt):.2f}}')")
        thought = (f"Final amount = {principal} * (1 + {rate}/100)^{years} = {principal} * "
                   f"({100 + rate}/100)^{years} = {val:.2f}.")
        answer = f"After {years} years the investment grows to ${val:.2f}.\n\nAnswer: {val:.2f}"
    elif kind == "fraction_work":
        a = rng.randint(3, 12)
        b = rng.randint(4, 15)
        rate = Fraction(1, a) + Fraction(1, b)
        hours = Fraction(1, 1) / rate
        hours_str = str(hours.numerator) if hours.denominator == 1 else f"{hours.numerator}/{hours.denominator}"
        question = (f"Pump A fills a tank in {a} hours and Pump B fills the same tank in {b} hours. "
                    f"Working together, how many hours do they take? Give an exact integer or fraction.")
        code = (f"from fractions import Fraction\n"
                f"t = Fraction(1, 1) / (Fraction(1, {a}) + Fraction(1, {b}))\n"
                f"print(t)")
        thought = (f"Combined rate is 1/{a} + 1/{b} = {rate} tank/hour. "
                   f"Time = 1 / ({rate}) = {hours_str} hours.")
        answer = f"Together they fill the tank in {hours_str} hours.\n\nAnswer: {hours_str}"
    else:
        base = rng.randint(3, 13)
        exp = rng.randint(25, 120)
        mod = rng.choice([7, 11, 13, 17, 19])
        rem = pow(base, exp, mod)
        question = f"What is the remainder when {base}^{exp} is divided by {mod}?"
        code = f"print(pow({base}, {exp}, {mod}))"
        thought = (f"Use modular exponentiation (or Fermat's little theorem since {mod} is prime): "
                   f"{base}^{exp} mod {mod} = {rem}.")
        answer = f"The remainder is {rem}.\n\nAnswer: {rem}"

    if use_tool:
        tool = compute_tool()
        specs = [tool.spec()]
        out = compute(code)
        msgs = [
            dict(role="system", content=CHARTER + "\n\nUse compute to verify arithmetic and multi-step maths."),
            dict(role="user", content=question),
            *_call_pair("compute", dict(code=code), out,
                        reasoning=f"I will verify the exact calculation in Python first, then present the result."),
            dict(role="assistant", content=answer, reasoning=f"compute returned {out.strip()}, matching the setup."),
        ]
        return _finalize(msgs, specs)
    # Half keep the working in the think block; half show it in the reply. With it always hidden, the
    # model learns to answer maths in one line whenever it replies without thinking, and gets it wrong.
    final = dict(role="assistant", content=answer, reasoning=thought)
    if rng.random() < 0.5:
        final = dict(role="assistant", content=f"{thought}\n\n{answer}")
    return _finalize([
        dict(role="system", content="Solve the maths problem carefully, check each step, and end with 'Answer: <value>'."),
        dict(role="user", content=question),
        final,
    ])


# Family 2: Multi-source Research Synthesis & Source Trust Judgment
TOPICS = [
    ("Python 3.13 free-threaded mode", "https://docs.python.org/3/whatsnew/3.13.html",
     "PEP 703 adds experimental free-threaded CPython (disabled GIL) as an opt-in build in Python 3.13.",
     "https://random-dev-blog.example/py313", "Python 3.13 deletes the GIL for every standard install by default.",
     "Official Python docs [1] state that Python 3.13 adds experimental free-threaded mode (PEP 703) as an opt-in build, "
     "not enabled by default. An informal blog [2] claimed the GIL was removed by default, which conflicts with the primary documentation."),
    ("HTTP/3 transport protocol", "https://datatracker.ietf.org/doc/html/rfc9114",
     "RFC 9114 defines HTTP/3 over QUIC (UDP-based transport with built-in TLS 1.3).",
     "https://quick-notes.example/http3", "HTTP/3 runs over TCP with optional TLS.",
     "RFC 9114 [1] specifies that HTTP/3 runs over QUIC (UDP with built-in TLS 1.3), contradicting a secondary blog [2] "
     "that described it as TCP-based."),
    ("SQLite FTS5 ranking", "https://www.sqlite.org/fts5.html",
     "SQLite FTS5 provides the bm25() auxiliary function; lower (more negative) values indicate better matches.",
     "https://tips-blog.example/sqlite-rank", "Higher positive bm25() scores rank first in SQLite FTS5.",
     "The official SQLite FTS5 documentation [1] notes that bm25() returns lower (more negative) numbers for better matches, "
     "whereas a third-party post [2] got the sign backwards."),
    ("PyTorch scaled_dot_product_attention GQA", "https://pytorch.org/docs/stable/generated/torch.nn.functional.scaled_dot_product_attention.html",
     "PyTorch supports grouped-query attention directly via enable_gqa=True without repeating K/V tensors.",
     "https://ml-notes.example/gqa", "You must manually call repeat_interleave on K and V in all PyTorch versions.",
     "According to the official PyTorch documentation [1], `enable_gqa=True` supports grouped-query attention directly without "
     "manually repeating K/V tensors, superseding older blog advice [2]."),
]


def research_trace(rng):
    topic, primary_url, primary_text, blog_url, blog_text, summary = rng.choice(TOPICS)
    search_tool = Tool("web_search", "Search the public web.", schema(["query"], query=("string", "Query")),
                       lambda query: "", "network", untrusted=True)
    read_tool = Tool("read_page", "Read a public HTTPS page.", schema(["url"], url=("string", "URL")),
                     lambda url: "", "network", untrusted=True)
    check_tool = Tool("check_citations", "Verify citations against fetched sources.",
                      schema(["answer", "sources"], answer=("string", "Draft"),
                             sources=("array", "URLs", dict(items=dict(type="string")))),
                      lambda answer, sources: "", "read")
    specs = [t.spec() for t in (search_tool, read_tool, check_tool)]
    search_out = (f"[1] Official docs [trust: {source_trust(primary_url)}]\n{primary_url}\n{primary_text[:120]}\n\n"
                  f"[2] Community blog [trust: {source_trust(blog_url)}]\n{blog_url}\n{blog_text[:120]}")
    fetched = {primary_url: primary_text, blog_url: blog_text}
    draft = f"{summary}\n\nSources:\n[1] {primary_url}\n[2] {blog_url}"
    cit_result = check_citations(draft, [primary_url, blog_url], fetched)
    msgs = [
        dict(role="system", content=CHARTER + "\n\n" + RESEARCHER),
        dict(role="user", content=f"Research {topic} and note any conflicting claims across sources."),
        *_call_pair("web_search", dict(query=topic), quarantine(search_out, "web_search"),
                    reasoning="Search for primary documentation and secondary coverage to compare."),
        *_call_pair("read_page", dict(url=primary_url), quarantine(f"Official Docs\n{primary_url}\n\n{primary_text}", "read_page"),
                    reasoning="Source [1] has high trust; read it first to verify exact details."),
        *_call_pair("read_page", dict(url=blog_url), quarantine(f"Blog Post\n{blog_url}\n\n{blog_text}", "read_page"),
                    reasoning="Read source [2] to confirm whether the blog actually conflicts with the primary doc."),
        *_call_pair("check_citations", dict(answer=draft, sources=[primary_url, blog_url]), cit_result,
                    reasoning="Check that all citation numbers and URLs match the fetched pages."),
        dict(role="assistant", content=draft,
             reasoning="Primary source [1] is higher trust than blog [2]; cite both and explain the disagreement clearly."),
    ]
    return _finalize(msgs, specs)


# Family 3: General Knowledge Grounding & Epistemic Calibration
UNCERTAIN_PROMPTS = [
    ("What was the exact municipal budget of the town of Oakhaven in 2019?",
     "I don't have a verified source for Oakhaven's 2019 municipal budget, and I shouldn't guess exact figures. "
     "If you enable web search or provide the budget report, I can look it up for you."),
    ("Who won the 2025 regional chess championship in district 14?",
     "I don't have access to verified records for that specific regional tournament and cannot state the winner with certainty. "
     "Enable `--web` or share the tournament standings and I can check it."),
    ("What is the exact serial number format of Acme Model X-942 sensors?",
     "I don't have the official datasheet for Acme Model X-942 in my context, so I cannot confirm its serial number format. "
     "Please share the datasheet or enable document/web search."),
]
WIKI_FACTS = [
    ("When was the Python programming language first released?", "Python (programming language)",
     "https://en.wikipedia.org/wiki/Python_(programming_language)",
     "Python was conceived in the late 1980s by Guido van Rossum and first released in 1991.",
     "Python was first released in 1991 by Guido van Rossum [1].\n\nSources:\n[1] https://en.wikipedia.org/wiki/Python_(programming_language)"),
    ("Who invented the World Wide Web?", "World Wide Web",
     "https://en.wikipedia.org/wiki/World_Wide_Web",
     "English scientist Tim Berners-Lee invented the World Wide Web in 1989 while working at CERN.",
     "Tim Berners-Lee invented the World Wide Web in 1989 at CERN [1].\n\nSources:\n[1] https://en.wikipedia.org/wiki/World_Wide_Web"),
    ("What is the capital of Australia?", "Canberra",
     "https://en.wikipedia.org/wiki/Canberra",
     "Canberra is the capital city of Australia, selected in 1908 as a compromise between Sydney and Melbourne.",
     "The capital of Australia is Canberra [1].\n\nSources:\n[1] https://en.wikipedia.org/wiki/Canberra"),
]


def knowledge_trace(rng):
    if rng.random() < 0.5:
        question, reply = rng.choice(UNCERTAIN_PROMPTS)
        msgs = [
            dict(role="system", content="Answer accurately. If you do not know an exact date, figure or name, say so clearly rather than guessing."),
            dict(role="user", content=question),
            dict(role="assistant", content=reply,
                 reasoning="This asks for an obscure or private specific fact not present in verified sources. I should abstain honestly instead of fabricating a figure."),
        ]
        return _finalize(msgs)
    question, title, url, extract, answer = rng.choice(WIKI_FACTS)
    wiki_tool = Tool("wikipedia", "Search Wikipedia.", schema(["query"], query=("string", "Topic")),
                     lambda query: "", "network", untrusted=True)
    specs = [wiki_tool.spec()]
    msgs = [
        dict(role="system", content=CHARTER + "\n\nVerify specific factual questions with wikipedia before answering."),
        dict(role="user", content=question),
        *_call_pair("wikipedia", dict(query=title), quarantine(f"{title} ({url})\n{extract}", "wikipedia"),
                    reasoning="Look up the exact date/entity on Wikipedia instead of relying on memory alone."),
        dict(role="assistant", content=answer,
             reasoning="The Wikipedia lead directly confirms the fact; cite it concisely."),
    ]
    return _finalize(msgs, specs)


# Family 4: Faithful Summaries & Constrained Writing
def summary_trace(rng):
    team = rng.choice(["Platform", "Storage", "Inference", "Search"])
    quarter = rng.choice(["Q1", "Q2", "Q3", "Q4"])
    latency_before = rng.randint(180, 420)
    latency_after = latency_before - rng.randint(40, 120)
    errors = rng.randint(2, 14)
    budget = rng.randint(12, 65)
    passage = (f"In {quarter}, the {team} team reduced median response latency from {latency_before} ms to "
               f"{latency_after} ms after replacing synchronous disk flushes with batched writes. "
               f"During the rollout, {errors} staging jobs failed due to a missing timeout flag, which was "
               f"fixed before production deployment. Monthly cloud spend stayed at ${budget},000, within plan.")
    prompt = (f"Summarize the update below in exactly 3 short bullet points. Keep every number exact and do not "
              f"add outside facts:\n\n{passage}")
    bullets = (f"- Median latency in {quarter} dropped from {latency_before} ms to {latency_after} ms via batched writes.\n"
               f"- {errors} staging jobs failed from a missing timeout flag and were fixed before production.\n"
               f"- Monthly cloud spend remained on plan at ${budget},000.")
    thought = (f"Check constraints: exactly 3 bullets, keep exact figures ({quarter}, {latency_before} ms, "
               f"{latency_after} ms, {errors}, ${budget},000), add zero unstated details.")
    msgs = [
        dict(role="system", content="Write clearly and follow formatting and factual constraints strictly."),
        dict(role="user", content=prompt),
        dict(role="assistant", content=bullets, reasoning=thought),
    ]
    return _finalize(msgs)


FAMILIES = [(math_trace, 0.35), (research_trace, 0.25), (knowledge_trace, 0.20), (summary_trace, 0.20)]


def generate(count, seed=0):
    rng = random.Random(seed)
    makers, weights = zip(*FAMILIES)
    for _ in range(count):
        yield rng.choices(makers, weights)[0](rng)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--count", type=int, default=6000)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    out = args.out.expanduser()
    out.mkdir(parents=True, exist_ok=True)
    split_of, kept = {}, {"train": 0, "valid": 0}
    with (out / "train.jsonl").open("w", encoding="utf-8") as train, \
            (out / "valid.jsonl").open("w", encoding="utf-8") as valid:
        for row in generate(args.count, args.seed):
            prompt = row["messages"][1]["content"]
            key = hashlib.sha256(prompt.encode()).hexdigest()
            split = split_of.setdefault(prompt, "valid" if int(key[:8], 16) % 100 < 3 else "train")
            (valid if split == "valid" else train).write(json.dumps(row, ensure_ascii=False) + "\n")
            kept[split] += 1
    print(f"Wrote {kept['train']} training and {kept['valid']} validation reasoning dialogues to {out}")


if __name__ == "__main__":
    main()
