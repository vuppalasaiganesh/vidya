"""Web-search traces built from real searches, so Vidya stops saying it cannot look things up.

The tool traces in tool_traces.py are all code and computer work: not one of them searches.
The only search training was four hardcoded topics in reasoning_data.py, repeated hundreds of
times, which is why the model denies having the tool. This recipe runs real public searches
and keeps what they return, so the evidence in every trace is genuine.

    python recipes/web_search_data.py --out DIR --count 300

Each trace runs the whole way: the question, the web_search call that answers it, the snippets the
search really returned, and an answer assembled out of them with their links. Training puts its loss
on the assistant turns, so the model learns both when to reach for the tool and how to word the
query. Nothing in an answer is invented: every line is one source's own words. Snippets that read
like instructions are dropped, as they are at chat time.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import random
import re
import sys
import uuid

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from agents import Tool, schema  # noqa: E402
from dialogue import turns  # noqa: E402
from research import RESEARCHER, source_trust  # noqa: E402
from safety import CHARTER, quarantine, suspicious  # noqa: E402

SUBJECTS = {
    "software": ["Python", "PostgreSQL", "Kubernetes", "Terraform", "React", "Node.js", "Rust", "Go",
                 "Docker", "Git", "Ubuntu", "Android", "Django", "FastAPI", "Redis", "Nginx", "SQLite",
                 "TypeScript", "Kafka", "Elasticsearch", "PyTorch", "TensorFlow", "Ansible", "Jenkins",
                 "Vue.js", "Flutter", "Swift", "Kotlin", "GraphQL", "MongoDB", "MySQL", "Prometheus",
                 "Grafana", "Apache Spark", "Next.js", "Tailwind CSS", "Ollama", "llama.cpp", "vLLM",
                 "Hugging Face Transformers", "NumPy", "pandas", "scikit-learn", "OpenCV"],
    "aws": ["Amazon Connect", "Amazon Bedrock", "AWS Lambda", "Amazon S3", "Amazon DynamoDB", "AWS Fargate",
            "Amazon EKS", "AWS Step Functions", "Amazon CloudFront", "AWS IAM", "Amazon RDS", "AWS Glue",
            "Amazon SageMaker", "Amazon EC2", "Amazon SQS", "AWS CloudFormation", "Amazon Route 53",
            "Amazon Polly", "Amazon Lex", "AWS Secrets Manager"],
    "company": ["Nvidia", "Infosys", "Reliance Industries", "Tata Motors", "Micron Technology", "Intel",
                "Samsung Electronics", "Maruti Suzuki", "HDFC Bank", "Zomato", "Wipro", "Adobe",
                "Tata Consultancy Services", "State Bank of India", "Bharti Airtel", "Asian Paints",
                "Sun Pharmaceutical", "Larsen & Toubro", "Advanced Micro Devices", "Qualcomm",
                "Taiwan Semiconductor", "ASML", "Broadcom", "Salesforce"],
    "place": ["Hyderabad", "Bengaluru", "Visakhapatnam", "Chennai", "Amaravati", "Tirupati", "Mumbai", "Pune",
              "Vijayawada", "Warangal", "Kochi", "Jaipur", "Ahmedabad", "Kolkata", "Delhi", "Guntur"],
    "health": ["type 2 diabetes", "vitamin D deficiency", "high blood pressure", "dengue fever",
               "iron deficiency anaemia", "seasonal influenza", "asthma", "migraine"],
    "science": ["James Webb Space Telescope", "CRISPR gene editing", "solid-state batteries", "fusion energy",
                "quantum computing", "mRNA vaccines", "black holes", "monsoon prediction"],
}
SHAPES = {
    "software": ["What is the latest stable version of {}?", "{} release notes", "How do I get started with {}?",
                 "{} documentation", "What changed in the newest {} release?"],
    "aws": ["{} documentation", "How much does {} cost?", "{} quotas and limits", "How do I set up {}?"],
    "company": ["{} latest quarterly results", "{} share price today", "What is the latest news about {}?",
                "Who is the CEO of {}?"],
    "place": ["What is the weather in {} today?", "{} metro rail latest update", "Best time to visit {}",
              "{} population 2026"],
    "health": ["What are the symptoms of {}?", "Latest treatment guidelines for {}", "How is {} diagnosed?"],
    "science": ["What is {}?", "Latest research on {}", "{} recent discoveries"],
}
ASK = ["{}", "{}", "Can you look up: {}", "Search the web: {}", "{} Please check current sources."]


def call_pair(name, args, result):
    ident = "call_" + uuid.uuid4().hex[:24]
    asked = dict(role="assistant", content="",
                 tool_calls=[dict(id=ident, type="function",
                                  function=dict(name=name, arguments=json.dumps(args, ensure_ascii=False)))])
    return [asked, dict(role="tool", tool_call_id=ident, content=result)]


def tools():
    search = Tool("web_search", "Search the public web.", schema(["query"], query=("string", "Query")),
                  lambda query: "", "network", untrusted=True)
    read = Tool("read_page", "Read a public HTTPS page.", schema(["url"], url=("string", "URL")),
                lambda url: "", "network", untrusted=True)
    return [search.spec(), read.spec()]


def usable(row):
    text = f"{row['title']} {row['text']}"
    return (row["text"] and len(row["text"]) > 60 and not suspicious(text)
            and not re.search(r"<[|/]|<tool|<think", text, re.I))


def search(query):
    """(query, real results) or None; the public internet is not always reachable."""
    from public_web import lookup
    try:
        rows = [r for r in lookup(query) if usable(r)]
    except Exception:
        return None
    return (query, rows[:4]) if len(rows) >= 2 else None


def evidence(rows):
    return "\n\n".join(f"[{i}] {r['title'][:110]} [trust: {source_trust(r['url'])}]\n{r['url']}\n{r['text'][:300]}"
                       for i, r in enumerate(rows, 1))


DATELINE = re.compile(r"^\w{3,9} \d{1,2}, \d{4}\s*[·\-–]\s*")


def answer(rows):
    """One line per source, in that source's own words, then the links."""
    lines = []
    for i, row in enumerate(rows, 1):
        said = re.split(r"(?<=[.!?])\s", DATELINE.sub("", row["text"].strip()))[0].strip().rstrip(".")
        if len(said) >= 40:
            lines.append(f"- {said}. [{i}]")
    if len(lines) < 2:
        return None
    listed = "\n".join(f"[{i}] {r['url']}" for i, r in enumerate(rows, 1))
    return "\n".join(lines) + "\n\nSources:\n" + listed


def rows_for(found, rng):
    query, results = found
    asked = rng.choice(ASK).format(query)
    system = CHARTER + "\n\n" + RESEARCHER if rng.random() < 0.5 else (
        "You can search the web. Use web_search for anything current, then answer from what it returns "
        "and give the links.")
    start = [dict(role="system", content=system), dict(role="user", content=asked)]
    said = answer(results)
    if not said:
        return
    whole = start + call_pair("web_search", dict(query=query), quarantine(evidence(results), "web_search"))
    whole.append(dict(role="assistant", content=said))
    item = dict(messages=whole, tools=tools())
    turns(item["messages"], item["tools"], final="assistant")
    yield asked, item


def questions(count, seed):
    rng = random.Random(seed)
    asks = [shape.format(subject) for kind, subjects in SUBJECTS.items()
            for subject in subjects for shape in SHAPES[kind]]
    rng.shuffle(asks)
    return asks[:count]


def generate(count, seed=0, workers=8):
    rng = random.Random(seed)
    with ThreadPoolExecutor(workers) as pool:
        for found in pool.map(search, questions(count, seed)):
            if found:
                yield from rows_for(found, rng)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--count", type=int, default=300, help="Searches to run; each makes one dialogue")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    out = args.out.expanduser()
    out.mkdir(parents=True, exist_ok=True)
    kept = {"train": [], "valid": []}
    for key, item in generate(args.count, args.seed):
        split = "valid" if int(hashlib.sha256(key.encode()).hexdigest()[:8], 16) % 100 < 3 else "train"
        kept[split].append(json.dumps(item, ensure_ascii=False) + "\n")
    for split, lines in kept.items():
        (out / f"{split}.jsonl").write_text("".join(lines), encoding="utf-8")
    (out / "SOURCE.txt").write_text("Snippets returned by public search engines, quoted with their links\n",
                                    encoding="utf-8")
    print(f"Wrote {len(kept['train'])} training and {len(kept['valid'])} validation search dialogues to {out}")


if __name__ == "__main__":
    main()
