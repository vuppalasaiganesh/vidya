"""Constrained / JSON-mode decoding helpers for reliable structured output.

Can be used with inference.py or chat.py to force valid JSON or schema-compliant text.
"""
import json
import re
from typing import Any, Callable, Optional


def extract_json(text: str) -> Optional[dict]:
    """Extract the first valid JSON object from model output."""
    # Prefer fenced blocks
    m = re.search(r"```(?:json)?\s*([\s\S]*?)```", text)
    if m:
        text = m.group(1)
    # Fallback to first { ... }
    start = text.find("{")
    if start == -1:
        return None
    depth = 0
    for i, ch in enumerate(text[start:], start):
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                try:
                    return json.loads(text[start:i + 1])
                except json.JSONDecodeError:
                    return None
    return None


def json_schema_prompt(schema: dict, instruction: str = "") -> str:
    """Build a system/user prompt that strongly encourages valid JSON."""
    schema_str = json.dumps(schema, indent=2)
    return (
        f"{instruction}\n\n"
        "Respond with a single valid JSON object that matches this schema. "
        "Do not include any other text, markdown, or explanation.\n\n"
        f"Schema:\n{schema_str}"
    )


def validate_against_schema(obj: Any, schema: dict) -> bool:
    """Lightweight required-key check (full jsonschema is optional)."""
    required = schema.get("required", [])
    if not isinstance(obj, dict):
        return False
    return all(k in obj for k in required)


def constrained_generate(generate_fn: Callable, schema: dict, max_retries: int = 3):
    """Retry generation until valid JSON matching the schema is produced."""
    prompt = json_schema_prompt(schema)
    for attempt in range(max_retries):
        raw = generate_fn(prompt)
        parsed = extract_json(raw)
        if parsed and validate_against_schema(parsed, schema):
            return parsed, raw
    return None, raw
