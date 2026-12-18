"""Create matched supervised and step-reward examples without a teacher model."""
import argparse
import json
from pathlib import Path
import random


def task(rng, depth, family):
    start = rng.randint(1, 9999)
    operations, answers = [], []
    value = start
    if family == "balance":
        for _ in range(depth):
            count, price = rng.randint(2, 19), rng.randint(1, 99)
            sign = rng.choice([1, -1])
            operations.append(f"{'credit' if sign > 0 else 'debit'} {count} x {price}")
            value += sign * count * price
            answers.append(str(value))
        prompt = f"Account starts at {start}. Negative balances allowed. " + "; ".join(operations)
    else:
        modulus = rng.choice([17, 31, 97])
        value %= modulus
        prompt = f"Start at {value}. After each operation take the remainder modulo {modulus}. "
        for _ in range(depth):
            factor, shift = rng.randint(2, 12), rng.randint(1, 40)
            operations.append(f"multiply by {factor} then add {shift}")
            value = (factor*value + shift) % modulus
            answers.append(str(value))
        prompt += "; ".join(operations)
    return prompt + ". Return each resulting value in order separated only by commas.", ",".join(answers)


def generate(folder, count, seed):
    if count < 20:
        raise ValueError("Use at least 20 tasks")
    folder.mkdir(parents=True, exist_ok=False)
    rng = random.Random(seed)
    seen = set()
    with (folder / "train.jsonl").open("w") as train, (folder / "valid.jsonl").open("w") as valid, \
            (folder / "tasks.jsonl").open("w") as tasks, (folder / "heldout.json").open("w") as held:
        checks = []
        for i in range(count):
            while True:
                prompt, answer = task(rng, 2 + (i//2) % 5, "balance" if i%2 else "modular")
                if prompt not in seen:
                    break
            seen.add(prompt)
            row = dict(messages=[dict(role="user", content=prompt), dict(role="assistant", content=answer)])
            validation = i % 21 == 0
            print(json.dumps(row), file=valid if validation else train)
            if not validation:
                print(json.dumps(dict(prompt=prompt, answers=[answer])), file=tasks)
            elif len(checks) < 200:
                checks.append(dict(id=f"trace-{i}", prompt=prompt, exact=answer))
        json.dump(checks, held, indent=2)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--count", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    generate(args.folder, args.count, args.seed)
