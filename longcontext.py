"""Does Vidya really use its long context? Hide a fact in a long text and ask for it.

A random code is placed at several depths inside filler text of several
lengths; the model must return it. A model that only uses the start or end of
its window scores well at depth 0 or 1 and poorly in the middle.

    python longcontext.py BUNDLE --lengths 1000,4000,8000 --depths 0,0.25,0.5,0.75,1
"""
import argparse
import json
import random
import threading

TOPICS = ["the harbor", "the orchard", "the observatory", "the library", "the railway", "the market",
          "the glacier", "the workshop", "the vineyard", "the lighthouse"]
VERBS = ["was repainted", "opened early", "hosted a quiet meeting", "kept careful records", "changed its schedule",
         "welcomed new visitors", "stored old maps", "tested a new lamp", "measured the rainfall", "closed for repairs"]


def filler(rng, chars):
    parts, size = [], 0
    while size < chars:
        s = f"On day {rng.randint(1, 365)}, {rng.choice(TOPICS)} {rng.choice(VERBS)}."
        parts.append(s)
        size += len(s) + 1
    return parts


def case(rng, tokens, depth):
    key, code = rng.choice(["Aurora", "Basalt", "Cobalt", "Delta", "Ember", "Fjord"]), str(rng.randint(10000, 99999))
    parts = filler(rng, tokens * 4)  # about 4 characters per token
    parts.insert(round(depth * len(parts)), f"The access code for project {key} is {code}.")
    question = (" ".join(parts) + f"\n\nWhat is the access code for project {key}? Answer with the number only.")
    return question, code


def evaluate(brain, lengths, depths, repeats=2, seed=0):
    rng = random.Random(seed)
    grid = []
    for tokens in lengths:
        for depth in depths:
            hits = 0
            for _ in range(repeats):
                question, code = case(rng, tokens, depth)
                messages = [dict(role="user", content=question)]
                try:
                    answer, _, _ = brain.complete(messages, [], threading.Event())
                except Exception as exc:  # context full and similar
                    answer = f"error: {exc}"
                hits += code in answer
            grid.append(dict(tokens=tokens, depth=depth, accuracy=hits / repeats))
    return dict(score=sum(g["accuracy"] for g in grid) / len(grid), grid=grid)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("bundle")
    p.add_argument("--lengths", default="1000,4000,8000")
    p.add_argument("--depths", default="0,0.25,0.5,0.75,1")
    p.add_argument("--repeats", type=int, default=2)
    p.add_argument("--million", action="store_true", help="Use packed local sparse inference")
    p.add_argument("--device", choices=["auto","cpu","cuda","mps"], default="auto")
    args = p.parse_args()
    from research import brain_for
    if args.million:
        from inference import Engine
        from agents import LocalBrain
        from sparse_context import extend
        engine = Engine(args.bundle, device=args.device)
        extend(engine)
        brain = LocalBrain(engine, temperature=0, maximum=24)
    else:
        brain = brain_for(args.bundle)
    result = evaluate(brain, [int(x) for x in args.lengths.split(",")],
                      [float(x) for x in args.depths.split(",")], args.repeats)
    for row in result["grid"]:
        print(f"{row['tokens']:>6} tokens, depth {row['depth']:.2f}: {row['accuracy']:.0%}")
    print(json.dumps(dict(score=result["score"])))


if __name__ == "__main__":
    main()
