"""Compare trained checkpoints on the same held-out assistant tokens."""
import argparse
import math
from pathlib import Path

from evaluate import evaluate
from finetune import Dialogues
from runtime import common, session, read_metadata, restore


def decision(baseline, candidate):
    if (baseline["dataset"] != candidate["dataset"] or baseline["tokens"] != candidate["tokens"]
            or not baseline["tokens"]):
        raise ValueError("Require matched validation examples.")
    return ("review_candidate" if math.isfinite(candidate["loss_nats"])
            and candidate["loss_nats"] < baseline["loss_nats"]
            and candidate["accuracy"] >= baseline["accuracy"] else "keep_baseline")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    common(p)
    for key in ("baseline", "candidate", "train", "valid", "report"):
        p.add_argument("--"+key, required=True, type=Path)
    a = p.parse_args()
    with session(a) as (rt, base):
        data = Dialogues(base, {"train": a.train, "validation": a.valid})
        candidate = read_metadata(a.candidate, base)
        if candidate["plan"].get("dialogues") != data.id:
            raise ValueError("Use the exact dialogue files from this candidate run.")
        read_metadata(a.baseline, base)
        net = rt.build(base, 42)
        scores = []
        for path in (a.baseline, a.candidate):
            restore(path, net)
            scores.append(evaluate(rt, net, data, "validation", 0))
        rt.emit(dict(baseline=scores[0], candidate=scores[1], result=decision(*scores),
                     checkpoints=[str(a.baseline), str(a.candidate)]), a.report)
