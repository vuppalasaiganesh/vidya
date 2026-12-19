"""Preference optimization for Vidya: DPO and ORPO on chosen/rejected reply pairs.

Training runs on the open-weights adapter path:

    python open_weights.py prefer --weights W --profile qwen3-8b --adapter RUN/step-002000 \\
        --pairs pairs.jsonl --run runs/prefer --method dpo

Each line of pairs.jsonl is {"messages": [... ending with a user turn], "chosen": "...",
"rejected": "..."} or {"prompt": "...", "chosen": "...", "rejected": "..."}. Make pairs
with generate_preference_data.py, which keeps only automatically verified answers.

DPO compares against the starting adapter. Its log-probabilities are computed once
before training and cached, so no second copy of the model is held in memory.
"""
import hashlib
import math

import torch
from torch.nn import functional as F


def dpo_loss(policy_chosen, policy_rejected, ref_chosen, ref_rejected, beta=0.1):
    """Direct Preference Optimization (Rafailov et al., 2023) on summed reply log-probabilities."""
    margin = (policy_chosen - ref_chosen) - (policy_rejected - ref_rejected)
    return -F.logsigmoid(beta * margin).mean()


def log_odds(mean_logprob):
    """log(p / (1 - p)) for a per-token mean log-probability, computed stably."""
    mean_logprob = mean_logprob.clamp(max=-1e-6)
    return mean_logprob - torch.log(-torch.expm1(mean_logprob))


def orpo_loss(chosen_mean, rejected_mean, weight=0.1):
    """Odds Ratio Preference Optimization (Hong et al., 2024): SFT loss on the chosen reply
    plus a penalty when the rejected reply's odds approach the chosen reply's."""
    ratio = -F.logsigmoid(log_odds(chosen_mean) - log_odds(rejected_mean))
    return (-chosen_mean + weight * ratio).mean()


def messages_of(row):
    if "messages" in row:
        messages = row["messages"]
    elif isinstance(row.get("prompt"), str):
        messages = [dict(role="user", content=row["prompt"])]
    else:
        raise ValueError("A pair needs messages or a prompt")
    if not messages or messages[-1].get("role") != "user":
        raise ValueError("The prompt must end with a user turn")
    return messages


def encode_reply(messages, reply, tok, context):
    """(ids, labels) for prompt + reply, with loss only on the final reply."""
    from finetune import encode
    from inference import prompt_ids
    row, _ = encode(messages + [dict(role="assistant", content=reply)], tok, context)
    prefix = len(prompt_ids(messages, tok))
    row = row.long()
    row[1, : max(0, prefix - 1)] = -100
    return row


def encode_pair(row, tok, context):
    messages = messages_of(row)
    if not all(isinstance(row.get(k), str) and row[k].strip() for k in ("chosen", "rejected")):
        raise ValueError("A pair needs nonempty chosen and rejected replies")
    return encode_reply(messages, row["chosen"], tok, context), encode_reply(messages, row["rejected"], tok, context)


def split_of(row, valid_share=0.05):
    key = " ".join(m["content"] for m in messages_of(row) if m.get("role") == "user")
    return "valid" if int(hashlib.sha256(key.encode()).hexdigest()[:8], 16) % 1000 < valid_share * 1000 else "train"


def reply_logprob(net, row, device):
    """Summed log-probability of the reply tokens and their count."""
    ids, labels = row[0][None].to(device), row[1][None].to(device)
    logits = net(ids)
    nll = F.cross_entropy(logits.float().flatten(0, 1), labels.flatten(), ignore_index=-100, reduction="none")
    count = (labels != -100).sum()
    return -nll.sum(), count


def pair_loss(method, beta, policy, reference=None):
    """policy = (chosen_sum, chosen_count, rejected_sum, rejected_count); reference = (chosen_sum, rejected_sum)."""
    chosen, chosen_n, rejected, rejected_n = policy
    if method == "dpo":
        return dpo_loss(chosen, rejected, torch.tensor(reference[0]), torch.tensor(reference[1]), beta)
    return orpo_loss(chosen / chosen_n, rejected / rejected_n, beta)


def reward_margin(method, beta, policy, reference=None):
    chosen, chosen_n, rejected, rejected_n = (float(x) for x in policy)
    if method == "dpo":
        return beta * ((chosen - reference[0]) - (rejected - reference[1]))
    return chosen / chosen_n - rejected / rejected_n


if __name__ == "__main__":
    raise SystemExit("Run preference training with: python open_weights.py prefer --help")
