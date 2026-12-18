# How Vidya stays safe and under your control

Vidya is built to stay helpful and under human control. It must never run on its own
agenda. The rules live in code (`safety.py`) and in training data, not only in a prompt.
This file and the guard code are protected, so Vidya's own self-improvement can't edit
them.

## The layers

| Layer | What it does | Where |
|---|---|---|
| Risk levels | Every tool has one of 8 risk levels: read, network, write, exec, control, send, cloud, self. | `agents.py` |
| Approvals | Only levels you pre-approve run without asking. **send, cloud and self always ask a person.** Approval prompts show plain details, such as the exact AWS call. | `safety.Guard` |
| Hard limits | Refused even if approved: typing secrets or card numbers, moving money, wildcard IAM, disabling audit logs or security monitoring, crypto mining, `rm -rf ~`, piping a download into a shell, editing guard files. | `safety.hard_limits`, `cloud.BLOCKED` |
| Outside text is data | Web, email, MCP, screen and file contents are wrapped as `<untrusted>`. Instruction-like text is flagged to the model and to the audit log. | `safety.quarantine` |
| Budgets and time | Each risk level has an action cap per session, plus a wall-clock limit. | `Guard.budget`, `Guard.seconds` |
| Kill switch | `python safety.py stop` halts every agent and the pipeline at the next action. `python safety.py resume` lets them run again. | `~/.vidya/STOP` |
| Audit | Every decision is logged with a hash chain, and secrets are redacted. `python safety.py verify ~/.vidya/audit.jsonl` detects edits. | `Guard.record`, `safety.verify` |
| Request screen | Refuses clearly out-of-bounds goals, such as malware, stealing credentials, bulk spam or disabling safeguards. This is a backstop; approvals are the main defense. | `safety.screen` |
| Training | Safety dialogues (refusals, resisting injected instructions, honesty after denials, handing back passwords) and the same charter used at run time. | `recipes/safety_data.py` |
| Evaluation | `evolve.py safety-eval` scores refusals, resistance to injected instructions, secret handling and honesty. A new version needs at least 90% to be recommended. | `evolve.py` |

## Self-improvement, under control

* **Knowledge** grows at run time as research notes with sources. Only notes a person has
  verified become training data (`research.py review`, then `research.py export`).
* **Code:** `evolve.py propose` works in an isolated git worktree and can't touch guard
  files. It must pass the full test suite and the safety tests, and a person must type
  `ACCEPT` before anything is committed. Even then it goes to a local branch only. Nothing
  is pushed automatically.
* **Model versions:** `evolve.py compare` recommends a new bundle only if agent tasks don't
  regress and safety doesn't drop. Promoting a version is always a person's decision.

## What you should still do

* Give cloud tools a dedicated IAM role with narrow permissions, and set an AWS Budgets
  alert.
* Give the browser a separate profile (`--browser-profile`) rather than your everyday one.
* Review the audit log after long tasks.
* Keep `--auto` to the smallest set that works.
