# Agents: coding engine, computer control and teams

Vidya can act, not just answer. All three features share one loop in
[`agents.py`](agents.py): the model either calls tools in the
vidya-dialogue-v1 `<tool_call>` format or answers. Every call goes through a
permission policy and an audit log.

| Feature | What it is for | File |
|---|---|---|
| Coding engine | Fixing bugs, adding features and answering questions about a codebase. It reads, searches, edits and runs tests inside one project folder, and repairs its work until the tests pass | `coding.py` |
| Computer control | Doing tasks in desktop apps for you: clicking, typing, shortcuts, scrolling and opening apps, after you approve each step | `computer.py` |
| Multi-agent collaboration | Bigger jobs. A planner splits the goal, specialists (researcher, coder, tester) work through a shared task board, and a reviewer checks the result before it is accepted | `team.py` |

These need an instruction-tuned model that has learned the tool format. The
TinyStories pilot has not, so expect useful behaviour from a model fine-tuned
on tool-use dialogues (see "Training for agents" below).

## Tasks in local chat

Start the local chat server with --workspace for coding and teams. Desktop
control additionally requires --computer. Set --allow-app for each intended
target. Run only on a trusted computer with a tool-trained model.

Open **Tasks** in the chat header. The default Inspect code mode exposes
only read tools. Edit code and Software team accept an optional check
command. The panel asks before writes, commands and desktop input. Review
the entire request, including its arguments. Stop requests cancellation at
the next safe point and interrupts approval waits. It cannot undo an edit
or terminate a command already running. The panel shows activity and the
final diff, independently of conversation history.

- **Coding.** Ask which tests might be affected by a change. The
  change_impact tool follows static Python imports and relative JavaScript
  and TypeScript imports for up to five hops. It reports possible callers,
  test files and scan limits. Dynamic imports and custom aliases can be
  missed. A requested check runs after the final repair as well.
- **Computer.** Switch to the intended app during the five-second countdown
  at start and after approving input. The operator checks the foreground
  app, window title and display size against its observation. Numbered
  clicks also require matching element data. The wait_for_control tool
  waits up to ten seconds for an exact accessibility label. These checks
  depend on OS metadata and cannot guarantee keyboard focus or detect
  every window change. A screenshot can include other visible windows.
- **Team.** Readers using distinct model instances can work in parallel.
  Coding and testing tasks run individually so workspace writes within a
  team do not race. The result records task dependencies, completion states
  and check outcomes. Approval requires an explicit structured verdict
  and a successful required check if one was specified. A failed or denied
  check leaves review open.

For later validation use python -m unittest test_task_controls test_agents,
then a disposable workspace and the dry-run desktop backend before enabling
real input. These additions have not been tested on the target machine.

## Safety model

* **Risk levels.** Every tool is `read`, `write` (edit files), `exec` (run a
  command) or `control` (mouse and keyboard). Only `read` runs without asking
  unless you opt in with `--auto write`, `--auto exec` or `--auto control`.
* **Workspace lock.** Coding tools resolve every path inside the project
  folder. They refuse `..`, absolute paths, symlinks that point outside and the
  `.git` folder. Reads are paged and files over 1 MB are refused.
* **Commands.** Commands run without a shell from an allowlist (python,
  pytest, npm, make, cargo, go, git read-only commands and similar), with a
  timeout and capped output. Environment variables whose names look like
  secrets (`KEY`, `TOKEN`, `SECRET`, `PASSWORD`, `AUTH`) are removed first.
  `python` can still run any code, which is why `exec` asks by default.
* **Undo.** The first time a file is changed its original is kept, so
  `show_changes` gives a diff and `undo` restores one file or all of them.
* **Computer control.**
  * Input goes only to apps on `--allow-app`.
  * Terminal, Keychain, System Settings, Activity Monitor and password
    managers are always refused.
  * Moving the pointer to the top-left corner stops the run immediately.
  * The agent is told never to enter passwords or payments.
* **Limits.** There is a cap on actions per run (60 by default) and a step
  limit. A run stops if the model repeats the same call three times, and you
  can cancel at any time.
* **Audit.** Each decision is appended as JSON to
  `~/.local/share/vidya/agent-audit.jsonl`: tool, arguments, risk and
  outcome.

## Command line

```sh
# Coding engine: asks before each edit or command, then shows the diff
python agents.py code exports/vidya-8b-int4 "Fix the failing date parsing test" \
    --workspace ~/projects/app --test "python -m pytest -q"

# Team: planner, researcher, coder, tester and reviewer
python agents.py team exports/vidya-8b-int4 "Add a --verbose flag to the CLI" \
    --workspace ~/projects/app --test "python -m pytest -q"

# Computer control (install requirements-agents.txt first)
python agents.py computer exports/vidya-8b-int4 "Make a new note that says hello" --allow-app Notes
python agents.py computer exports/vidya-8b-int4 "..." --dry-run   # records actions only
```

`bundle` can also be `http://host:port` of a running `chat.py`, so the
agent runs on a laptop while the model runs on a GPU machine.

## Chat server API

Start the server with the features you want:

```sh
python chat.py exports/vidya-8b-int4 --workspace ~/projects/app --computer --allow-app Notes
```

`POST /agents/run` streams newline-delimited JSON events:

```json
{"mode": "code", "task": "Fix the failing test", "test": "python -m pytest -q",
 "steps": 24, "auto": [], "read_only": false}
```

* `mode` is `code`, `team` or `computer`.
* `auto` defaults to empty. Each requested risk needs a matching
  `--agent-auto write` or `--agent-auto exec` at startup, loopback binding
  and a global API key. Computer control always asks for every action.

Events have a `type`:

| type | Meaning |
|---|---|
| `start` | The run has begun |
| `plan` | The team's plan |
| `task` | A team task is starting |
| `thought` | Text the model wrote before calling tools |
| `call` | A tool call |
| `result` | What a tool returned |
| `denied` | A call that was refused |
| `approval` | A call waiting for you to approve or deny it |
| `review` | The reviewer's verdict |
| `answer` | An agent's final answer |
| `done` | The run is over, with the final answer and diff |
| `error` | The run failed |

An `approval` event carries an `id`. Answer it within 5 minutes with
`POST /agents/approve {"id": "...", "allow": true}`, or the call is denied. To
stop a run, send `POST /cancel {"id": "<run id from any event>"}`.

## MCP

`mcp_server.py` adds `vidya_code_explore`, so Claude Code and other MCP
clients can ask Vidya about the `--workspace` project. It is read-only: it can
search, read and outline files, but it cannot edit or run anything.

## Multi-machine teams

Roles can use different brains. For example, the reviewer can run on another
machine:

```python
from agents import LocalBrain, Policy, RemoteBrain
from coding import Workspace
from team import Team

team = Team(LocalBrain(engine), Workspace("~/projects/app"), Policy(ask=my_approval),
            brains={"reviewer": RemoteBrain("http://192.168.1.20:8766")})
result = team.solve("Add input validation to the signup form", test="npm test")
```

Independent read-only tasks using different brains can run in parallel.

## Training for agents

The loop uses the same dialogue format as `finetune.py`, which already trains
on tool calls and tool results with assistant-only loss. To teach these tools:

* Fine-tune on dialogues whose `tools` field lists the tool definitions from
  `Workspace.tools()` and `Controls.tools()`, with successful multi-step
  traces.
* Then use `reinforce.py` with rewards from test outcomes, such as
  `CodingAgent.solve()` returning a `check` that starts with `exit code 0`.

## Testing

`python -m unittest test_agents` covers the loop, policy, workspace sandbox,
the coding engine's repair round, computer control on the dry-run backend, the
team protocol, and the HTTP and MCP paths. A scripted model drives these tests,
so they check plumbing and safety, not model quality.

To test real control on macOS, grant your terminal Accessibility (and Screen
Recording for `look`) under System Settings > Privacy & Security.
