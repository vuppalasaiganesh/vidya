"""Vidya the assistant: one agent with the capabilities you switch on, behind the guard.

    python assistant.py BUNDLE "Research the best way to host a static site on AWS, then set it up" \\
        --web --browser --allow-domain console.aws.amazon.com --aws --region us-east-1

Switches (each adds a group of tools; at most 32 tools in total):

| Switch | Tools | Risk |
|---|---|---|
| --web | web_search, read_page, wikipedia, arxiv, recall, save_note | network |
| --browser | open_page, elements, click, type_into, confirm_click, hand_over | control, send |
| --gmail | gmail_search, gmail_read, gmail_draft, gmail_send | read, write, send |
| --aws | aws_read, aws_help, aws_plan, aws_apply | read, cloud |
| --mcp FILE | every tool from your MCP servers (GitHub, Slack, ...) | per tool |
| --code DIR / --sandbox | files, search, edit, run tests | write, exec |
| --computer | observe and operate desktop apps | control |
| --senses | see_image, watch_video, transcribe, speak, draw | read, write |

Reading is automatic. Writing files and running commands can be pre-approved
with --auto write,exec. Messages, cloud changes and self-changes always ask.
`python safety.py stop` halts every agent at its next action.
"""
import argparse
from pathlib import Path

from agents import printer, run, terminal_ask
from safety import Guard, screen

SYSTEM = """You are Vidya, a capable assistant that gets real work done with tools.
Work step by step: understand the request, gather what you need, act, check the result, then report.
Before changes that are hard to undo or affect other people or money, explain the plan in one or two
sentences; the person approves those actions. Prefer read-only checks first. For cloud work, read the
current state, prepare changes with aws_plan, and apply them one at a time. If something fails, say so
and suggest the next step. Keep the final answer short: what you did, what you found, what is left."""


def build(args):
    tools, notes = [], None
    if args.web:
        import research
        notes = research.Notes(args.store)
        tools += research.tools(notes, args.task)
    if args.browser:
        from browser import Browser, PlaywrightBackend
        b = Browser(PlaywrightBackend(headless=args.headless, profile=args.browser_profile), args.allow_domain,
                    args.allow_private, hand_over=lambda reason: input(f"\n[Vidya needs you] {reason}\nPress Enter when done. "))
        tools += [t for t in b.tools() if not (args.web and t.name == "read_page_text")]
    if args.gmail:
        from gmail import Gmail, service
        tools += Gmail(service()).tools()
    if args.aws:
        import boto3
        from cloud import AWS
        session = boto3.Session(profile_name=args.aws_profile) if args.aws_profile else boto3.Session()
        tools += AWS(session, regions=args.region or ["us-east-1"]).tools()
    if args.mcp:
        from mcp_client import connect
        found, _ = connect(args.mcp)
        tools += found
    if args.code or args.sandbox:
        if args.sandbox:
            from sandbox import Sandbox
            ws = Sandbox(image=args.container)
            print(f"Sandbox: {ws.root}")
        else:
            from coding import Workspace
            ws = Workspace(args.code)
        tools += ws.tools(True, True)
    if args.computer:
        from computer import Controls, MacBackend
        tools += Controls(MacBackend(), apps=args.allow_app).tools()
    if args.senses:
        from local_media import LocalMedia
        from senses import Senses
        tools += Senses(args.media_folder or [Path.cwd()], LocalMedia(args.speech_model, args.vision_model)).tools()
    names = [t.name for t in tools]
    if len(names) != len(set(names)):
        seen, unique = set(), []
        for t in tools:
            if t.name not in seen:
                seen.add(t.name)
                unique.append(t)
        tools = unique
    if not tools:
        raise SystemExit("Switch on at least one capability, e.g. --web.")
    if len(tools) > 32:
        raise SystemExit(f"{len(tools)} tools are switched on; the limit is 32. Use fewer switches or "
                         "list only some MCP tools with \"tools\" in the MCP file.")
    return tools


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("bundle", help="Export folder, or http://host:port of a running chat.py")
    p.add_argument("task")
    for flag in ("web", "browser", "gmail", "aws", "sandbox", "computer", "senses", "headless", "allow_private"):
        p.add_argument("--" + flag.replace("_", "-"), action="store_true")
    p.add_argument("--mcp", type=Path, help="MCP servers JSON file")
    p.add_argument("--code", type=Path, help="Project folder for coding tools")
    p.add_argument("--container", help="Container image for --sandbox commands, e.g. python:3.12-slim")
    p.add_argument("--allow-domain", action="append", default=[], help="Limit the browser to these sites")
    p.add_argument("--browser-profile", help="Dedicated browser profile folder for Vidya")
    p.add_argument("--aws-profile")
    p.add_argument("--region", action="append")
    p.add_argument("--allow-app", action="append", default=[])
    p.add_argument("--media-folder", action="append")
    p.add_argument("--speech-model")
    p.add_argument("--vision-model")
    p.add_argument("--store", type=Path, default=Path("~/.vidya/knowledge"))
    p.add_argument("--auto", default="", help="Pre-approve: write, exec, control, network")
    p.add_argument("--steps", type=int, default=40)
    p.add_argument("--minutes", type=float, default=60)
    p.add_argument("--log", type=Path, default=Path("~/.vidya/audit.jsonl"))
    args = p.parse_args()
    refusal = screen(args.task)
    if refusal:
        raise SystemExit(refusal)
    tools = build(args)
    auto = tuple(a for a in args.auto.split(",") if a) + (("network",) if args.web else ())
    policy = Guard(allow=("read", *auto), ask=terminal_ask, log=args.log.expanduser(), seconds=args.minutes * 60)
    from research import brain_for
    out = run(brain_for(args.bundle), SYSTEM, args.task, tools, policy, steps=args.steps, emit=printer)
    print(f"\n{out['stopped']} after {out['steps']} steps.\n{out['answer']}")
    if policy.flagged:
        print(f"\nNote: {len(policy.flagged)} possible prompt injection(s) were flagged; see {args.log}.")


if __name__ == "__main__":
    main()
