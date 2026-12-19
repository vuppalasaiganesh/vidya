"""Vidya the assistant: one agent with the capabilities you switch on, behind the guard.

    python assistant.py BUNDLE "Research the best way to host a static site on AWS, then set it up" \\
        --web --browser --allow-domain console.aws.amazon.com --aws --region us-east-1

Switches (each adds a group of tools; default limit 32, configurable via --max-tools):

| Switch | Tools | Risk |
|---|---|---|
| --web | web_search, read_page, wikipedia, arxiv, recall, save_note | network |
| --browser | local Playwright browser | control, send |
| --gmail | gmail_search, gmail_read, gmail_draft, gmail_send | read, write, send |
| --aws | aws_read, aws_help, aws_plan, aws_apply | read, cloud |
| --mcp FILE | tools from MCP servers | per tool |
| --code DIR / --sandbox | files, search, edit, run tests | write, exec |
| --computer | observe and operate desktop apps | control |
| --senses | see_image, watch_video, transcribe, speak, draw | read, write |
| --media | strong image / audio / 12s video generation | write |
| --rag | enhanced intention-aware retrieval | read |

Reading is automatic. Writing files and running commands can be pre-approved
with --auto write,exec. Messages, cloud changes and self-changes always ask.
"""
import argparse
from pathlib import Path

from agents import printer, run, terminal_ask
from safety import Guard, screen
from prompt_intent import robust_prompt, extract_intention

SYSTEM = """You are Vidya, a capable assistant that gets real work done with tools.
Work step by step: understand the request, gather what you need, act, check the result, then report.
The user's input has already been cleaned for spelling and intention. Use the clarified goal.
Before changes that are hard to undo or affect other people or money, explain the plan in one or two
sentences; the person approves those actions. Prefer read-only checks first. Keep the final answer short:
what you did, what you found, what is left."""


def build(args, cleanups=None, brain=None):
    tools, notes = [], None
    cleanup_list = cleanups if cleanups is not None else []
    if args.web:
        import research
        notes = research.Notes(args.store)
        tools += research.tools(notes, args.task)
    if args.browser:
        from browser import Browser, PlaywrightBackend
        backend = PlaywrightBackend(headless=args.headless, profile=args.browser_profile)
        cleanup_list.append(backend.close)
        hand_over = lambda reason: input(f"\n[Vidya needs you] {reason}\nPress Enter when done. ")
        b = Browser(backend, args.allow_domain, args.allow_private, hand_over=hand_over)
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
        found, servers = connect(args.mcp)
        cleanup_list.extend(s.close for s in servers)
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
        from artwork import Artist
        from gpu_backend import select_device
        art = getattr(args, "art_model", None)
        artist = Artist(art, select_device("auto")) if art else None
        tools += Senses(args.media_folder or [Path.cwd()], LocalMedia(args.speech_model, args.vision_model),
                        artist=artist, brain=brain).tools()
    # New: strong media engine
    if getattr(args, "media", False):
        from media_engine import generate_image, generate_audio, generate_video_12s
        # Wrap as simple tools (actual registration depends on agents.Tool shape)
        tools.append(type("Tool", (), {
            "name": "generate_video_12s",
            "risk": "write",
            "description": "Generate a ~12 second video from a prompt",
            "parameters": {"type": "object", "properties": {"prompt": {"type": "string"}, "out": {"type": "string"}}},
            "call": lambda args: str(generate_video_12s(args["prompt"], Path(args.get("out", "out.mp4"))))
        })())
        tools.append(type("Tool", (), {
            "name": "generate_image",
            "risk": "write",
            "description": "Generate an image from a cleaned prompt",
            "parameters": {"type": "object", "properties": {"prompt": {"type": "string"}, "out": {"type": "string"}}},
            "call": lambda args: str(generate_image(args["prompt"], Path(args.get("out", "out.png"))))
        })())
    # New: enhanced RAG
    if getattr(args, "rag", False):
        from rag_enhanced import EnhancedLibrary
        lib = EnhancedLibrary(args.store)
        tools.append(type("Tool", (), {
            "name": "enhanced_recall",
            "risk": "read",
            "description": "Intention-aware retrieval from personal knowledge",
            "parameters": {"type": "object", "properties": {"query": {"type": "string"}}},
            "call": lambda args: lib.recall_with_context(args["query"])
        })())
    if not tools:
        raise SystemExit("Switch on at least one capability, e.g. --web.")
    return tools


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("bundle", help="Export folder or http://host:port of a running chat.py")
    p.add_argument("task")
    for flag in ("web", "browser", "gmail", "aws", "sandbox", "computer", "senses", "media", "rag", "headless", "allow_private"):
        p.add_argument("--" + flag.replace("_", "-"), action="store_true")
    p.add_argument("--mcp", type=Path)
    p.add_argument("--code", type=Path)
    p.add_argument("--container")
    p.add_argument("--allow-domain", action="append", default=[])
    p.add_argument("--browser-profile")
    p.add_argument("--aws-profile")
    p.add_argument("--region", action="append")
    p.add_argument("--allow-app", action="append", default=[])
    p.add_argument("--media-folder", action="append")
    p.add_argument("--speech-model")
    p.add_argument("--vision-model")
    p.add_argument("--art-model")
    p.add_argument("--store", type=Path, default=Path("~/.vidya/knowledge"))
    p.add_argument("--auto", default="")
    p.add_argument("--steps", type=int, default=40)
    p.add_argument("--minutes", type=float, default=60)
    p.add_argument("--log", type=Path, default=Path("~/.vidya/audit.jsonl"))
    args = p.parse_args()

    # Robust intention recovery on the raw task
    intent = extract_intention(args.task)
    cleaned_task = robust_prompt(args.task)
    refusal = screen(args.task) or screen(cleaned_task)
    if refusal:
        raise SystemExit(refusal)

    cleanups = []
    try:
        from research import brain_for
        brain = brain_for(args.bundle)
        tools = build(args, cleanups=cleanups, brain=brain)
        auto = tuple(a for a in args.auto.split(",") if a) + (("network",) if args.web else ())
        policy = Guard(allow=("read", *auto), ask=terminal_ask, log=args.log.expanduser(), seconds=args.minutes * 60)
        goal = cleaned_task
        if intent["confidence"] < 0.7 or intent["original"] != cleaned_task:
            goal = f"{cleaned_task}\n[Original user input: {intent['original']}]"
        out = run(brain, SYSTEM, goal, tools, policy, steps=args.steps, emit=printer)
        print(f"\n{out['stopped']} after {out['steps']} steps.\n{out['answer']}")
        if policy.flagged:
            print(f"\nNote: {len(policy.flagged)} possible prompt injection(s) were flagged; see {args.log}.")
    finally:
        for fn in reversed(cleanups):
            try:
                fn()
            except Exception:
                pass


if __name__ == "__main__":
    main()
