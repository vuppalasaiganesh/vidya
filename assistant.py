"""Vidya the assistant: one agent with the capabilities you switch on, behind the guard.

Switches include --media (video_engine), --long-context, --reasoning, --rag, etc.
"""
import argparse
from pathlib import Path

from agents import printer, run, terminal_ask
from safety import Guard, screen
from prompt_intent import robust_prompt, extract_intention

SYSTEM = """You are Vidya, a capable assistant that gets real work done with tools.
Work step by step. The user's input has already been cleaned for spelling and intention.
Use tools when they help. Prefer read-only checks first. Keep the final answer concise."""


def build(args, cleanups=None, brain=None):
    tools = []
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
        tools += b.tools()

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
        tools += Senses(args.media_folder or [Path.cwd()],
                        LocalMedia(args.speech_model, args.vision_model),
                        artist=artist, brain=brain).tools()

    # Stronger video engine
    if getattr(args, "media", False) or getattr(args, "video", False):
        from video_engine import generate_video, analyze_video
        tools.append(type("Tool", (), {
            "name": "generate_video",
            "risk": "write",
            "description": "Generate a high-quality short video (5-12s) using open models like LTX-Video",
            "parameters": {"type": "object", "properties": {
                "prompt": {"type": "string"},
                "out": {"type": "string"},
                "duration": {"type": "number"}
            }},
            "call": lambda a: str(generate_video(
                a["prompt"],
                Path(a.get("out", "video.mp4")),
                duration=a.get("duration", 8.0)
            ))
        })())
        tools.append(type("Tool", (), {
            "name": "analyze_video",
            "risk": "read",
            "description": "Analyze a video file",
            "parameters": {"type": "object", "properties": {
                "path": {"type": "string"},
                "question": {"type": "string"}
            }},
            "call": lambda a: analyze_video(Path(a["path"]), a.get("question", "describe"))
        })())

    # Advanced long-context retrieval
    if getattr(args, "long_context", False) or getattr(args, "rag", False):
        from rag_enhanced import EnhancedLibrary
        from long_context import LongContextEngine
        lib = EnhancedLibrary(args.store)
        engine = LongContextEngine(lib)
        tools.append(type("Tool", (), {
            "name": "long_context_retrieve",
            "risk": "read",
            "description": "Hierarchical long-context retrieval and packing",
            "parameters": {"type": "object", "properties": {"query": {"type": "string"}}},
            "call": lambda a: engine.pack_for_model(a["query"])
        })())

    # Test-time reasoning tools
    if getattr(args, "reasoning", False):
        from reasoning import chain_of_thought_prompt, self_consistency
        tools.append(type("Tool", (), {
            "name": "reason_step_by_step",
            "risk": "read",
            "description": "Apply chain-of-thought or self-consistency reasoning",
            "parameters": {"type": "object", "properties": {
                "question": {"type": "string"},
                "mode": {"type": "string"}
            }},
            "call": lambda a: chain_of_thought_prompt(a["question"]) if a.get("mode") != "consistency" else "self-consistency mode (requires generate fn)"
        })())

    if not tools:
        raise SystemExit("Switch on at least one capability.")
    return tools


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("bundle")
    p.add_argument("task")
    for flag in ("web", "browser", "gmail", "aws", "sandbox", "computer", "senses",
                 "media", "video", "rag", "long_context", "reasoning", "headless", "allow_private"):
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

    intent = extract_intention(args.task)
    cleaned_task = robust_prompt(args.task)
    if screen(args.task) or screen(cleaned_task):
        raise SystemExit("Refused by safety screen.")

    cleanups = []
    try:
        from research import brain_for
        brain = brain_for(args.bundle)
        tools = build(args, cleanups=cleanups, brain=brain)
        auto = tuple(a for a in args.auto.split(",") if a)
        policy = Guard(allow=("read", *auto), ask=terminal_ask,
                       log=args.log.expanduser(), seconds=args.minutes * 60)
        goal = cleaned_task
        if intent["original"] != cleaned_task:
            goal += f"\n[Original: {intent['original']}]"
        out = run(brain, SYSTEM, goal, tools, policy, steps=args.steps, emit=printer)
        print(f"\n{out.get('stopped', 'done')} after {out.get('steps', '?')} steps.\n{out.get('answer', '')}")
    finally:
        for fn in reversed(cleanups):
            try:
                fn()
            except Exception:
                pass


if __name__ == "__main__":
    main()
