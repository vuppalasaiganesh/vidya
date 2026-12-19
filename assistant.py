"""Vidya the assistant: one agent with the capabilities you switch on, behind the guard.

    python assistant.py BUNDLE "Research the best way to host a static site on AWS, then set it up" \\
        --web --browser --allow-domain console.aws.amazon.com --aws --region us-east-1

    python assistant.py BUNDLE "Inspect the dashboard" \\
        --remote-browser http://127.0.0.1:9222 --takeover-port 8788 --plugins plugins.json

Switches (each adds a group of tools; default limit 32, configurable via --max-tools):

| Switch | Tools | Risk |
|---|---|---|
| --web | web_search, read_page, wikipedia, arxiv, recall, save_note | network |
| --browser | local Playwright browser (open_page, elements, click, select_option, ...) | control, send |
| --remote-browser URL | remote CDP/WebSocket browser + optional live --takeover-port UI | control, send |
| --browser-docker | isolated Docker Chromium remote browser | control, send |
| --gmail | gmail_search, gmail_read, gmail_draft, gmail_send | read, write, send |
| --aws | aws_read, aws_help, aws_plan, aws_apply | read, cloud |
| --mcp FILE | every tool from your stdio or HTTP MCP servers (GitHub, Slack, ...) | per tool |
| --plugins PATH | unified plugins/connectors manifest or folder with circuit breakers | per tool |
| --code DIR / --sandbox | files, search, edit, run tests | write, exec |
| --computer | observe and operate desktop apps | control |
| --senses | see_image, watch_video, transcribe, speak, draw | read, write |
| --media / --video | generate_video with an open video model (LTX-Video) | write |
| --long-context / --rag | long_context_retrieve over your saved knowledge | read |
| --reasoning | reason_step_by_step (a step-by-step prompt for hard questions) | read |

Reading is automatic. Writing files and running commands can be pre-approved
with --auto write,exec. Messages, cloud changes and self-changes always ask.
`python safety.py stop` halts every agent at its next action.
"""
import argparse
from pathlib import Path
import re

from agents import printer, run, terminal_ask
from safety import Guard, screen

SYSTEM = """You are Vidya, a capable assistant that gets real work done with tools.
Work step by step: understand the request, gather what you need, act, check the result, then report.
When the user's request has spelling, wording or grammar mistakes, understand their intended meaning automatically without pedantry.
Before changes that are hard to undo or affect other people or money, explain the plan in one or two
sentences; the person approves those actions. Prefer read-only checks first. For cloud work, read the
current state, prepare changes with aws_plan, and apply them one at a time. If something fails, say so
and suggest the next step. Keep the final answer short: what you did, what you found, what is left."""


def extra_tools(args):
    """Video generation, long-context retrieval and reasoning switches."""
    from agents import Tool, schema
    tools = []
    if getattr(args, "media", False) or getattr(args, "video", False):
        from senses import BLOCKED_IMAGE
        from quality import video_quality_defaults
        folder = Path(getattr(args, "create_dir", None) or "~/.vidya/creations").expanduser()
        default = video_quality_defaults()["duration"]

        def video_check(a):
            if BLOCKED_IMAGE.search(str(a.get("prompt", ""))):
                return "that video request is not allowed"
            if not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", str(a.get("name", "video"))):
                return "use a simple file name of letters, digits, - or _"
            duration = a.get("duration", default)
            if isinstance(duration, bool) or not isinstance(duration, (int, float)) or not 1 <= duration <= 12:
                return "use a duration of 1 to 12 seconds"
            return None

        def video(prompt, name="video", duration=default):
            from video_engine import generate_video
            folder.mkdir(parents=True, exist_ok=True)
            out = generate_video(prompt, folder / f"{name}.mp4", duration=duration, fallback=False)
            return f"Saved video to {out}"
        tools.append(Tool(
            "generate_video", "Generate a short video (up to 12 seconds) from a description with an open video model.",
            schema(["prompt"], prompt=("string", "What the video shows"),
                   name=("string", "File name without extension", dict(pattern="^[A-Za-z0-9_-]{1,64}$")),
                   duration=("number", "Seconds, 1-12", dict(minimum=1, maximum=12))),
            video, risk="write",
            check=video_check,
            explain=lambda a: f"Create {folder / (a.get('name', 'video') + '.mp4')} showing: {a.get('prompt', '')[:200]}"))
    if getattr(args, "long_context", False) or getattr(args, "rag", False):
        from rag_enhanced import EnhancedLibrary
        from long_context import LongContextEngine
        engine = LongContextEngine(EnhancedLibrary(args.store))
        tools.append(Tool(
            "long_context_retrieve", "Find and pack the most relevant saved documents and notes for a question.",
            schema(["query"], query=("string", "What to look for")),
            lambda query: engine.pack_for_model(query), untrusted=True))
    if getattr(args, "reasoning", False):
        from reasoning import chain_of_thought_prompt
        tools.append(Tool(
            "reason_step_by_step", "Restate a hard question as a step-by-step reasoning prompt to work through.",
            schema(["question"], question=("string", "The question")),
            lambda question: chain_of_thought_prompt(question)))
    return tools


def build(args, cleanups=None, brain=None):
    tools, notes = [], None
    cleanup_list = cleanups if cleanups is not None else []
    if args.web:
        import research
        notes = research.Notes(args.store)
        tools += research.tools(notes, args.task)
    remote_url = getattr(args, "remote_browser", None)
    use_docker = getattr(args, "browser_docker", False)
    takeover_port = getattr(args, "takeover_port", None)
    if args.browser or remote_url or use_docker:
        from browser import Browser, PlaywrightBackend
        if remote_url or use_docker:
            from remote_browser import DockerBrowserSession, RemotePlaywrightBackend, RemoteTakeoverBridge
            if use_docker and not remote_url:
                docker_session = DockerBrowserSession(image=getattr(args, "browser_image", DockerBrowserSession.DEFAULT_IMAGE))
                remote_url = docker_session.start()
                cleanup_list.append(docker_session.close)
            backend = RemotePlaywrightBackend(remote_url, mode=getattr(args, "remote_browser_mode", "auto"))
            cleanup_list.append(backend.close)
            if takeover_port is not None:
                bridge = RemoteTakeoverBridge(backend, port=takeover_port)
                bridge.start()
                cleanup_list.append(bridge.close)
                hand_over = bridge.hand_over
            else:
                hand_over = lambda reason: input(f"\n[Vidya needs you] {reason}\nPress Enter when done. ")
        else:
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
    plugins_path = getattr(args, "plugins", None)
    if plugins_path:
        from plugins import PluginRegistry
        registry = PluginRegistry()
        registry.load_path(plugins_path)
        cleanup_list.append(registry.close)
        tools += registry.tools()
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
    if getattr(args, "github", False):
        from github_connector import GitHubConnector
        tools += GitHubConnector(default_owner=getattr(args, "github_owner", None)).tools()
    if getattr(args, "docs", None):
        from documents import DocumentReader
        tools += DocumentReader(args.docs).tools()
    if args.senses:
        from local_media import LocalMedia
        from senses import LocalVideoGen, Senses
        from artwork import Artist
        from gpu_backend import select_device
        art = getattr(args, "art_model", None)
        artist = Artist(art, select_device("auto")) if art else None
        vgen = LocalVideoGen(args.video_model) if getattr(args, "video_model", None) else None
        tools += Senses(args.media_folder or [Path.cwd()], LocalMedia(args.speech_model, args.vision_model),
                        artist=artist, video_gen=vgen, speech_voice=getattr(args, "voice", None),
                        brain=brain).tools()
    if getattr(args, "create", False):
        from creator import CreatorStudio
        tools += CreatorStudio(getattr(args, "create_dir", None), brain=brain).tools()
    tools += extra_tools(args)
    if getattr(args, "math", False):
        from boost import compute_tool
        tools.append(compute_tool())
    max_tools = min(64, max(1, int(getattr(args, "max_tools", 32))))
    if (args.web or args.code or args.sandbox or args.aws) and not any(t.name == "compute" for t in tools):
        if len(tools) < max_tools:
            from boost import compute_tool
            tools.append(compute_tool())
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
    if len(tools) > max_tools:
        raise SystemExit(f"{len(tools)} tools are switched on; the limit is {max_tools}. Use fewer switches, "
                         "raise --max-tools, or list only some MCP tools with \"tools\" in the MCP file.")
    return tools


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("bundle", help="Export folder, or http://host:port of a running chat.py")
    p.add_argument("task")
    for flag in ("web", "browser", "browser_docker", "gmail", "aws", "github", "sandbox", "computer", "senses", "create", "math", "plan", "headless", "allow_private",
                 "media", "video", "rag", "long_context", "reasoning"):
        p.add_argument("--" + flag.replace("_", "-"), action="store_true")
    p.add_argument("--remote-browser", help="Remote Chromium CDP or Playwright WebSocket URL")
    p.add_argument("--remote-browser-mode", choices=["auto", "cdp", "ws"], default="auto")
    p.add_argument("--browser-image", default="chromedp/headless-shell:latest", help="Docker image for --browser-docker")
    p.add_argument("--takeover-port", type=int, default=None, help="Start live HTTP takeover UI on this port")
    p.add_argument("--mcp", type=Path, help="MCP servers JSON file (stdio or HTTP)")
    p.add_argument("--plugins", type=Path, help="Plugin manifest JSON file or folder of *.plugin.json files")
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
    p.add_argument("--art-model", help="Local Stable Diffusion folder")
    p.add_argument("--video-model", help="Local diffusers video model folder")
    p.add_argument("--voice", help="Voice name for TTS output")
    p.add_argument("--github-owner", help="Default GitHub owner/org for --github")
    p.add_argument("--docs", action="append", help="Folder(s) for universal document reader")
    p.add_argument("--create-dir", type=Path, default=Path("~/.vidya/creations"), help="Output folder for --create websites, games, and SVGs")
    p.add_argument("--store", type=Path, default=Path("~/.vidya/knowledge"))
    p.add_argument("--auto", default="", help="Pre-approve: write, exec, control, network")
    p.add_argument("--max-tools", type=int, default=32, help="Maximum active tools (up to 64)")
    p.add_argument("--steps", type=int, default=40)
    p.add_argument("--minutes", type=float, default=60)
    p.add_argument("--log", type=Path, default=Path("~/.vidya/audit.jsonl"))
    args = p.parse_args()
    import director
    prompt_info = director.analyze_prompt(args.task)
    refusal = screen(args.task) or screen(prompt_info["corrected"])
    if refusal:
        raise SystemExit(refusal)
    cleanups = []
    try:
        from research import brain_for
        brain = brain_for(args.bundle)
        tools = build(args, cleanups=cleanups, brain=brain)
        auto = tuple(a for a in args.auto.split(",") if a) + (("network",) if args.web else ())
        policy = Guard(allow=("read", *auto), ask=terminal_ask, log=args.log.expanduser(), seconds=args.minutes * 60)
        goal = args.task
        if prompt_info["changed"]:
            goal = f"{args.task}\n[Clarified wording: {prompt_info['corrected']}]"
        out = run(brain, SYSTEM, goal, tools, policy, steps=args.steps, emit=printer,
                  plan=getattr(args, "plan", False))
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
