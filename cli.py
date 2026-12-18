"""Unified Vidya CLI: one entry point for chat, agents, remote browser, voice, media, docs, GitHub, workflows, and diagnostics.

    python cli.py doctor
    python cli.py docs read report.docx
    python cli.py docs search ./notes "roadmap"
    python cli.py github repos --owner vuppalasaiganesh
    python cli.py workflow run my_flow.json --input repo=owner/name
    python cli.py browse --docker --takeover-port 8788
    python cli.py plugins health plugins.json
    python cli.py media speak "Hello, I am Vidya." --play
    python cli.py test --fast
"""
import argparse
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys


def cmd_doctor(_args):
    checks = {
        "python": sys.version.split()[0],
        "packed_native": (Path(__file__).with_name("packed.dylib").exists()
                          or Path(__file__).with_name("packed.so").exists()),
        "torch": importlib.util.find_spec("torch") is not None,
        "tokenizers": importlib.util.find_spec("tokenizers") is not None,
        "safetensors": importlib.util.find_spec("safetensors") is not None,
        "playwright": importlib.util.find_spec("playwright") is not None,
        "pypdf": importlib.util.find_spec("pypdf") is not None,
        "PIL": importlib.util.find_spec("PIL") is not None,
        "diffusers": importlib.util.find_spec("diffusers") is not None,
        "faster_whisper": importlib.util.find_spec("faster_whisper") is not None,
        "kokoro": importlib.util.find_spec("kokoro") is not None,
        "boto3": importlib.util.find_spec("boto3") is not None,
        "ffmpeg": shutil.which("ffmpeg") is not None,
        "docker": shutil.which("docker") is not None,
        "gh_cli": shutil.which("gh") is not None,
        "github_token": bool(os.environ.get("GITHUB_TOKEN") or os.environ.get("GH_TOKEN")),
    }
    print(json.dumps(checks, indent=2))
    return 0


def cmd_docs(args):
    from documents import DocumentReader, extract_document
    if args.action == "read":
        doc = extract_document(args.target)
        print(f"[{doc['name']} | {doc['format']} | {doc['chars']} chars]\n")
        print(doc["text"][:args.limit])
        return 0
    if args.action == "search":
        reader = DocumentReader([args.target])
        print(reader.search_documents(args.query))
        return 0
    reader = DocumentReader([args.target])
    print(reader.list_documents())
    return 0


def cmd_github(args):
    from github_connector import GitHubConnector
    gh = GitHubConnector(default_owner=args.owner)
    if args.action == "health":
        print(json.dumps(gh.health(), indent=2))
    elif args.action == "repos":
        print(gh.list_repos(owner=args.owner))
    elif args.action == "repo":
        print(gh.get_repo(args.repo))
    elif args.action == "file":
        print(gh.read_file(args.repo, args.path, ref=args.ref))
    elif args.action == "issues":
        print(gh.list_issues(args.repo))
    elif args.action == "prs":
        print(gh.list_prs(args.repo))
    elif args.action == "search":
        print(gh.search_code(args.query, repo=args.repo))
    return 0


def cmd_plugins(args):
    from plugins import PluginRegistry
    reg = PluginRegistry()
    try:
        reg.load_path(args.path)
        print(json.dumps(reg.health(), indent=2))
    finally:
        reg.close()
    return 0


def cmd_workflow(args):
    from safety import Guard
    from workflows import Workflow
    wf = Workflow.from_file(args.file)
    inputs = {}
    for item in args.input or []:
        k, _, v = item.partition("=")
        inputs[k] = v
    tools = []
    if args.docs:
        from documents import DocumentReader
        tools += DocumentReader(args.docs).tools()
    if args.github:
        from github_connector import GitHubConnector
        tools += GitHubConnector().tools()
    if args.plugins:
        from plugins import PluginRegistry
        reg = PluginRegistry()
        reg.load_path(args.plugins)
        tools += reg.tools()
    policy = Guard(allow=("read", "network"))  # anything else is refused: no one is here to approve
    out = wf.run(tools, policy=policy, inputs=inputs, checkpoint=args.checkpoint)
    print(json.dumps(out, indent=2, default=str))
    return 0 if out["ok"] else 1


def cmd_media(args):
    from senses import Senses
    s = Senses([Path.cwd()], out=args.out)
    if args.action == "speak":
        print(s.speak(args.target, voice=args.voice, play=args.play))
    elif args.action == "edit":
        print(s.edit_image(args.target, args.operation, width=args.width, height=args.height))
    elif args.action == "video":
        print(s.generate_video(args.target, seconds=args.seconds, image_path=args.image, narration=args.narration))
    return 0


def cmd_browse(args):
    from remote_browser import DockerBrowserSession, RemotePlaywrightBackend, RemoteTakeoverBridge
    docker_session = None
    endpoint = args.endpoint
    try:
        if args.docker and not endpoint:
            docker_session = DockerBrowserSession()
            endpoint = docker_session.start()
        if not endpoint:
            raise SystemExit("Provide --endpoint URL or --docker.")
        backend = RemotePlaywrightBackend(endpoint)
        bridge = RemoteTakeoverBridge(backend, port=args.takeover_port)
        url = bridge.start()
        print(f"Remote browser ready at {endpoint}\nLive takeover UI: {url}", flush=True)
        try:
            input("Press Enter to close the remote browser session...")
        except KeyboardInterrupt:
            pass
        bridge.close()
        backend.close()
    finally:
        if docker_session:
            docker_session.close()
    return 0


def cmd_test(args):
    root = Path(__file__).resolve().parent
    if args.fast:
        cmd = [sys.executable, "-m", "unittest", "test_remote_browser", "test_plugins",
               "test_documents_universal", "test_senses_and_voice", "test_workflows_and_github", "test_safety", "-v"]
    else:
        cmd = [sys.executable, "-m", "unittest", "discover", "-s", str(root), "-p", "test_*.py", "-v"]
    return subprocess.call(cmd, cwd=root)


def build_parser():
    p = argparse.ArgumentParser(prog="vidya", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)

    sub.add_parser("doctor", help="Check installed engines, tools, and credentials").set_defaults(func=cmd_doctor)

    d = sub.add_parser("docs", help="Read, list, or search any document format")
    d.add_argument("action", choices=["read", "list", "search"])
    d.add_argument("target", help="File or folder path")
    d.add_argument("query", nargs="?", default="", help="Search query (for search)")
    d.add_argument("--limit", type=int, default=8000)
    d.set_defaults(func=cmd_docs)

    g = sub.add_parser("github", help="Query GitHub repos, files, issues, PRs, and code")
    g.add_argument("action", choices=["health", "repos", "repo", "file", "issues", "prs", "search"])
    g.add_argument("--owner")
    g.add_argument("--repo")
    g.add_argument("--path", default="")
    g.add_argument("--ref")
    g.add_argument("--query", default="")
    g.set_defaults(func=cmd_github)

    pl = sub.add_parser("plugins", help="Inspect plugin & connector health")
    pl.add_argument("path", help="Plugin JSON file or directory")
    pl.set_defaults(func=cmd_plugins)

    w = sub.add_parser("workflow", help="Run a multi-step JSON workflow")
    w.add_argument("file", help="Workflow JSON path")
    w.add_argument("--input", action="append", help="key=value input")
    w.add_argument("--checkpoint", help="Optional checkpoint JSON file for resume")
    w.add_argument("--docs", action="append", help="Document folder(s)")
    w.add_argument("--github", action="store_true")
    w.add_argument("--plugins", help="Plugin manifest path")
    w.set_defaults(func=cmd_workflow)

    m = sub.add_parser("media", help="Speak, edit images, or generate videos")
    m.add_argument("action", choices=["speak", "edit", "video"])
    m.add_argument("target", help="Text, image path, or video prompt")
    m.add_argument("--voice")
    m.add_argument("--play", action="store_true")
    m.add_argument("--operation", default="autocontrast")
    m.add_argument("--width", type=int)
    m.add_argument("--height", type=int)
    m.add_argument("--seconds", type=int, default=4)
    m.add_argument("--image", help="Keyframe image path for video generation")
    m.add_argument("--narration", help="Optional spoken narration for video")
    m.add_argument("--out", type=Path)
    m.set_defaults(func=cmd_media)

    b = sub.add_parser("browse", help="Launch a remote browser with live takeover UI")
    b.add_argument("--endpoint", help="Existing CDP/Playwright WebSocket URL")
    b.add_argument("--docker", action="store_true", help="Launch an isolated Docker Chromium")
    b.add_argument("--takeover-port", type=int, default=8788)
    b.set_defaults(func=cmd_browse)

    t = sub.add_parser("test", help="Run Vidya validation tests")
    t.add_argument("--fast", action="store_true", help="Run no-PyTorch capability test suite")
    t.set_defaults(func=cmd_test)

    return p


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
