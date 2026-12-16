"""Launch a dedicated local Ollama instance or query it from the terminal."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import time
from urllib.error import HTTPError
from urllib.request import build_opener, ProxyHandler

HOST = "127.0.0.1:11439"
BASE = "http://" + HOST
MODEL = "vidya:8b"
SOURCE = "qwen3:8b"
ROOT = Path(__file__).resolve().parent
http = build_opener(ProxyHandler({}))


def request(path, body=None, timeout=3):
    from urllib.request import Request
    data = json.dumps(body).encode() if body is not None else None
    req = Request(BASE + path, data, {"Content-Type": "application/json"})
    with http.open(req, timeout=timeout) as response:
        return json.load(response)


def ask(prompt):
    payload = {"model": MODEL, "stream": False, "max_tokens": 384,
               "messages": [{"role": "user", "content": prompt + " /no_think"}]}
    answer = request("/v1/chat/completions", payload, 300)
    return answer["choices"][0]["message"]["content"]


def environment(store):
    path = Path(store).expanduser().resolve(strict=True)
    if not path.is_dir() or path.is_relative_to(ROOT):
        raise ValueError("Choose an existing model directory outside the repository.")
    return dict(os.environ, OLLAMA_HOST=HOST, OLLAMA_MODELS=str(path),
                OLLAMA_NO_CLOUD="1", OLLAMA_NUM_PARALLEL="1",
                OLLAMA_MAX_LOADED_MODELS="1", OLLAMA_CONTEXT_LENGTH="2048",
                OLLAMA_KEEP_ALIVE="1m", NO_PROXY="127.0.0.1,localhost")


def configure(env, models, install):
    if not install:
        return
    if SOURCE not in models:
        if shutil.disk_usage(env["OLLAMA_MODELS"]).free < 8 * 2**30:
            raise ValueError("Allow 8 GiB free on the model volume before downloading.")
        subprocess.run(["ollama", "pull", SOURCE], env=env, check=True)
    subprocess.run(["ollama", "create", MODEL, "-f", str(ROOT / "Modelfile")],
                   env=env, check=True)


def serve(store, install):
    env = environment(store)
    proc = subprocess.Popen(["ollama", "serve"], env=env)
    try:
        for _ in range(100):
            time.sleep(0.15)
            if proc.poll() is not None:
                raise RuntimeError("Server exited. Check port 11439 and Ollama logs.")
            try:
                models = [m["name"] for m in request("/api/tags")["models"]]
                break
            except OSError:
                continue
        else:
            raise RuntimeError("Timed out waiting for Ollama.")
        configure(env, models, install)
        ready = MODEL in models or install
        print(BASE + "/v1", MODEL if ready else "No Vidya model installed. Use --install.",
              flush=True)
        if proc.wait():
            raise RuntimeError("Ollama exited unexpectedly.")
    finally:
        if proc.poll() is None:
            proc.terminate()
            proc.wait()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    server = commands.add_parser("serve")
    server.add_argument("--store", required=True, help="Existing model storage directory")
    server.add_argument("--install", action="store_true", help="Download base if missing and create Vidya")
    commands.add_parser("ask").add_argument("prompt")
    commands.add_parser("status")
    args = parser.parse_args()
    try:
        if args.action == "serve":
            serve(args.store, args.install)
        elif args.action == "ask":
            print(ask(args.prompt))
        else:
            print(json.dumps(request("/v1/models"), indent=2))
    except KeyboardInterrupt:
        pass
    except HTTPError as exc:
        parser.exit(1, f"Local API returned {exc.code}. {exc.read(512).decode(errors='replace')}\n")
    except (OSError, ValueError, RuntimeError, subprocess.CalledProcessError) as exc:
        parser.exit(1, f"Vidya could not complete the request. {exc}\n")
