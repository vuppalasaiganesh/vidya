# Vidya

A personal text assistant served on your own computer. Vidya configures
[Qwen3-8B](https://huggingface.co/Qwen/Qwen3-8B) (8.2 billion parameters, Apache 2.0)
with a system prompt and short context. No weights were trained for this project.
The [Ollama package](https://ollama.com/library/qwen3:8b) is about 5.2 GB at Q4_K_M.
GitHub stores only the code and configuration.

## Run on a Mac

Use Python 3.10+ and a recent Ollama with OLLAMA_NO_CLOUD support.
Check with `ollama serve --help`. Allow 8 GiB free on the destination drive
for setup. Plan for 16 GB unified memory for comfortable use. On 8 GB,
close large apps first. Loading may fail or cause heavy swapping even with
one request at a time and 2,048 tokens shared between prompt and output.
External storage helps disk capacity only.

From this repository, replace MySSD with your mounted external drive's name.
The directory must exist outside the checkout. This first run needs internet
and downloads the base model if absent.

```sh
mkdir -p "/Volumes/MySSD/vidya-models" &&
python3 vidya.py serve --store "/Volumes/MySSD/vidya-models" --install
```

Wait for the Vidya model name to appear next to the API address.
Leave the server running. In another terminal in this repository run

```sh
python3 vidya.py status
python3 vidya.py ask "What is 17 times 23?"
```

Expect 391. To test offline operation, disconnect from the network and repeat.
Stop with Ctrl+C before ejecting the drive. On later starts omit --install.

```sh
python3 vidya.py serve --store "/Volumes/MySSD/vidya-models"
```

## Connect your app

Use the [OpenAI-compatible API](https://docs.ollama.com/api/openai-compatibility)
at `http://127.0.0.1:11439/v1` with model `vidya:8b`.
A client requiring a key can use a placeholder such as `local`.
The server has no authentication. Keep it on loopback and use trusted local apps.
The launcher disables Ollama cloud features. It leaves your default Ollama server alone.

```sh
curl http://127.0.0.1:11439/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"vidya:8b","messages":[{"role":"user","content":"Explain gravity in one sentence. /no_think"}],"stream":false,"max_tokens":128}'
```

## Development

Run `python3 -m unittest -v` without weights. Tests mock downloads and chat.
To customize behavior, edit Modelfile and rerun with --install against the
same store. The base tag can change upstream. Record its digest from
`curl http://127.0.0.1:11439/api/tags` before comparing results.

Next milestone is to measure response time, memory pressure and accuracy on
personal tasks. Keep private examples outside Git. Consider adapter training
only after measuring recurring errors. Voice and camera input are future work.
