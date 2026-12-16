# Local voice and image controls

Development code awaiting testing. The Vidya text model still requires its own
trained, instruction-tuned export. These optional features add independent
local components. No companion weights are stored in this repository.

| Control | Use |
|---|---|
| Dictate | Turn up to 60 seconds of speech into an editable draft |
| Read aloud | Speak a reply with a voice installed on the device |
| Ask about image | Describe a still image or answer a question about it |

## Setup on the future host

Follow [chat setup](CHAT.md). Read-aloud alone needs no extra Python packages.
Use a browser with an installed [local speech voice](https://developer.mozilla.org/en-US/docs/Web/API/SpeechSynthesisVoice/localService).
Remote voices are excluded. Browser policy may require clicking Read aloud.

For recognition and vision, install requirements-media.txt and keep trusted
model folders outside the repository. Choose a torchvision version compatible
with the host's PyTorch build. The intended companion formats are
[faster-whisper-base](https://huggingface.co/Systran/faster-whisper-base)
with its local tokenizer and
[SmolVLM-256M-Instruct](https://huggingface.co/HuggingFaceTB/SmolVLM-256M-Instruct)
with its tokenizer, processor, chat template and SafeTensors weights.
Obtain complete local snapshots separately when ready. No code in the
server downloads them. Either model flag may be omitted.

```sh
python -m pip install -r requirements-media.txt
python chat.py /path/to/vidya-int4 --device auto \
  --speech-model /path/to/faster-whisper-base \
  --vision-model /path/to/SmolVLM-256M-Instruct
```

Both companions load on first use and stay in CPU memory. Only one server
generation, import or media task runs at once. Allow additional memory and
initial latency. The text model's GPU setting is independent.

## Controls and data flow

- Click Dictate and grant microphone access. Finish dictation transcribes
  locally. Discard stops capture without sending the recording. After 60
  seconds the browser finishes automatically. Review text before sending.
- Click Read aloud below a response or enable Read replies aloud for future
  messages. Click Stop reading to interrupt playback.
- Choose Ask about image, select a JPEG, PNG or WebP up to 7.9 MB and 12
  megapixels, and optionally type a question. The image model returns a
  separate answer. Add result to draft copies only its text into the composer.
  Check details and visible text against the original before relying on them.

The browser sends media to the loopback server. Vidya does not write raw
media to the library, history or disk. Text you send can appear in saved
conversations. Disable Save chat for temporary exchanges. The server accepts
binary POST requests at /media/transcribe (mono little-endian float32 audio
at 16 kHz) and /media/image (two-byte big-endian UTF-8 question byte count,
question bytes, then image bytes). Both return JSON with a text field.
The chat completions endpoint remains text only.

## Deferred checks

Run python -m unittest -v test_media with the optional dependencies installed.
Then check microphone denial, discard, time limit, read-aloud cancellation,
image orientation, incorrect files and network-disconnected operation with
the intended model snapshots. Unit checks do not assess model quality.
