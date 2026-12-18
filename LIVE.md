# Live conversation and adaptive reasoning

Experimental code for the existing local assistant. No trained weights,
companion downloads or measured performance are included. The text pilot
can exercise the interface. Its 256-token context leaves little room for
extra passes and visual history.

## Start on the new computer

Follow [chat setup](CHAT.md) for the compiler and engine environment and
[local media setup](MEDIA.md) for trusted speech and vision folders. Use
the same Python environment for both. Keep models outside the repository.

```sh
python -m pip install -r requirements-media.txt
make
python chat.py BUNDLE --device auto --speech-model SPEECH_DIR --vision-model VISION_DIR
```

Replace BUNDLE with a full exported Vidya folder. Either companion flag
can be left out. For text alone use the [pilot launcher](FOUNDATIONS.md).
Open [Vidya locally](http://127.0.0.1:8766), click **Live voice** and
type a question first. Use a recent browser with AudioWorklet support.
Local speech synthesis requires an installed voice the browser reports
as local. If none is available, use the text transcript.

## Controls and limits

- **Start microphone** requests audio permission. The browser keeps
  listening during playback. Speak to interrupt or press **Interrupt**.
  Stop microphone releases the input track. Try headphones to reduce
  feedback or turn off voice interruption in a noisy room.
- **Voice and turn settings** selects the local voice, playback speed
  and silence duration. Browser audio packets are 20 ms at 16 kHz.
  Detection uses an adaptive amplitude threshold with about 320 ms of
  lead-in. Silence ends an utterance after 480, 760 or 1,300 ms. A turn
  is capped at about 20 seconds. Recognition starts after each utterance.
- **Camera** or **Share screen** requires its own permission. There is no
  screen audio. A question requests a current frame. **Track changes**
  also samples an idle stream roughly every 2.2 seconds, skipping similar
  frames for up to 15 seconds. Fast actions may be missed. The language
  model receives descriptions from a separate local visual model.
- Questions take priority over background observations. Only one server
  inference operation runs at a time. A newer turn supersedes a pending
  one. Interruption silences local playback immediately and asks the
  server to stop generation cooperatively. A speech or vision operation
  already running may finish before the next one starts.
- The panel retains at most 24 transcript entries in memory. At most four
  recent complete exchanges and three observations younger than 45 seconds
  enter a request. Whole old exchanges and then old observations are
  dropped to fit. The status line reports omitted observations. Use
  **Clear session** to remove the transcript and release sensors.
- **Add last exchange to chat** copies the latest completed exchange
  into an editable draft and ends the session. A reply in this rolling
  history is limited to 1,500 characters. Review before sending. Normal
  chat settings apply once you send it.
- Closing the panel, leaving or hiding the page, or reaching 20 minutes
  ends the session. Keep the Vidya tab visible while sharing. Clear or
  close before handling private material. Stopping video clears scene
  notes. Earlier replies can still mention what was visible.

This is simultaneous listening and playback with turn-based transcription
and sentence-level synthesis. The current pipeline cannot guarantee
natural timing, low latency, perfect interruption or native audio reasoning.

## Chat controls

| Choice | Behavior |
| --- | --- |
| Fast | Answer directly |
| Auto reasoning | Route by question length, task cues, arithmetic, multiple questions and evidence count. May add a second pass if a draft triggers evidence warnings |
| Deep reasoning | Request a proposal and a revision before generating the final answer |
| Fit conversation to context | Keep the system message and current request, then fit whole pairs using [context settings](CHAT.md#conversation-assistance). The browser keeps the full conversation and reports omissions |
| Chat settings | Choose reply style, review settings, save behavior or download a plain text transcript |

Extra passes are local, limited to 112 tokens each in Auto and 192 in Deep.
The cooperative draft deadlines are 20 and 45 seconds. If fewer than 96
tokens remain after reserving the final response, the direct path wins.
Explicit commands, supplied function specifications, structured prefills
and the existing Model review path bypass adaptive drafting. Reasoning
never grants tools. A draft that passes these checks can still contain mistakes. The
same model reviews its own output.

For prompts of at least 128 tokens the packed engine can reuse complete
32-token prefix blocks inside that request. It keeps the final chunk
fresh, checks engine identity and token equality, and falls back on
capacity overflow. Extra reserved cache space trades memory for less
repeated prefill. No cross-user or persistent cache is created.

The normal local chat API accepts `"vidya":{"effort":"auto","trim":true}`.
API defaults are fast with trimming off. The browser defaults to Auto
with smart context fitting on. The response can include vidya_stage,
vidya_effort and vidya_omitted. Draft text is never returned as metadata.
Scoped credentials continue to exclude personal extensions.

Use **Edit in new chat** or **Retry in new chat** to branch from a turn.
Review the draft and submit it to save the new conversation. Existing
saved chats are preserved. Ctrl/Cmd+K opens history. Search and rename
saved chats there. Escape stops active text generation.

## Permission boundaries

Live requests use loopback-only /live/transcribe, /live/image and
/live/reply. They cannot select tools, access the library, approve actions,
invoke slash commands or send web requests. Text filters reduce obvious
secret disclosure and instruction injection. They can miss sensitive
content. The local server still processes the media you choose to share.
There is no automatic recording or transcript persistence in live mode.
The server STOP file blocks new media processing and live generation.
Use browser controls to release hardware immediately.

Automatic Python computation in HTTP chat requires --compute on loopback.
Use /calc for arithmetic without Python programs. The restricted interpreter
is unsuitable for hostile code. Request-supplied automatic write and execution
permissions also need explicit matching --agent-auto flags, a global API key
and loopback. Normal browser tasks retain per-action approvals. Enabling
the chat Agent alone no longer sends questions to Wikipedia. Online grounding
requires --web and a separate selection. Direct web commands still use the
network. Credentials and payment-data checks are best effort.

## Reference workflows and remaining gaps

The review used the [ChatGPT capabilities overview](https://help.openai.com/en/articles/9260256-chatgpt-capabilities-overview),
[ChatGPT Voice](https://help.openai.com/en/articles/20001274-chatgpt-voice),
[Claude voice guide](https://support.claude.com/en/articles/11101966-use-voice-mode)
and [Claude thinking controls](https://platform.claude.com/docs/en/build-with-claude/thinking-steering-and-cost)
as product references. These are design targets. There is no comparative
performance result or compatibility claim.

| Workflow | Vidya implementation | Remaining work |
| --- | --- | --- |
| Interrupt a spoken answer | Microphone runs while local speech plays. A new utterance cancels the old turn. | Measure interruption delay and false triggers across browsers and speakers. |
| Ask about a moving scene | Sample changed frames and combine descriptions with recent exchanges. | Native synchronized audiovisual inference and tracking between frames. |
| Choose how much work a question needs | Heuristics, bounded proposals, revision and evidence checks. | Calibrate routing on real tasks and compare with a learned effort policy. |
| Continue or revise an old discussion | Local search, rename, edit and retry on separate branches. | Project-level permissions, cross-device synchronization and collaborative editing. |
| Research, create and act | Existing Studio and Tasks panels. Manual transfer from live mode. | Broader file workflows, independent verification and recovery across apps. |

## Deferred validation

Run only on the intended test host. Use new report paths.

```sh
python -m unittest test_live_session test_integrations test_media test_safety test_inference test_agents
python quality.py BUNDLE --effort fast --out ~/vidya-fast.json
python quality.py BUNDLE --effort auto --baseline ~/vidya-fast.json --out ~/vidya-auto.json
python quality.py BUNDLE --effort deep --baseline ~/vidya-fast.json --out ~/vidya-deep.json
```

Use the same prompts, hardware and export. Check exact answers, regressions,
first visible text latency, extra tokens and reused prefix tokens. The
bundled five examples only check basic behavior. Add representative
questions to a separate suite before drawing conclusions.

On actual hardware, try permission denial, microphone disconnection,
interruptions during generation and playback, a silent room, speaker echo,
camera changes and manual screen-share termination. Check the browser
capture indicator after tab hiding and closing. Confirm a spoken slash
command causes no network or tool action, and no private transcript appears
in history without an explicit transfer. Verify that restricted API keys
cannot open live routes and that the stop file blocks processing.
