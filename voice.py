"""Conversational voice agent for Vidya: listen, think with tools, and speak like an assistant.

Turns Vidya into a hands-free spoken assistant:
* Naturalizes markdown, code blocks, URLs, and bullet lists into clean spoken prose.
* Splits replies into sentences for responsive voice output via Kokoro-82M, macOS `say`,
  or `espeak-ng`, and plays audio immediately when `play=True`.
* Listens via microphone (ffmpeg/sox) + faster-whisper (`LocalMedia.transcribe`) or
  typed fallback when no microphone/speech model is configured.
"""
from pathlib import Path
import re
import shutil
import subprocess
import tempfile

from agents import run as agent_run

STOP_PHRASES = {"stop", "exit", "quit", "goodbye", "bye vidya", "stop listening"}
VOICE_SYSTEM = (
    "You are Vidya, a warm, concise voice assistant. Speak naturally in clear conversational "
    "sentences without markdown tables, code fences, or raw URLs unless asked. Keep answers "
    "brief and direct so they sound great when read aloud."
)


def naturalize_for_speech(text, max_chars=2500):
    """Strip markdown syntax, code blocks, and raw URLs so text sounds natural aloud."""
    s = str(text or "")
    s = re.sub(r"```[\s\S]*?```", " I have prepared the code snippet in the console. ", s)
    s = re.sub(r"`([^`]+)`", r"\1", s)
    s = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", s)
    s = re.sub(r"https?://\S+", "", s)
    s = re.sub(r"^#{1,6}\s+", "", s, flags=re.M)
    s = re.sub(r"^\s*[-*•]\s+", "", s, flags=re.M)
    s = re.sub(r"[*_~]+", "", s)
    s = re.sub(r"\s+", " ", s).strip()
    if len(s) > max_chars:
        s = s[:max_chars].rsplit(" ", 1)[0] + "."
    return s


def split_sentences(text):
    parts = re.split(r"(?<=[.!?])\s+", naturalize_for_speech(text))
    return [p.strip() for p in parts if p.strip()]


class VoiceAgent:
    """Interactive spoken assistant loop backed by Vidya's brain, tools, and Guard."""

    def __init__(self, brain, tools, policy, senses, voice=None, play=True, system=VOICE_SYSTEM):
        self.brain = brain
        self.tools = list(tools)
        self.policy = policy
        self.senses = senses
        self.voice = voice
        self.play = play
        self.system = system
        self.history = []

    def speak_reply(self, text):
        spoken = naturalize_for_speech(text)
        if not spoken:
            return None
        return self.senses.speak(spoken, voice=self.voice, play=self.play)

    def record_audio(self, seconds=6):
        """Record mono 16kHz float32 PCM from the default microphone using ffmpeg."""
        if not shutil.which("ffmpeg"):
            raise RuntimeError("Install ffmpeg to record from the microphone.")
        secs = max(1, min(int(seconds), 30))
        import sys
        if sys.platform == "darwin":
            src = ["-f", "avfoundation", "-i", ":0"]
        elif sys.platform.startswith("linux"):
            src = ["-f", "alsa", "-i", "default"]
        else:
            src = ["-f", "dshow", "-i", "audio=default"]
        done = subprocess.run(
            ["ffmpeg", "-v", "error", *src, "-t", str(secs), "-ac", "1", "-ar", "16000", "-f", "f32le", "-"],
            capture_output=True, timeout=secs + 15, check=True,
        )
        return done.stdout

    def turn(self, user_text, steps=12):
        """Process one spoken/text turn through Vidya's agent loop and speak the reply."""
        cleaned = str(user_text or "").strip()
        if not cleaned:
            return dict(stopped="empty", answer="", audio=None)
        if cleaned.lower().rstrip(".!?") in STOP_PHRASES:
            audio = self.speak_reply("Goodbye.")
            return dict(stopped="goodbye", answer="Goodbye.", audio=audio)
        out = agent_run(self.brain, self.system, cleaned, self.tools, self.policy,
                        steps=steps, history=self.history[-8:])
        answer = out.get("answer") or f"I stopped because {out.get('stopped')}."
        self.history.append(dict(role="user", content=cleaned))
        self.history.append(dict(role="assistant", content=answer))
        audio = self.speak_reply(answer)
        return dict(stopped=out.get("stopped"), answer=answer, audio=audio)

    def listen_and_respond(self, seconds=6, steps=12):
        raw = self.record_audio(seconds=seconds)
        transcript = self.senses.media.transcribe(raw)["text"]
        return dict(transcript=transcript, **self.turn(transcript, steps=steps))

    def converse(self, input_fn=input, max_turns=50, record_seconds=6):
        """Run an interactive voice loop (uses mic if speech model is loaded, else input_fn)."""
        has_mic = bool(getattr(self.senses, "media", None) and getattr(self.senses.media, "speech", None))
        for _ in range(max_turns):
            if has_mic:
                input_fn("\n[Press Enter to speak, or Ctrl+C to quit] ")
                res = self.listen_and_respond(seconds=record_seconds)
                print(f"You: {res['transcript']}\nVidya: {res['answer']}")
            else:
                text = input_fn("\nYou (voice mode): ")
                res = self.turn(text)
                print(f"Vidya: {res['answer']}")
            if res["stopped"] == "goodbye":
                break
