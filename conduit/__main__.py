"""Hold right Option, speak, let go.

    python -m conduit

Everything with hardware behind it is created here, once: the microphone, the
speaker, Whisper, Kokoro, the Ollama client and the hotkey. The rest of the
package only decides things.
"""

from __future__ import annotations

import json
import logging
import os
import queue
import threading
import time
import urllib.request
from datetime import datetime
from typing import Any, Protocol

import numpy as np

from conduit import config, retrieval, tools
from conduit.agent import DIDNT_CATCH, PRESET_LINES, Agent, Reply
from conduit.audio import Recorder
from conduit.gate import Gate
from conduit.speech import Ears, SayVoice, Spoken, Voice

log = logging.getLogger("conduit")

QUIT_WORDS = frozenset({"quit", "exit"})


class Speaker(Protocol):
    @property
    def speaking(self) -> bool: ...
    def say(self, text: str) -> Spoken: ...
    def stop(self) -> bool: ...
    def prepare(self, lines: tuple[str, ...]) -> None: ...


def load_voice() -> Speaker:
    if config.TTS_MODEL.exists() and config.TTS_VOICES.exists():
        return Voice.kokoro()
    print("  [kokoro files missing, falling back to macOS say]")
    return SayVoice()


def pin_model() -> None:
    """Keep the model loaded. Ollama's default unloads it after 5 idle minutes."""
    req = urllib.request.Request(
        f"{config.LLM_URL}/api/generate",
        data=json.dumps({"model": config.LLM_MODEL, "keep_alive": -1}).encode(),
        headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=120) as r:
        r.read()


def warm_up(llm: Any, ears: Ears, voice: Speaker) -> None:
    """Pay every first-call cost now, not inside someone's first request."""
    t = time.perf_counter()
    pin_model()
    voice.prepare(PRESET_LINES)
    # The first AppleEvent a process sends to Finder pays a handshake that
    # measured ~9 s on a cold run. Pay it here instead of inside the one tool
    # where the user is waiting to hear whether their files moved.
    tf = time.perf_counter()
    tools.osa('tell application "Finder" to get name of home')
    finder_ms = (time.perf_counter() - tf) * 1000
    ears.warm()
    llm.chat.completions.create(model=config.LLM_MODEL, max_tokens=1,
                                messages=[{"role": "user", "content": "hi"}])
    print(f"warm in {(time.perf_counter() - t) * 1000:.0f}ms "
          f"(finder handshake {finder_ms:.0f}ms of it)")


def record(said: str, conf: float | None, gate: Gate, asr_ms: float, ready_ms: float,
           reply: Reply, spoken: Spoken) -> None:
    """One line of turns.jsonl. tools/stats.py reads these.

    ``to_speech_ms`` is ready: key released until the reply is decided and any
    action is done. ``tts_ms`` is synthesis before the first sound. Heard is
    their sum.
    """
    llm = [round(x) for x in reply.llm_ms]
    tool = [round(x) for x in reply.tool_ms]
    ready, first = round(ready_ms), round(spoken.first_audio_ms)
    row = {"ts": datetime.now().isoformat(timespec="seconds"), "said": said,
           "model": config.LLM_MODEL, "asr": config.ASR_MODEL, "temp": config.TEMP,
           "input": "hotkey", "asr_prompt": True,
           "gate": gate.params["created"] if gate.params else None,
           "conf": None if conf is None else round(conf, 3),
           "asr_ms": round(asr_ms), "llm_ms": llm, "tool_ms": tool, "calls": len(llm),
           "to_speech_ms": ready, "path": reply.path, "tts_ms": first,
           "interrupted": spoken.interrupted}
    with config.TURNS.open("a") as f:
        f.write(json.dumps(row) + "\n")
    print(f"  asr {round(asr_ms)}ms | llm {sum(llm)}ms ({len(llm)} calls) | tool {sum(tool)}ms "
          f"| ready {ready}ms | heard {ready + first}ms")


class Session:
    """One spoken turn at a time, from released key to finished reply."""

    def __init__(self, agent: Agent, ears: Ears, voice: Speaker, gate: Gate) -> None:
        self.agent, self.ears, self.voice, self.gate = agent, ears, voice, gate

    def turn(self, audio: np.ndarray, t0: float) -> bool:
        """Handle one take. False when the user asked to quit."""
        sig = self.ears.transcribe(audio)
        asr_ms = (time.perf_counter() - t0) * 1000
        said = sig["text"]
        print("heard:", said)

        # Only the loose bar here: it drops audio too poor to be worth a model
        # call. What the action costs is priced after the model picks a tool.
        call, conf, why = self.gate.verdict(sig, "safe")
        if call == "reject":
            print(f"  [dropped: {why}]")
            return True
        if self.agent.pending is not None:
            reply = self.agent.respond(said, conf)  # the answer to a read-back
        elif said.lower().strip(".!? ") in QUIT_WORDS:
            return False
        elif call == "clarify":
            print(f"  [{why}] asking again instead of guessing")
            reply = Reply(DIDNT_CATCH, "clarify")
        else:
            reply = self.agent.respond(said, conf)

        ready_ms = (time.perf_counter() - t0) * 1000
        print("agent:", reply.text, "" if reply.path == "model" else f" [{reply.path}]")
        spoken = self.voice.say(reply.speech)
        record(said, conf, self.gate, asr_ms, ready_ms, reply, spoken)
        return True


def show_trace() -> None:
    """Print what the agent does (tool calls, previews), and nothing from its libraries."""
    handler = logging.StreamHandler()
    handler.setFormatter(logging.Formatter("  %(message)s"))
    log.addHandler(handler)
    log.setLevel(logging.INFO)
    log.propagate = False


def main() -> None:
    show_trace()
    os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")  # the model is cached after day one
    from openai import OpenAI
    from pynput import keyboard

    hotkey = keyboard.Key.alt_r
    gate = Gate.load(asr_prompt=config.ASR_PROMPT)
    llm = OpenAI(base_url=f"{config.LLM_URL}/v1", api_key="ollama")
    ears = Ears()
    voice = load_voice()
    warm_up(llm, ears, voice)
    docs, docs_line = retrieval.open_index()
    session = Session(Agent(llm, gate, docs=docs), ears, voice, gate)
    mic = Recorder(is_speaking=lambda: voice.speaking)
    takes: queue.Queue[tuple[np.ndarray, float]] = queue.Queue()
    busy = threading.Event()

    def on_press(key: Any) -> None:
        if key != hotkey:
            return
        if voice.stop():  # barge-in: cut the reply short and listen again
            print("  [interrupted]")
            mic.start()
        elif not busy.is_set():
            mic.start()

    def on_release(key: Any) -> None:
        if key == hotkey:
            audio = mic.stop()
            if audio is not None:
                takes.put((audio, time.perf_counter()))  # the clock starts at release

    print(gate.describe())
    if gate.calibrated:
        risky = sorted(n for n in tools.SCHEMAS if tools.risk_of(n) == "destructive")
        print(f"           needs confirming: {', '.join(risky) or 'nothing'}")
    print(docs_line)
    print("hold RIGHT OPTION to talk, release to send. say 'quit' or Ctrl+C to stop.")

    listener = keyboard.Listener(on_press=on_press, on_release=on_release)
    listener.start()
    try:
        while True:
            audio, t0 = takes.get()
            if len(audio) < config.RATE * config.MIN_SECONDS:
                continue  # a tap, not speech
            busy.set()
            try:
                if not session.turn(audio, t0):
                    break
            finally:
                busy.clear()
    except KeyboardInterrupt:
        pass
    finally:
        listener.stop()
        mic.close()


if __name__ == "__main__":
    main()
