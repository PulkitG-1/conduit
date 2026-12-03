"""Speech in (Whisper on MLX) and speech out (Kokoro), both on-device.

Heavy imports happen inside the functions that need them, so importing this
module costs nothing and the tests can use ``Voice`` with a fake synthesiser.
"""

from __future__ import annotations

import hashlib
import logging
import subprocess
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

from conduit import config, gate
from conduit.audio import Player
from conduit.text import split_sentences

log = logging.getLogger("conduit")

Synth = Callable[[str], tuple[np.ndarray, int]]


class Ears:
    """Whisper small, pinned to temperature 0.

    mlx-whisper's default retries a decode at rising temperature whenever
    avg_logprob drops below -1.0, which is exactly the region the gate
    thresholds on. Left on, the same clip could transcribe two ways and the
    gate's signal stopped meaning anything. Pinned, a bad clip keeps its bad
    decode and the gate can see it.
    """

    def __init__(self, model: str = config.ASR_MODEL, prompt: str = config.ASR_PROMPT,
                 recordings: Path = config.RECORDINGS) -> None:
        self.model, self.prompt, self.recordings = model, prompt, recordings

    def _decode(self, path: Path, prompt: str | None) -> dict[str, Any]:
        import mlx_whisper

        return mlx_whisper.transcribe(str(path), path_or_hf_repo=self.model, language="en",
                                      initial_prompt=prompt, temperature=0.0)

    def warm(self) -> None:
        """Load the weights and compile the graph before anyone is waiting."""
        self.recordings.mkdir(exist_ok=True)
        path = self.recordings / "_warmup.aiff"
        subprocess.run(["say", "-o", str(path), "warming up"], check=False)
        self._decode(path, None)

    def transcribe(self, audio: np.ndarray, rate: int = config.RATE) -> gate.Signals:
        """Signals for one take. The audio is kept, so live turns can be labelled later."""
        import soundfile

        self.recordings.mkdir(exist_ok=True)
        path = self.recordings / f"{datetime.now():%Y%m%d-%H%M%S}.wav"
        soundfile.write(path, audio, rate)
        return gate.signals(self._decode(path, self.prompt), audio, rate)


@dataclass
class Spoken:
    """How a reply's audio went."""

    first_audio_ms: float  # synthesis before the first sound; 0 when it was cached
    synth_ms: float  # all synthesis, most of it overlapped with playback
    interrupted: bool


class Voice:
    """Kokoro, a cache of every sentence it has ever said, and the speaker.

    A reply is split into sentences. Each is looked up on its own, so
    "Opened Spotify. Playing." is two cache hits, and the first sentence is
    played while the next is being synthesised.
    """

    def __init__(self, synth: Synth, player: Player, cache_dir: Path | None = config.TTS_CACHE):
        self._synth = synth
        self.player = player
        self._cache_dir = cache_dir
        self._memory: dict[str, tuple[np.ndarray, int]] = {}
        self._cut = threading.Event()
        self._active = False  # inside say(): synthesising or playing

    @classmethod
    def kokoro(cls, model: Path = config.TTS_MODEL, voices: Path = config.TTS_VOICES,
               voice: str = config.VOICE) -> Voice:
        """Load Kokoro and open the speaker at its rate. ~800 ms, paid at startup."""
        from kokoro_onnx import Kokoro

        engine = Kokoro(str(model), str(voices))

        def synth(text: str) -> tuple[np.ndarray, int]:
            samples, rate = engine.create(text, voice=voice)
            return np.asarray(samples, dtype=np.float32), int(rate)

        _, rate = synth("warm up")  # the first call builds the session
        return cls(synth, Player(rate))

    @property
    def speaking(self) -> bool:
        return self._active or self.player.busy

    def audio(self, text: str) -> tuple[np.ndarray, int, float]:
        """(samples, rate, ms synthesising). 0 ms means it came from a cache."""
        if text in self._memory:
            return (*self._memory[text], 0.0)
        path = None
        if self._cache_dir is not None:
            import soundfile

            path = self._cache_dir / (hashlib.sha1(text.encode()).hexdigest()[:16] + ".wav")
            if path.exists():
                samples, rate = soundfile.read(path, dtype="float32")
                self._memory[text] = (samples, rate)
                return samples, rate, 0.0
        t = time.perf_counter()
        samples, rate = self._synth(text)
        ms = (time.perf_counter() - t) * 1000
        self._memory[text] = (samples, rate)
        if path is not None:
            import soundfile

            self._cache_dir.mkdir(exist_ok=True)  # type: ignore[union-attr]
            soundfile.write(path, samples, rate)
        return samples, rate, ms

    def prepare(self, lines: tuple[str, ...] | list[str]) -> None:
        """Synthesise lines in the background so the first time they're needed is free."""
        def work() -> None:
            for line in lines:
                for s in split_sentences(line):
                    self.audio(s)

        threading.Thread(target=work, daemon=True, name="tts-prepare").start()

    def say(self, text: str) -> Spoken:
        """Speak ``text`` and return once it has been heard or cut off."""
        self._cut.clear()
        self._active = True
        first: float | None = None
        total = 0.0
        try:
            for s in split_sentences(text):
                samples, rate, ms = self.audio(s)  # overlaps the previous sentence playing
                total += ms
                if first is None:
                    first = total
                if self._cut.is_set():
                    break
                self.player.play(samples, rate)
            while not self._cut.is_set() and not self.player.wait(0.05):
                pass
        finally:
            self._active = False
        return Spoken(first or 0.0, total, self._cut.is_set())

    def stop(self) -> bool:
        """Cut off the reply in progress. True if one was in progress.

        Outside ``say`` this does nothing, so a key pressed while the agent is
        still thinking can't silently cancel a reply it hasn't started.
        """
        if not self._active:
            return False
        self._cut.set()
        self.player.stop()
        return True


class SayVoice:
    """macOS ``say``, for when the Kokoro model files haven't been downloaded."""

    def __init__(self) -> None:
        self._proc: subprocess.Popen[bytes] | None = None

    @property
    def speaking(self) -> bool:
        return self._proc is not None and self._proc.poll() is None

    def prepare(self, lines: tuple[str, ...] | list[str]) -> None:
        pass

    def say(self, text: str) -> Spoken:
        if not text:
            return Spoken(0.0, 0.0, False)
        self._proc = subprocess.Popen(["say", text])
        return Spoken(0.0, 0.0, self._proc.wait() != 0)  # terminated by stop()

    def stop(self) -> bool:
        if self.speaking:
            assert self._proc is not None
            self._proc.terminate()
            return True
        return False
