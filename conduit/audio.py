"""The microphone and the speaker, each opened once and left running.

Both streams stay open for the whole session. Opening a CoreAudio stream costs
tens of milliseconds, and stopping one from another thread while it is mid-
callback is what produced ``err=-50`` on every barge-in. So nothing here is
ever started or stopped per turn: recording is a flag the input callback reads,
and playing is samples queued for an output callback that writes silence when
there is nothing to say. Cutting speech off is emptying the queue.

Stream constructors are injected so both classes can be tested without a
sound card.
"""

from __future__ import annotations

import collections
import threading
from collections.abc import Callable
from typing import Any

import numpy as np

from conduit import config

StreamFactory = Callable[..., Any]

BLOCK = 512  # frames per callback: 32 ms at 16 kHz, 21 ms at 24 kHz
PREROLL_BLOCKS = 10  # ~320 ms kept from before the key went down


def _sounddevice() -> Any:
    import sounddevice  # deferred: importing it enumerates audio devices

    return sounddevice


class Recorder:
    """The mic, with ~320 ms of pre-roll so the first syllable isn't clipped."""

    def __init__(self, is_speaking: Callable[[], bool] = lambda: False,
                 stream: StreamFactory | None = None, rate: int = config.RATE) -> None:
        self.rate = rate
        self._is_speaking = is_speaking
        self._recording = False
        self._frames: list[np.ndarray] = []
        self._preroll: collections.deque[np.ndarray] = collections.deque(maxlen=PREROLL_BLOCKS)
        factory = stream or _sounddevice().InputStream
        self._stream = factory(samplerate=rate, channels=1, dtype="float32",
                               blocksize=BLOCK, callback=self._callback)
        self._stream.start()

    def _callback(self, indata: np.ndarray, frames: int, time: Any, status: Any) -> None:
        if self._recording:
            self._frames.append(indata.copy())
        elif not self._is_speaking():
            # Never bank the agent's own voice. The mic is open while it talks,
            # so without this the pre-roll fills with speech coming back through
            # the speakers, and a barge-in hands Whisper 320 ms of the agent
            # talking over itself. That showed up as the gate refusing correct
            # commands, only ever right after an interrupt: the gate was right
            # and the recorder was wrong.
            self._preroll.append(indata.copy())

    @property
    def recording(self) -> bool:
        return self._recording

    def start(self) -> None:
        if not self._recording:
            self._frames = list(self._preroll)
            self._recording = True

    def stop(self) -> np.ndarray | None:
        """The take since ``start``, as one mono float32 array. None if not recording."""
        if not self._recording:
            return None
        self._recording = False
        frames, self._frames = self._frames, []
        return np.concatenate(frames).reshape(-1) if frames else None

    def close(self) -> None:
        self._stream.close()


class Player:
    """The speaker. ``play`` queues and returns; ``stop`` empties the queue.

    Because ``play`` doesn't block, the next sentence can be synthesised while
    this one is heard, which is how a two-sentence reply starts speaking after
    the first sentence is ready instead of after both are.
    """

    def __init__(self, rate: int, stream: StreamFactory | None = None) -> None:
        self.rate = rate
        self._queue: collections.deque[np.ndarray] = collections.deque()
        self._head = 0  # samples of queue[0] already played
        self._lock = threading.Lock()
        self._idle = threading.Event()
        self._idle.set()
        factory = stream or _sounddevice().OutputStream
        self._stream = factory(samplerate=rate, channels=1, dtype="float32",
                               blocksize=BLOCK, callback=self._callback)
        self._stream.start()

    def _callback(self, outdata: np.ndarray, frames: int, time: Any, status: Any) -> None:
        out = outdata[:, 0]
        filled = 0
        with self._lock:
            while filled < frames and self._queue:
                chunk = self._queue[0]
                n = min(frames - filled, len(chunk) - self._head)
                out[filled:filled + n] = chunk[self._head:self._head + n]
                filled += n
                self._head += n
                if self._head == len(chunk):
                    self._queue.popleft()
                    self._head = 0
            if not self._queue:
                self._idle.set()
        out[filled:] = 0.0

    @property
    def busy(self) -> bool:
        return not self._idle.is_set()

    def play(self, samples: np.ndarray, rate: int) -> None:
        if rate != self.rate:
            raise ValueError(f"player runs at {self.rate} Hz, got {rate} Hz")
        chunk = np.ascontiguousarray(samples, dtype=np.float32).reshape(-1)
        if not len(chunk):
            return
        with self._lock:
            self._queue.append(chunk)
            self._idle.clear()

    def wait(self, timeout: float | None = None) -> bool:
        """Block until everything queued has been heard. False on timeout."""
        return self._idle.wait(timeout)

    def stop(self) -> bool:
        """Drop whatever hasn't been heard yet. True if anything was cut off."""
        with self._lock:
            cut = bool(self._queue)
            self._queue.clear()
            self._head = 0
            self._idle.set()
        return cut

    def close(self) -> None:
        self.stop()
        self._stream.close()
