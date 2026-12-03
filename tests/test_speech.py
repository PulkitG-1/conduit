"""Text for the ear, the always-open streams, and pipelined speech. No sound card."""

from __future__ import annotations

import threading
import time
from typing import Any

import numpy as np
import pytest

from conduit.audio import BLOCK, Player, Recorder
from conduit.speech import Voice
from conduit.text import for_ear, sentence, split_sentences


class TestText:
    @pytest.mark.parametrize(("raw", "said"), [
        ("Newest is notes.pdf", "Newest is notes"),
        ("Newest is Screenshot 2026-12-04 at 11.00.00.png", "Newest is a screenshot"),
        ("Newest is Screen Shot 2025-01-02 at 9.15.02 AM.png", "Newest is a screenshot"),
        ("Opened Spotify.", "Opened Spotify."),
        ("3 items in Downloads. Newest is report.final.docx", "3 items in Downloads. "
                                                              "Newest is report.final"),
    ])
    def test_for_ear(self, raw: str, said: str) -> None:
        assert for_ear(raw) == said

    @pytest.mark.parametrize(("raw", "parts"), [
        ("Opened Spotify. Playing.", ["Opened Spotify.", "Playing."]),
        ("3 items in Downloads. Newest is notes.pdf.", ["3 items in Downloads.",
                                                        "Newest is notes.pdf."]),
        ("At 11.00.00 it ran", ["At 11.00.00 it ran"]),
        ("  ", []),
    ])
    def test_split_sentences(self, raw: str, parts: list[str]) -> None:
        assert split_sentences(raw) == parts

    def test_sentence(self) -> None:
        assert sentence("moved 3 files") == "Moved 3 files."
        assert sentence("Done!") == "Done!"
        assert sentence("") == ""


class FakeStream:
    """Stands in for a sounddevice stream. ``pump`` is the audio thread."""

    def __init__(self, callback: Any, blocksize: int, **kw: Any) -> None:
        self.callback, self.blocksize = callback, blocksize
        self.started = self.closed = False
        self.heard: list[np.ndarray] = []

    def start(self) -> None:
        self.started = True

    def close(self) -> None:
        self.closed = True

    def pump(self, blocks: int = 1) -> None:
        for _ in range(blocks):
            out = np.full((self.blocksize, 1), np.nan, dtype=np.float32)
            self.callback(out, self.blocksize, None, None)
            self.heard.append(out[:, 0].copy())

    def feed(self, value: float) -> None:
        self.callback(np.full((self.blocksize, 1), value, dtype=np.float32),
                      self.blocksize, None, None)


def make(cls: Any, *args: Any, **kw: Any) -> tuple[Any, FakeStream]:
    made: list[FakeStream] = []

    def factory(**opts: Any) -> FakeStream:
        made.append(FakeStream(**opts))
        return made[-1]

    return cls(*args, stream=factory, **kw), made[0]


class TestPlayer:
    def test_the_stream_is_opened_once_and_left_running(self) -> None:
        player, stream = make(Player, 24000)
        assert stream.started
        player.play(np.ones(10, dtype=np.float32), 24000)
        player.stop()
        assert not stream.closed  # stopping speech never stops the stream

    def test_samples_come_out_in_order_then_silence(self) -> None:
        player, stream = make(Player, 24000)
        player.play(np.arange(1, 301, dtype=np.float32), 24000)
        player.play(np.arange(301, 601, dtype=np.float32), 24000)
        assert player.busy
        stream.pump(2)
        heard = np.concatenate(stream.heard)
        assert list(heard[:600]) == list(range(1, 601))  # across chunk and block edges
        assert not heard[600:].any() and not np.isnan(heard).any()
        assert not player.busy and player.wait(0)

    def test_stop_cuts_off_mid_sentence(self) -> None:
        player, stream = make(Player, 24000)
        player.play(np.ones(BLOCK * 10, dtype=np.float32), 24000)
        stream.pump(1)
        assert player.stop() is True
        stream.pump(1)
        assert not stream.heard[-1].any() and not player.busy
        assert player.stop() is False  # nothing left to cut

    def test_a_wrong_rate_is_refused(self) -> None:
        player, _ = make(Player, 24000)
        with pytest.raises(ValueError):
            player.play(np.ones(10, dtype=np.float32), 16000)


class TestRecorder:
    def test_preroll_is_kept_so_the_first_syllable_survives(self) -> None:
        rec, stream = make(Recorder)
        stream.feed(0.1)
        rec.start()
        stream.feed(0.2)
        audio = rec.stop()
        assert audio is not None and len(audio) == 2 * BLOCK
        assert audio[0] == pytest.approx(0.1) and audio[-1] == pytest.approx(0.2)

    def test_the_agents_own_voice_is_never_banked(self) -> None:
        speaking = True
        rec, stream = make(Recorder, is_speaking=lambda: speaking)
        stream.feed(0.9)  # the reply, coming back through the speakers
        speaking = False
        rec.start()
        stream.feed(0.2)
        audio = rec.stop()
        assert audio is not None and len(audio) == BLOCK and audio.max() == pytest.approx(0.2)

    def test_stop_without_start_is_nothing(self) -> None:
        rec, _ = make(Recorder)
        assert rec.stop() is None


class SlowSynth:
    """A synthesiser that takes ``delay`` per sentence and records the order of events."""

    def __init__(self, events: list[str], delay: float = 0.02) -> None:
        self.events, self.delay, self.calls = events, delay, 0

    def __call__(self, text: str) -> tuple[np.ndarray, int]:
        self.calls += 1
        time.sleep(self.delay)
        self.events.append(f"made {text}")
        return np.ones(BLOCK, dtype=np.float32), 24000


class RecordingPlayer(Player):
    def __init__(self, events: list[str]) -> None:
        self.events = events
        super().__init__(24000, stream=lambda **kw: FakeStream(**kw))

    def play(self, samples: np.ndarray, rate: int) -> None:
        self.events.append("play")
        super().play(samples, rate)


def drain(player: Player, stop: threading.Event) -> None:
    stream = player._stream
    while not stop.is_set():
        stream.pump(1)
        time.sleep(0.001)


@pytest.fixture
def voice():
    events: list[str] = []
    player = RecordingPlayer(events)
    synth = SlowSynth(events)
    v = Voice(synth, player, cache_dir=None)
    stop = threading.Event()
    t = threading.Thread(target=drain, args=(player, stop), daemon=True)
    t.start()
    yield v, synth, events
    stop.set()
    t.join()


class TestVoice:
    def test_the_first_sentence_plays_before_the_second_is_made(self, voice) -> None:
        v, _, events = voice
        v.say("Opened Spotify. Playing.")
        assert events == ["made Opened Spotify.", "play", "made Playing.", "play"]

    def test_first_audio_counts_only_the_first_sentence(self, voice) -> None:
        v, _, _ = voice
        spoken = v.say("Opened Spotify. Playing.")
        assert 0 < spoken.first_audio_ms < spoken.synth_ms

    def test_sentences_are_cached_one_by_one(self, voice) -> None:
        v, synth, _ = voice
        v.say("Opened Spotify. Playing.")
        spoken = v.say("Playing. Opened Spotify.")
        assert synth.calls == 2 and spoken.first_audio_ms == 0.0

    def test_stop_outside_a_reply_does_nothing(self, voice) -> None:
        v, _, _ = voice
        assert v.stop() is False

    def test_barge_in_cuts_the_reply_and_skips_the_rest(self, voice) -> None:
        v, synth, _ = voice
        cut: list[bool] = []
        threading.Timer(0.01, lambda: cut.append(v.stop())).start()
        spoken = v.say("One. Two. Three. Four.")
        assert cut == [True] and spoken.interrupted
        assert synth.calls < 4 and not v.speaking
