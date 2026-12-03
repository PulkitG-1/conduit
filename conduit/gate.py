"""The gate: decides whether a transcript is trustworthy enough to act on.

Two layers, kept deliberately separate because they fail differently.

  reject(sig)       Deterministic rules for output that cannot be real speech
                    (silence, repetition loops, impossible speech rates).
                    A rejected turn is dropped silently - the user never
                    asked for anything, so answering would be noise.

  Gate.confidence   A logistic model fitted on labelled clips, returning
                    P(the transcript is exactly what was said). Below the
                    operating point we ask the user to repeat instead of
                    acting on a guess.

Nothing here is calibrated until calibrate.py has written gate.json.
Without that file Gate.confidence() returns 1.0 and the gate is a no-op, so the
agent behaves exactly as it did before. That is deliberate: an uncalibrated
threshold is worse than no threshold, because it looks like a measurement.
"""

import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from conduit.config import GATE_FILE

Signals = dict[str, Any]

# Bump when signals() changes shape, so cached signal dicts are invalidated
# rather than silently missing a key.
SIG_VERSION = 2

# Candidate signals. calibrate.py reports single-feature AUC for all of them
# and fits on ACTIVE only.
ALL_FEATURES = ("avg_logprob", "no_speech_prob", "compression_ratio",
                "chars_per_sec", "rms_db", "duration", "n_tokens")

# What a plain `calibrate.py` run fits on. Chosen by `calibrate.py --sweep`, which
# fits every candidate set and scores it leave-one-out (docs/ENGINEERING.md has
# the table). avg_logprob alone reached AUC 0.906; adding duration took it to
# 0.937 and cut false rejects from 24% to 18% at the same false-accept rate.
# Duration helps because Whisper's confidence is unreliable on very short clips:
# a correctly heard 0.6 s "pause" can score worse than a real mishearing.
#
# Re-run the sweep whenever the ASR model, its prompt or the clip set changes.
# This is a measurement, not a principle.
ACTIVE = ("avg_logprob", "duration")

KNOWN_HALLUCINATIONS = {"you", "thank you", "thanks for watching", "bye",
                        "thanks", "subscribe", "okay", "oh"}


def signals(result: dict[str, Any], audio: Any = None, rate: int = 16_000) -> Signals:
    """Pull every signal we can get out of one Whisper result.

    `result` is the dict mlx_whisper.transcribe returns. `audio` is the
    float32 array that was fed to it, used only for loudness - pass None and
    rms_db falls back to a neutral value.
    """
    segs = result.get("segments") or []
    text = (result.get("text") or "").strip()

    if audio is not None and len(audio):
        duration = len(audio) / rate
        rms = float((audio.astype("float64") ** 2).mean() ** 0.5)
        rms_db = 20 * math.log10(rms + 1e-9)
    else:
        duration = float(segs[-1].get("end", 0.0)) if segs else 0.0
        rms_db = -30.0

    if segs:
        # Weight by segment length: a 2s segment should count more than a 0.1s one.
        weights = [max(float(s.get("end", 0)) - float(s.get("start", 0)), 1e-3) for s in segs]
        total = sum(weights)
        avg_logprob = sum(float(s.get("avg_logprob", -1.0)) * w
                          for s, w in zip(segs, weights, strict=True)) / total
        no_speech_prob = max(float(s.get("no_speech_prob", 0.0)) for s in segs)
        compression_ratio = max(float(s.get("compression_ratio", 1.0)) for s in segs)
        # avg_logprob is a MEAN over tokens, so its scale depends on how many
        # there were. Long commands carry predictable filler that pulls the
        # average up; short ones do not. Counting tokens lets the fit normalise
        # for that instead of penalising "pause" for being one word.
        n_tokens = sum(len(s.get("tokens") or []) for s in segs)
    else:
        # No segments at all. Whisper produced text with nothing behind it.
        avg_logprob, no_speech_prob, compression_ratio, n_tokens = -3.0, 1.0, 1.0, 0

    return {"text": text,
            "duration": duration,
            "rms_db": rms_db,
            "avg_logprob": avg_logprob,
            "no_speech_prob": no_speech_prob,
            "compression_ratio": compression_ratio,
            "n_tokens": n_tokens,
            "chars_per_sec": len(text) / max(duration, 0.1)}


def reject(sig: Signals) -> str | None:
    """Deterministic non-speech check. Returns a reason string, or None to pass.

    These are rules, not probabilities, because each one describes output that
    is impossible rather than merely unlikely. A probability model trained on
    forty clips should not be asked to rediscover them.
    """
    t = re.sub(r"[^\w\s']", " ", sig["text"].lower()).strip()
    if len(t) < 2:
        return "empty"
    if t in KNOWN_HALLUCINATIONS:
        return "known hallucination"
    if sig["chars_per_sec"] > 30:
        return f"{sig['chars_per_sec']:.0f} chars/sec is faster than speech"
    words = t.split()
    if len(words) >= 6 and len(set(words)) / len(words) < 0.3:
        return "repetition loop"
    return None


_REQUIRED = ("features", "mean", "std", "w", "b", "threshold")


@dataclass(frozen=True)
class Gate:
    """A fitted gate, or an empty one that lets everything through.

    Loaded once by whoever needs it and passed in, rather than read at import,
    so a test can hand the agent any gate it likes and nothing touches disk
    until it is asked to.
    """

    params: dict[str, Any] | None = None
    why_off: str = "no gate.json, so every transcript passing the rules is acted on"

    @classmethod
    def load(cls, path: Path = GATE_FILE, asr_prompt: str | None = None) -> "Gate":
        """Read gate.json. Off, with a reason, if it is missing, broken or stale.

        A gate fitted under a different ASR prompt is refused: avg_logprob
        depends on what the decoder was primed with, so its threshold no longer
        describes this decoder.
        """
        try:
            params = json.loads(Path(path).read_text())
        except FileNotFoundError:
            return cls()
        except (OSError, ValueError) as e:
            return cls(why_off=f"gate.json unreadable ({e})")
        if not all(k in params for k in _REQUIRED):
            return cls(why_off="gate.json is missing fitted parameters")
        if asr_prompt is not None and params.get("asr_prompt") not in (None, True, asr_prompt):
            return cls(why_off="gate.json was fitted under a different ASR prompt")
        return cls(params)

    @property
    def calibrated(self) -> bool:
        return self.params is not None

    def confidence(self, sig: Signals) -> float:
        """P(transcript is exactly right), or 1.0 when no fitted gate exists."""
        g = self.params
        if g is None:
            return 1.0
        z = g["b"]
        for name, mean, std, w in zip(g["features"], g["mean"], g["std"], g["w"], strict=True):
            z += w * ((sig[name] - mean) / (std or 1.0))
        return 1.0 / (1.0 + math.exp(-max(min(z, 30.0), -30.0)))

    def threshold(self, risk: str = "destructive") -> float:
        """How much confidence is required before acting, by what the action costs.

        Launching the wrong app costs a keypress, so the bar is low and a
        mishearing getting through is cheap. Trashing the wrong files is not
        recoverable, so the bar is high AND the action is read back for
        confirmation. One signal, two prices.

        calibrate.py derives each from its own false-accept budget. Defaults to
        the strict one: a caller that forgets to say what it is about to do gets
        the careful threshold, not the loose one.
        """
        g = self.params
        if g is None:
            return 0.0
        by_risk = g.get("thresholds")
        if isinstance(by_risk, dict) and risk in by_risk:
            return float(by_risk[risk])
        return float(g.get("threshold", 0.0))  # gate.json from before risk tiers

    def verdict(self, sig: Signals, risk: str = "safe") -> tuple[str, float, str]:
        """('reject' | 'clarify' | 'act', confidence, reason).

        Called with risk="safe" before the model runs, which only drops audio
        too poor to be worth a model call. The real decision happens after the
        model has chosen a tool, when there is something to price.
        """
        why = reject(sig)
        if why:
            return "reject", 0.0, why
        p = self.confidence(sig)
        t = self.threshold(risk)
        if p < t:
            return "clarify", p, f"confidence {p:.2f} below {t:.2f}"
        return "act", p, ""

    def describe(self) -> str:
        """One line for startup, so it is obvious which gate is running."""
        if self.params is None:
            return f"gate off · {self.why_off}. run evals/calibrate.py"
        v, f = self.params["validation"], self.params["fitted_on"]
        return (f"gate on  · safe {self.threshold('safe'):.2f} · "
                f"destructive {self.threshold('destructive'):.2f} + spoken confirmation "
                f"({v['method']}, {f['clips']} clips, {f['misheard']} misheard)")
