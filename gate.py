"""The gate: decides whether a transcript is trustworthy enough to act on.

Two layers, kept deliberately separate because they fail differently.

  reject(sig)       Deterministic rules for output that cannot be real speech
                    (silence, repetition loops, impossible speech rates).
                    A rejected turn is dropped silently - the user never
                    asked for anything, so answering would be noise.

  confidence(sig)   A logistic model fitted on labelled clips, returning
                    P(the transcript is exactly what was said). Below the
                    operating point we ask the user to repeat instead of
                    acting on a guess.

Nothing here is calibrated until calibrate.py has written gate.json.
Without that file confidence() returns 1.0 and the gate is a no-op, so the
agent behaves exactly as it did before. That is deliberate: an uncalibrated
threshold is worse than no threshold, because it looks like a measurement.
"""

import json
import math
import os
import re

# Next to this file, not the working directory, so every script finds the same one.
GATE_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "gate.json")

# Bump when signals() changes shape, so cached signal dicts are invalidated
# rather than silently missing a key.
SIG_VERSION = 2

# Candidate signals. calibrate.py reports single-feature AUC for all of them
# and fits on ACTIVE only.
ALL_FEATURES = ("avg_logprob", "no_speech_prob", "compression_ratio",
                "chars_per_sec", "rms_db", "duration", "n_tokens")

# One feature, chosen by `calibrate.py --sweep` across 7 candidate sets on 41
# clips. It beat every combination tried: leave-one-out AUC 0.987 against 0.931
# for the four-feature set that used to sit here, and 0/14 false accepts
# against 1/14. The four were my guess before there was data; three of their
# four single-feature AUCs flipped sign once the adversarial clips existed.
#
# avg_logprob+duration scored a better Brier (0.065 against 0.083), and was
# rejected anyway: duration has no causal link to whether a transcript is
# right. In this eval set it proxies for category, because the `partial` clips
# are short and all wrong. That win would not survive real turns, where
# duration tracks how long the command is.
#
# Re-run the sweep whenever the ASR model or the clip set changes. This is a
# measurement, not a principle.
ACTIVE = ("avg_logprob",)

KNOWN_HALLUCINATIONS = {"you", "thank you", "thanks for watching", "bye",
                        "thanks", "subscribe", "okay", "oh"}


def signals(result, audio=None, rate=16000):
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
                          for s, w in zip(segs, weights)) / total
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


def reject(sig):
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


def _load():
    if not os.path.exists(GATE_FILE):
        return None
    try:
        with open(GATE_FILE) as f:
            g = json.load(f)
    except (OSError, ValueError):
        return None
    if not all(k in g for k in ("features", "mean", "std", "w", "b", "threshold")):
        return None
    return g


GATE = _load()


def calibrated():
    return GATE is not None


def confidence(sig):
    """P(transcript is exactly right), or 1.0 when no fitted gate exists."""
    if GATE is None:
        return 1.0
    z = GATE["b"]
    for name, mean, std, w in zip(GATE["features"], GATE["mean"], GATE["std"], GATE["w"]):
        z += w * ((sig[name] - mean) / (std or 1.0))
    return 1.0 / (1.0 + math.exp(-max(min(z, 30.0), -30.0)))


def threshold(risk="destructive"):
    """How much confidence is required before acting, by what the action costs.

    Launching the wrong app costs a keypress, so the bar is low and a mishearing
    getting through is cheap. Trashing the wrong files is not recoverable, so
    the bar is high AND the action is read back for confirmation. One signal,
    two prices, because the cost of being wrong is not the same in both
    directions.

    calibrate.py derives each from its own false-accept budget. Defaults to the
    strict one: a caller that forgets to say what it is about to do gets the
    careful threshold, not the loose one.
    """
    if GATE is None:
        return 0.0
    by_risk = GATE.get("thresholds")
    if isinstance(by_risk, dict) and risk in by_risk:
        return float(by_risk[risk])
    return float(GATE.get("threshold", 0.0))   # gate.json from before risk tiers


def verdict(sig, risk="safe"):
    """('reject'|'clarify'|'act', confidence, reason).

    Called with risk="safe" before the model runs, which only drops audio too
    poor to be worth a model call. The real decision happens after the model
    has chosen a tool, when there is something to price.
    """
    why = reject(sig)
    if why:
        return "reject", 0.0, why
    p = confidence(sig)
    t = threshold(risk)
    if p < t:
        return "clarify", p, f"confidence {p:.2f} below {t:.2f}"
    return "act", p, ""
