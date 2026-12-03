"""Tests for the gate's maths. No audio, no models - synthetic signals only.

Run: python tests/test_gate.py
"""

import os
import sys

# Run from anywhere: resolve the repo root, make conduit/gate importable, and
# work from the root so labels.csv, evalset/, gate.json and recordings/ resolve.
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "evals"))   # calibrate.py, the thing under test
os.chdir(ROOT)
import json, math, os, random, sys, types

# Stub the heavy imports so calibrate can be imported in isolation.
for name, attrs in [("mlx_whisper", {"transcribe": lambda *a, **k: {}}),
                    ("soundfile", {"read": lambda *a, **k: (None, 16000)}),
                    ("sounddevice", {}),
                    ("conduit", {"ASR_MODEL": "test-asr", "ASR_PROMPT": "p"})]:
    m = types.ModuleType(name)
    for k, v in attrs.items():
        setattr(m, k, v)
    sys.modules.setdefault(name, m)

import numpy as np
import gate
import calibrate as C

FAILS = []


def check(cond, msg):
    print(("  ok   " if cond else "  FAIL ") + msg)
    if not cond:
        FAILS.append(msg)


def sig(text="open spotify", dur=1.2, rms_db=-25.0, lp=-0.3, nsp=0.02, comp=1.4):
    return {"text": text, "duration": dur, "rms_db": rms_db, "avg_logprob": lp,
            "no_speech_prob": nsp, "compression_ratio": comp,
            "chars_per_sec": len(text) / max(dur, 0.1)}


print("\nsignals()")
res = {"text": " Open notes. ",
       "segments": [{"start": 0.0, "end": 1.0, "avg_logprob": -0.4,
                     "no_speech_prob": 0.01, "compression_ratio": 1.2},
                    {"start": 1.0, "end": 3.0, "avg_logprob": -0.1,
                     "no_speech_prob": 0.30, "compression_ratio": 1.9}]}
audio = np.full(16000 * 3, 0.1, dtype="float32")
s = gate.signals(res, audio, 16000)
check(s["text"] == "Open notes.", "strips whitespace from text")
check(abs(s["duration"] - 3.0) < 1e-6, "duration from the audio length")
check(abs(s["avg_logprob"] - (-0.2)) < 1e-9,
      f"avg_logprob is duration-weighted, not a plain mean (got {s['avg_logprob']:.3f}, "
      f"plain mean would be -0.25)")
check(s["no_speech_prob"] == 0.30, "no_speech_prob takes the worst segment")
check(s["compression_ratio"] == 1.9, "compression_ratio takes the worst segment")
check(abs(s["rms_db"] - 20 * math.log10(0.1)) < 0.01, "rms_db from the samples")
check(abs(s["chars_per_sec"] - 11 / 3) < 1e-6, "chars_per_sec = chars / duration")

s0 = gate.signals({"text": "hi", "segments": []}, None, 16000)
check(s0["avg_logprob"] == -3.0 and s0["no_speech_prob"] == 1.0,
      "no segments falls back to worst-case values, not a crash")

print("\nreject()")
check(gate.reject(sig(text="")) == "empty", "empty text")
check(gate.reject(sig(text="a")) == "empty", "one character")
check(gate.reject(sig(text="Thank you.")) == "known hallucination", "known phrase")
check(gate.reject(sig(text="x" * 200, dur=1.0)) is not None, "impossible speech rate")
check(gate.reject(sig(text="google play " * 6, dur=12.0)) == "repetition loop",
      "the google-play loop")
check(gate.reject(sig(text="open spotify")) is None, "a real command passes")
check(gate.reject(sig(text="pause", dur=0.4)) is None,
      "a short real command passes (5 chars / 0.4s = 12.5 c/s, under the limit)")

print("\nauc()")
check(C.auc([0.9, 0.8], [1, 1]) != C.auc([0.9, 0.8], [1, 1]), "nan when one class is absent")
check(C.auc([0.9, 0.1], [1, 0]) == 1.0, "perfect separation is 1.0")
check(C.auc([0.1, 0.9], [1, 0]) == 0.0, "inverted separation is 0.0")
check(C.auc([0.5, 0.5], [1, 0]) == 0.5, "ties are 0.5")

print("\nfit() + predict()")
random.seed(0)
X, Y = [], []
for _ in range(60):
    good = random.random() < 0.6
    X.append([random.gauss(-0.3 if good else -1.1, 0.2),
              random.gauss(0.02 if good else 0.4, 0.05)])
    Y.append(1 if good else 0)
w, b, mean, std = C.fit(X, Y)
preds = [C.predict(x, w, b, mean, std) for x in X]
check(C.auc(preds, Y) > 0.9, f"separable data gives high AUC (got {C.auc(preds, Y):.3f})")
check(all(0.0 <= p <= 1.0 for p in preds), "every prediction is a probability")
check(C.brier(preds, Y) < C.brier([sum(Y) / len(Y)] * len(Y), Y),
      "beats the base rate on separable data")

Xc = [[1.0, 2.0]] * 10
wc, bc, mc, sc = C.fit(Xc, [1, 0] * 5)
check(all(x == 1.0 for x in sc), "a zero-variance column gets std 1.0, no divide by zero")
check(all(p == p for p in [C.predict(Xc[0], wc, bc, mc, sc)]), "and still predicts")

print("\ngate.confidence() agrees with calibrate.predict()")
gate.GATE = {"features": ["avg_logprob", "no_speech_prob"],
             "mean": [float(m) for m in mean], "std": [float(s) for s in std],
             "w": [float(x) for x in w], "b": float(b), "threshold": 0.5}
a = gate.confidence({"avg_logprob": X[0][0], "no_speech_prob": X[0][1]})
check(abs(a - preds[0]) < 1e-9,
      f"same weights, same number ({a:.6f} vs {preds[0]:.6f}) - the shipped path "
      f"and the fitting path cannot drift")

print("\nverdict()")
gate.GATE["threshold"] = 0.5
v, p, why = gate.verdict(sig(text=""))
check(v == "reject", "rules win before the model runs")
gate.GATE = None
v, p, why = gate.verdict(sig())
check(v == "act" and p == 1.0, "no gate.json means confidence 1.0 and act - a no-op")
check(gate.calibrated() is False, "calibrated() reports no gate")

print("\nrates()")
sc = [0.9, 0.8, 0.6, 0.4, 0.2, 0.1]
lb = [1, 1, 1, 0, 0, 0]
fa, fr, nn, pp = C.rates(sc, lb, 0.5)
check(fa == 0.0 and fr == 0.0, "a clean split has no errors at 0.5")
fa, _, _, _ = C.rates(sc, lb, 0.3)
check(abs(fa - 1 / 3) < 1e-9, "lowering the threshold admits one negative")
_, fr, _, _ = C.rates(sc, lb, 0.7)
check(abs(fr - 1 / 3) < 1e-9, "raising it rejects one positive")
prev = -1
mono = True
for t in [i / 20 for i in range(1, 20)]:
    f, _, _, _ = C.rates(sc, lb, t)
    mono = mono and f <= (1.0 if prev < 0 else prev + 1e-12)
    prev = f
check(mono, "false-accept is non-increasing as the threshold rises")

print("\nreliability()")
rows = C.reliability([0.05, 0.15, 0.85, 0.95, 1.0], [0, 0, 1, 1, 1])
check(sum(r[2] for r in rows) == 5, "every clip lands in exactly one bin, 1.0 included")
check(rows[0][4] == 0.0 and rows[-1][4] == 1.0, "observed rate per bin")

print("\nMIN_NEGATIVES refusal")
check(C.MIN_NEGATIVES >= 8, f"the floor is {C.MIN_NEGATIVES}, matching the stated"
      f" '~10 mishearings' bar")
check(C.MAX_FALSE_ACCEPT <= 0.10, "false-accept budget is 10% or tighter")

print()
if FAILS:
    print(f"{len(FAILS)} FAILED:")
    for m in FAILS:
        print("  -", m)
    sys.exit(1)
print("all passed")
