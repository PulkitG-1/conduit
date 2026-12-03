"""A/B two ASR prompts through the whole pipeline, with nothing else changed.

The prompt and the decoder temperature were changed in the same step, so the
regression that followed cannot be attributed. This isolates the prompt: same
clips, same model, same temperature, same fit procedure, two prompt strings.

Run:  python evals/ab_prompt.py
"""

import os
import sys

# Run from anywhere: resolve the repo root, make the conduit package importable, and
# work from the root so labels.csv, evalset/, gate.json and recordings/ resolve.
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)
import csv
import os
import statistics

import calibrate as C
import mlx_whisper
import numpy as np
import soundfile as sf

from conduit import gate
from conduit.config import ASR_MODEL

BEFORE = ("Voice commands for a Mac: open Spotify, play the music, pause, next song, "
          "what's playing, what's on my calendar, what's in my clipboard, "
          "what files are in my downloads, open Chrome.")
AFTER = ("Voice commands for a Mac: open Spotify, open Notes, play the music, "
         "pause, next song, what's playing, what's on my calendar, "
         "what's in my clipboard, what files are in my downloads, open Chrome.")

with open("labels.csv") as f:
    rows = [r for r in csv.DictReader(f) if os.path.exists(r["file"])]


def run(prompt):
    data = []
    for r in rows:
        audio, rate = sf.read(r["file"], dtype="float32")
        res = mlx_whisper.transcribe(r["file"], path_or_hf_repo=ASR_MODEL, language="en",
                                     initial_prompt=prompt, temperature=0.0)
        sig = gate.signals(res, np.asarray(audio), rate)
        y = 1 if C.norm(sig["text"]) == C.norm(r["truth"]) else 0
        data.append((r["file"], r.get("category", "clean"), r["truth"], sig, y))

    exact = sum(d[4] for d in data)
    gated = [d for d in data if not gate.reject(d[3])]
    ruled = len(data) - len(gated)
    y = [d[4] for d in gated]
    X = [[d[3][f] for f in ("avg_logprob",)] for d in gated]
    loo = C.loo_scores(X, y)
    t = C.pick_threshold(loo, y)
    fa, fr, nn, pp = C.rates(loo, y, t) if t else (float("nan"),) * 4
    notes = [d[3]["avg_logprob"] for d in data
             if C.norm(d[2]) == "open notes" and d[4] == 1]
    return {"exact": exact, "ruled": ruled, "pos": sum(y), "neg": len(y) - sum(y),
            "auc": C.auc(loo, y), "brier": C.brier(loo, y),
            "base": C.brier([statistics.mean(y)] * len(y), y),
            "thr": t, "fa": fa, "fr": fr, "nn": nn, "pp": pp,
            "notes": statistics.median(notes) if notes else float("nan"),
            "notes_n": len(notes)}


print(f"{len(rows)} clips, whisper-small, temperature=0.0, gate on avg_logprob only\n")
res = {}
for name, p in [("without 'open Notes'", BEFORE), ("with 'open Notes'", AFTER)]:
    print(f"running: {name}")
    res[name] = run(p)

print(f"\n{'':24} {'exact':>7} {'rules':>6} {'pos':>5} {'neg':>5} {'AUC':>7}"
      f" {'Brier':>7} {'base':>7} {'thr':>5} {'FA':>7} {'FR':>7} {'open notes':>11}")
for name, r in res.items():
    print(f"{name:24} {r['exact']:>3}/{len(rows):<3} {r['ruled']:>6} {r['pos']:>5}"
          f" {r['neg']:>5} {r['auc']:>7.3f} {r['brier']:>7.4f} {r['base']:>7.4f}"
          f" {r['thr'] if r['thr'] else 0:>5.2f}"
          f" {r['fa']:>6.1%} {r['fr']:>6.1%} {r['notes']:>11.3f}")

a, b = res["without 'open Notes'"], res["with 'open Notes'"]
print(f"\n'open notes' median avg_logprob: {a['notes']:+.3f} -> {b['notes']:+.3f}"
      f"  (n={b['notes_n']}, threshold is around -0.6)")
print(f"exact match: {a['exact']} -> {b['exact']}")
print(f"false reject: {a['fr']:.1%} -> {b['fr']:.1%}")
print("\nIf the prompt barely moves these, the regression came from pinning the")
print("decoder temperature, and the right reading is that the eval got honest")
print("rather than that the gate got worse.")
