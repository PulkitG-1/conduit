"""Compare live turns against the eval clips the gate was fitted on.

The threshold was chosen on evalset/. If live turns score systematically lower
for the same words, the eval set is not representative of production and the
number does not transfer. That is a bigger problem than the threshold being
slightly wrong, so it is worth measuring before touching anything.

Run:  python evals/diagnose.py        last 8 live turns
      python evals/diagnose.py 20     last 20
"""

import os
import sys

# Run from anywhere: resolve the repo root, make the conduit package importable, and
# work from the root so labels.csv, evalset/, gate.json and recordings/ resolve.
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)
import csv
import glob
import os
import statistics
import sys

import mlx_whisper
import numpy as np
import soundfile as sf

from conduit import gate
from conduit.config import ASR_MODEL, ASR_PROMPT

G = gate.Gate.load(asr_prompt=ASR_PROMPT)
BAR = G.threshold("destructive")   # the strict bar: the one a mismatch would hurt most


def sig_for(path):
    audio, rate = sf.read(path, dtype="float32")
    res = mlx_whisper.transcribe(path, path_or_hf_repo=ASR_MODEL, language="en",
                                 initial_prompt=ASR_PROMPT, temperature=0.0)
    return gate.signals(res, np.asarray(audio), rate)


def show(label, rows):
    print(f"\n{label}")
    print(f"  {'file':26} {'dur':>5} {'logprob':>8} {'conf':>6} {'pass':>5}  text")
    for name, s in rows:
        p = G.confidence(s)
        print(f"  {name:26} {s['duration']:5.2f} {s['avg_logprob']:8.3f} "
              f"{p:6.2f} {'yes' if p >= BAR else 'NO':>5}  {s['text'][:32]!r}")


n = int(sys.argv[1]) if len(sys.argv) > 1 else 8

print(G.describe())
if G.params:
    print(f"gate: {G.params['features']}, scoring against the destructive bar {BAR:.2f}")

with open("labels.csv") as f:
    LABELS = list(csv.DictReader(f))
labelled = {os.path.basename(r["file"]) for r in LABELS}
live = [p for p in sorted(glob.glob("recordings/2*.wav"))
        if os.path.basename(p) not in labelled][-n:]
live_rows = [(os.path.basename(p), sig_for(p)) for p in live]
show(f"live turns, newest {len(live_rows)} not already in the eval set", live_rows)

clean = [r for r in LABELS
         if r.get("category") == "clean" and os.path.exists(r["file"])]
eval_rows = [(os.path.basename(r["file"]), sig_for(r["file"])) for r in clean]
show(f"eval set, clean category ({len(eval_rows)} clips) - what the gate was fitted on",
     eval_rows)

lv = [s["avg_logprob"] for _, s in live_rows]
ev = [s["avg_logprob"] for _, s in eval_rows]
if lv and ev:
    print("\navg_logprob distribution")
    print(f"  live      n={len(lv):3}  median {statistics.median(lv):+.3f}  "
          f"min {min(lv):+.3f}  max {max(lv):+.3f}")
    print(f"  eval/clean n={len(ev):3}  median {statistics.median(ev):+.3f}  "
          f"min {min(ev):+.3f}  max {max(ev):+.3f}")
    print(f"  shift     {statistics.median(lv) - statistics.median(ev):+.3f}")
    pl = sum(1 for _, s in live_rows if G.confidence(s) >= BAR)
    pe = sum(1 for _, s in eval_rows if G.confidence(s) >= BAR)
    print(f"\n  would pass the gate:  live {pl}/{len(lv)}   eval/clean {pe}/{len(ev)}")
    print("\n  If the live median sits well below the eval median, the eval set is not")
    print("  measuring production and the threshold is fitted to the wrong thing.")
    print("  The fix is more live clips in the eval set, not a lower threshold.")
