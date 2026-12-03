"""Drive the full agent with typed text instead of speech.

Each argument is one turn. Typed input never went through speech recognition,
so it counts as heard perfectly and the confidence gate never refuses it.
Everything after that is the real agent with real tools: "open Notes" opens
Notes, and a deletion is still read back and waits for a "confirm" turn.

    python tools/run_text.py "open Spotify and play some music"
    python tools/run_text.py "open Chrome and tell me what's in my downloads"
"""

import os
import sys

# Run from anywhere: resolve the repo root, make conduit/gate importable, and
# work from the root so labels.csv, evalset/, gate.json and recordings/ resolve.
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)

import time

import conduit
import gate

conduit.speak = lambda text: 0.0        # print the reply, don't say it
conduit.record = lambda *a, **k: None   # typed turns stay out of the latency log
gate.confidence = lambda sig: 1.0       # typed, not heard

for text in sys.argv[1:]:
    print(f"\n>>> {text}")
    t0 = time.perf_counter()
    if conduit.PENDING is not None:     # the previous turn asked for a confirmation
        conduit.resolve_pending(text, {}, t0, 0)
    else:
        conduit.loop(text, t0, 0, 1.0)
