"""Latency by model and turn type, from turns.jsonl.

ready  key released until the reply is decided and any action is done.
heard  ready, plus synthesis before the first sound: zero when the opening
       sentence is cached, and later sentences are synthesised while earlier
       ones play. Heard is what you experience.

Run:  python tools/stats.py        every logged turn
      python tools/stats.py 50     the last 50
"""

import os
import sys

# Run from anywhere: resolve the repo root, make the conduit package importable, and
# work from the root so labels.csv, evalset/, gate.json and recordings/ resolve.
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)

import json
import statistics
from collections import defaultdict

with open("turns.jsonl") as f:
    rows = [json.loads(line) for line in f if line.strip()]
if len(sys.argv) > 1:
    rows = rows[-int(sys.argv[1]):]

groups = defaultdict(list)
for r in rows:
    groups[(str(r.get("model")), str(r.get("path", "?")))].append(r)

print(f"{'model':14} {'path':12} {'n':>4}  {'ready p50':>9}  {'heard p50':>9}  {'heard max':>9}")
for (model, path), rs in sorted(groups.items()):
    ready = [r["to_speech_ms"] for r in rs]
    heard = [r["to_speech_ms"] + r.get("tts_ms", 0) for r in rs]
    print(f"{model:14} {path:12} {len(rs):4}  {statistics.median(ready):7.0f}ms  "
          f"{statistics.median(heard):7.0f}ms  {max(heard):7.0f}ms")
