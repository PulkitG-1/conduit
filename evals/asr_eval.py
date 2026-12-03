import os
import sys

# Run from anywhere: resolve the repo root, make the conduit package importable, and
# work from the root so labels.csv, evalset/, gate.json and recordings/ resolve.
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)

import csv
import re
import statistics
import time

import mlx_whisper

from conduit.config import ASR_PROMPT

with open("labels.csv") as f:
    rows = list(csv.DictReader(f))
VARIANTS = {
    "small / no prompt": ("mlx-community/whisper-small-mlx", None),
    "small / prompt":    ("mlx-community/whisper-small-mlx", ASR_PROMPT),
    "turbo / no prompt": ("mlx-community/whisper-large-v3-turbo", None),
    "turbo / prompt":    ("mlx-community/whisper-large-v3-turbo", ASR_PROMPT),
}

def norm(s):
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s]", "", s.lower().replace("'", ""))).strip()

def wer(ref, hyp):   # word error rate: edits needed / words said
    r, h = ref.split(), hyp.split()
    row = list(range(len(h) + 1))
    for i in range(1, len(r) + 1):
        diag, row[0] = row[0], i
        for j in range(1, len(h) + 1):
            diag, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, diag + (r[i - 1] != h[j - 1]))
    return row[-1] / max(len(r), 1)

for name, (model, prompt) in VARIANTS.items():
    kw = {"initial_prompt": prompt} if prompt else {}
    # load and warm before timing anything
    mlx_whisper.transcribe(rows[0]["file"], path_or_hf_repo=model, language="en", **kw,
                           temperature=0.0)
    exact, wers, ms, misses = 0, [], [], []
    for r in rows:
        t = time.perf_counter()
        out = mlx_whisper.transcribe(r["file"], path_or_hf_repo=model, language="en", **kw,
                                     temperature=0.0)["text"]
        ms.append((time.perf_counter() - t) * 1000)
        ref, hyp = norm(r["truth"]), norm(out)
        wers.append(wer(ref, hyp))
        if ref == hyp:
            exact += 1
        else:
            misses.append(f"{r['truth']!r} -> {out.strip()!r}")
    print(f"\n{name:18} exact {exact}/{len(rows)}   WER {statistics.mean(wers):.1%}   "
          f"p50 {statistics.median(ms):.0f}ms")
    for m in misses:
        print("    miss:", m)
