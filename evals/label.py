"""Label leftover clips from recordings/ into the committed eval set.

Clips land in recordings/ every time you talk to the agent. This pulls the
unlabelled ones into evalset/ with what you actually said, so they become part
of the suite anyone can rerun. collect.py is the other way in - it records
adversarial clips to a script instead of harvesting real ones.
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
import shutil
import subprocess

import mlx_whisper

from conduit.config import ASR_MODEL, ASR_PROMPT

LABELS = "labels.csv"
OUT = "evalset"
FIELDS = ["file", "truth", "category"]

os.makedirs(OUT, exist_ok=True)
done = set()
if os.path.exists(LABELS):
    with open(LABELS) as f:
        done = {os.path.basename(r["file"]) for r in csv.DictReader(f)}

files = [p for p in sorted(glob.glob("recordings/2*.wav"))
         if os.path.basename(p) not in done]
print(f"{len(files)} clips to label.")
print("Listen, then type what you ACTUALLY said.")
print("Enter = Whisper got it exactly right · s = skip unclear clip · r = replay · q = quit\n")

new_file = not os.path.exists(LABELS)
with open(LABELS, "a", newline="") as f:
    w = csv.DictWriter(f, fieldnames=FIELDS)
    if new_file:
        w.writeheader()
    for path in files:
        heard = mlx_whisper.transcribe(path, path_or_hf_repo=ASR_MODEL, language="en",
                                       initial_prompt=ASR_PROMPT, temperature=0.0)["text"].strip()
        while True:
            subprocess.run(["afplay", path])
            prompt = f"{os.path.basename(path)}  whisper heard: {heard!r}\n  you said > "
            ans = input(prompt).strip()
            if ans != "r":
                break
        if ans == "q":
            break
        if ans == "s":
            continue
        dest = os.path.join(OUT, os.path.basename(path))
        shutil.copy2(path, dest)          # copy, so recordings/ stays a plain log
        w.writerow({"file": dest, "truth": ans or heard, "category": "clean"})
        f.flush()
print("saved to", LABELS)
