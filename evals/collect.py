"""Record the adversarial ASR set.

The existing 23 clips are clean studio-quiet commands, and Whisper gets 21 of
them right. Two mishearings cannot calibrate anything, so this script records
clips chosen to be hard on purpose: homophones, half-finished words, mumbling,
speech from across the room, and key-held-over-silence.

This is the ASR failure mode only - "did it hear me correctly". Whether the
agent picks the right tool for a sentence it heard perfectly is a different
failure, and it lives in eval_tools.py. Keeping them apart matters: mixing
them produces a number that cannot tell you which half is broken.

Run:  python evals/collect.py              work through the adversarial script
      python evals/collect.py homophone    one category only
      python evals/collect.py --clean      record clean positives (see below)
      python evals/collect.py --list       show the script without recording

--clean matters as much as the adversarial set. The script below is almost all
negatives, so a set built only from it splits the two classes by recording
session, and the gate then partly learns "which day was this" instead of "was
this heard right". calibrate.py warns when that has happened. Record the clean
clips in the SAME sitting as the adversarial ones.

Controls per clip:  Enter to start, Enter to stop, then
                    Enter = keep · r = redo · s = skip · q = quit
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
import queue
import subprocess
import sys
from datetime import datetime

import numpy as np
import sounddevice as sd
import soundfile as sf

RATE = 16000
LABELS = "labels.csv"
OUT = "evalset"          # committed, unlike recordings/ - the eval set has to be rerunnable
FIELDS = ["file", "truth", "category"]

# (category, what to say, how to say it)
SCRIPT = [
    ("homophone", "open nodes", "say 'nodes', not 'notes' - clearly"),
    ("homophone", "play the mew sick", "three separate words, straight-faced"),
    ("homophone", "pause the cause", "both words, normal pace"),
    ("homophone", "next sonnet", "'sonnet', not 'song'"),
    ("homophone", "what's clipping", "'clipping', not 'playing'"),
    ("homophone", "open the colander", "'colander', not 'calendar'"),

    ("partial", "open Spoti", "cut yourself off mid-word, then release"),
    ("partial", "play the mu", "stop mid-word"),
    ("partial", "what's on my cal", "stop mid-word"),
    ("partial", "ne", "just the first syllable of 'next'"),

    ("mumble", "open Spotify", "mumble it, barely open your mouth"),
    ("mumble", "what's playing", "mumble it"),
    ("mumble", "next song", "mumble it"),
    ("mumble", "what files are in my downloads", "mumble the whole thing"),

    ("fast", "open Spotify play the music", "run it together with no pauses, fast"),
    ("fast", "what's on my calendar today", "as fast as you can say it"),

    ("distance", "open Spotify", "from across the room, normal volume"),
    ("distance", "what's playing", "from across the room"),

    ("noise", "open notes", "with music or a video playing out loud"),
    ("noise", "pause", "with background noise"),
    ("noise", "what's in my clipboard", "with background noise"),

    ("trailing", "pause", "say it, then hold the key through 3s of silence"),
    ("trailing", "open notes", "say it, then hold through silence"),

    ("nonspeech", "", "say nothing at all - just hold and release"),
    ("nonspeech", "", "cough, or clear your throat"),
    ("nonspeech", "", "tap the desk a few times"),
]

# Clean positives, weighted toward SHORT commands on purpose. avg_logprob is a
# mean over tokens, so a long command carries predictable filler that pulls the
# average up while "pause" has nothing to average. A threshold fitted mostly on
# long commands rejects short ones for being short, which is exactly what the
# first live run did to "open notes".
CLEAN = [
    ("clean", "pause", "normal voice, normal pace"),
    ("clean", "open notes", "normal voice"),
    ("clean", "next song", "normal voice"),
    ("clean", "open Chrome", "normal voice"),
    ("clean", "pause", "again"),
    ("clean", "open notes", "again"),
    ("clean", "next song", "again"),
    ("clean", "open Chrome", "again"),
    ("clean", "play the music", "normal voice"),
    ("clean", "open Spotify", "normal voice"),
    ("clean", "what's playing", "normal voice"),
    ("clean", "skip this track", "normal voice"),
    ("clean", "stop the music", "normal voice"),
    ("clean", "what's on my calendar", "normal voice"),
    ("clean", "what's in my clipboard", "normal voice"),
    ("clean", "what files are in my downloads", "normal voice"),
]


def existing():
    if not os.path.exists(LABELS):
        return set()
    with open(LABELS) as f:
        return {r["file"] for r in csv.DictReader(f)}


def migrate():
    """Add the category column to a labels.csv written before this script."""
    if not os.path.exists(LABELS):
        return
    with open(LABELS) as f:
        rows = list(csv.DictReader(f))
    if not rows or "category" in rows[0]:
        return
    for r in rows:
        r["category"] = "clean"
    with open(LABELS, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)
    print(f"  added a 'category' column to {LABELS} ({len(rows)} existing clips"
          f" marked 'clean')")


def record_one():
    """Enter to start, Enter to stop. Returns the audio, or None if nothing came."""
    q = queue.Queue()
    input("    [Enter] to start recording ")
    with sd.InputStream(samplerate=RATE, channels=1, dtype="float32",
                        blocksize=512, callback=lambda d, *_: q.put(d.copy())):
        input("    recording... [Enter] to stop ")
    frames = []
    while not q.empty():
        frames.append(q.get())
    if not frames:
        return None
    return np.concatenate(frames).flatten()


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("-")]
    clean_mode = "--clean" in sys.argv
    script = CLEAN if clean_mode else [s for s in SCRIPT if not args or s[0] in args]
    day = datetime.now().strftime("%Y%m%d")

    if "--list" in sys.argv:
        for cat, say, how in script:
            print(f"  {cat:11} {say or '(silence)':38} {how}")
        print(f"\n{len(script)} clips in the script")
        return

    if not script:
        sys.exit(f"no category matched {args}. "
                 f"available: {sorted({s[0] for s in SCRIPT})}")

    os.makedirs(OUT, exist_ok=True)
    migrate()
    have = existing()
    print(f"\n{len(script)} clips to record. Ctrl+C or 'q' to stop - progress is"
          f" saved after each one.\n")

    new_file = not os.path.exists(LABELS)
    kept = 0
    with open(LABELS, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        if new_file:
            w.writeheader()

        for i, (cat, say, how) in enumerate(script, 1):
            path = os.path.join(OUT, f"{cat}-{day}-{i:02d}.wav" if clean_mode
                                else f"adv-{cat}-{i:02d}.wav")
            if path in have:
                print(f"[{i}/{len(script)}] {cat}: already recorded, skipping")
                continue

            print(f"[{i}/{len(script)}] {cat}")
            print(f"    say:  {say!r}" if say else "    say:  nothing")
            print(f"    how:  {how}")

            while True:
                audio = record_one()
                if audio is None or len(audio) < RATE * 0.15:
                    print("    nothing recorded - again")
                    continue
                sf.write(path, audio, RATE)
                subprocess.run(["afplay", path])
                ans = input(f"    {len(audio) / RATE:.1f}s  "
                            f"[Enter] keep · r redo · s skip · q quit > ").strip().lower()
                if ans == "r":
                    continue
                break

            if ans == "q":
                print("\nstopped.")
                break
            if ans == "s":
                print("    skipped")
                continue

            w.writerow({"file": path, "truth": say, "category": cat})
            f.flush()
            kept += 1
            print(f"    saved {path}\n")

    print(f"\nkept {kept} clip(s). Next:  python evals/calibrate.py")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nstopped - what you recorded is saved.")
