"""Fit the confidence gate on labelled clips and report what it is worth.

Run:  python evals/calibrate.py                    fit, report, write gate.json
      python evals/calibrate.py --dry              report only, write nothing
      python evals/calibrate.py --fresh            ignore the cache, re-transcribe
      python evals/calibrate.py --features a,b     fit on exactly these signals
      python evals/calibrate.py --sweep            compare feature sets, write nothing

What counts as a positive: Whisper's output matches what was actually said,
after the same normalisation asr_eval.py uses. Everything else is a negative.
So the labels come free from labels.csv - no second labelling pass.

The clips are split in two before any fitting happens. gate.reject() is a set
of deterministic rules for output that cannot be real speech, and clips it
catches are scored as rules, not as probabilities - a model fitted on forty
clips should not be asked to rediscover that silence is silence. Only what
survives the rules goes to the logistic fit.

Two things this script refuses to do:

  It will not write a gate with fewer than MIN_NEGATIVES mishearings among the
  clips the rules let through. Below that, any threshold is a story about
  three clips.

  It will not report accuracy from the clips it fitted on. With n this small a
  single held-out split is too noisy to mean anything, so every number comes
  from leave-one-out: each clip scored by a model refitted without it. The
  shipped weights are then fitted on everything, because that is the best
  estimate of the weights - but the numbers you judge it by are the
  leave-one-out ones.
"""

import os
import sys

# Run from anywhere: resolve the repo root, make the conduit package importable, and
# work from the root so labels.csv, evalset/, gate.json and recordings/ resolve.
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)

import csv
import hashlib
import json
import math
import os
import re
import statistics
import sys
import time
from datetime import datetime

import numpy as np

from conduit import gate
from conduit.config import ASR_MODEL, ASR_PROMPT

# avg_logprob depends on what the decoder was primed with, so a gate fitted
# under one prompt does not describe another. Both the cache and gate.json
# carry this, and the agent refuses a gate whose prompt no longer matches.
PROMPT_ID = hashlib.sha1(ASR_PROMPT.encode()).hexdigest()[:12]

LABELS = "labels.csv"
CACHE = "signals.json"
MIN_NEGATIVES = 8          # below this, calibration is self-deception
# One false-accept budget per risk tier. These are product decisions, written
# down as numbers rather than argued each time. A mishearing that opens the
# wrong app costs a keypress, so half of them getting through is acceptable and
# the gain is that correct commands almost never get refused. A mishearing that
# trashes files is not recoverable, so the budget is tight and the action is
# read back before it runs.
BUDGETS = {"safe": 0.50, "destructive": 0.10}
MAX_FALSE_ACCEPT = BUDGETS["destructive"]   # what the headline numbers report
VALIDATION = "leave-one-out"

DRY = "--dry" in sys.argv
FRESH = "--fresh" in sys.argv
SWEEP = "--sweep" in sys.argv

# Candidate feature sets for --sweep. Ordered simplest first on purpose: the
# right choice is the simplest set that is within noise of the best, not the
# maximum. Picking the winner of six variants on one set of 41 clips is itself
# a selection step, and the winner's number is optimistic by however many
# variants were tried.
CANDIDATES = [
    ("avg_logprob",),
    ("avg_logprob", "n_tokens"),
    ("avg_logprob", "duration"),
    ("avg_logprob", "no_speech_prob"),
    ("avg_logprob", "compression_ratio"),
    ("avg_logprob", "n_tokens", "no_speech_prob"),
    ("avg_logprob", "no_speech_prob", "chars_per_sec", "rms_db"),
    gate.ALL_FEATURES,
]


def chosen_features():
    for i, a in enumerate(sys.argv):
        if a == "--features" and i + 1 < len(sys.argv):
            feats = tuple(f.strip() for f in sys.argv[i + 1].split(",") if f.strip())
            bad = [f for f in feats if f not in gate.ALL_FEATURES]
            if bad:
                sys.exit(f"unknown signal(s) {bad}. available: {list(gate.ALL_FEATURES)}")
            return feats
    return gate.ACTIVE


FEATURES = chosen_features()


def norm(s):   # same rule as asr_eval.py, so "correct" means the same thing in both
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s]", "", s.lower().replace("'", ""))).strip()


# ---------------------------------------------------------------- collect signals

def collect():
    """[(file, category, truth, signals, y)] for every labelled clip on disk."""
    with open(LABELS) as f:
        rows = list(csv.DictReader(f))
    cached = {}
    if not FRESH and os.path.exists(CACHE):
        try:
            with open(CACHE) as f:
                c = json.load(f)
            if (c.get("asr_model") == ASR_MODEL
                    and c.get("sig_version") == gate.SIG_VERSION
                    and c.get("prompt_id") == PROMPT_ID):
                cached = c.get("clips", {})
        except (OSError, ValueError):
            pass

    out, fresh = [], 0
    for r in rows:
        path = r["file"]
        if not os.path.exists(path):
            print(f"  missing, skipped: {path}")
            continue
        key = f"{path}:{os.path.getmtime(path):.0f}"
        if key not in cached:
            import mlx_whisper
            import soundfile as sf

            audio, rate = sf.read(path, dtype="float32")
            res = mlx_whisper.transcribe(path, path_or_hf_repo=ASR_MODEL,
                                         language="en", initial_prompt=ASR_PROMPT, temperature=0.0)
            cached[key] = gate.signals(res, np.asarray(audio), rate)
            fresh += 1
        sig = cached[key]
        y = 1 if norm(sig["text"]) == norm(r["truth"]) else 0
        out.append((path, r.get("category", "clean"), r["truth"], sig, y))

    with open(CACHE, "w") as f:
        json.dump({"asr_model": ASR_MODEL, "sig_version": gate.SIG_VERSION,
                   "prompt_id": PROMPT_ID, "clips": cached}, f)
    if fresh:
        print(f"  transcribed {fresh} new clip(s), {len(out) - fresh} from cache")
    return out


# ---------------------------------------------------------------- the model

def fit(X, y, l2=1.0, iters=3000, lr=0.15):
    """Logistic regression by gradient descent. Returns (w, b, mean, std).

    Hand-rolled rather than sklearn, so the project keeps its no-extra-deps
    property and the thing doing the deciding stays readable.
    """
    X = np.asarray(X, dtype="float64")
    y = np.asarray(y, dtype="float64")
    mean, std = X.mean(axis=0), X.std(axis=0)
    std[std == 0] = 1.0
    Z = (X - mean) / std

    w, b, n = np.zeros(Z.shape[1]), 0.0, len(y)
    for _ in range(iters):
        p = 1.0 / (1.0 + np.exp(-np.clip(Z @ w + b, -30, 30)))
        err = p - y
        w -= lr * ((Z.T @ err) / n + l2 * w / n)
        b -= lr * err.mean()
    return w, b, mean, std


def predict(vec, w, b, mean, std):
    z = b + float(np.dot(w, (np.asarray(vec, dtype="float64") - mean) / std))
    return 1.0 / (1.0 + math.exp(-max(min(z, 30.0), -30.0)))


def auc(scores, labels):
    """Mann-Whitney AUC. 0.5 is a coin flip; below 0.5 means the sign is backwards."""
    pos = [s for s, y in zip(scores, labels, strict=True) if y == 1]
    neg = [s for s, y in zip(scores, labels, strict=True) if y == 0]
    if not pos or not neg:
        return float("nan")
    return sum((p > n) + 0.5 * (p == n) for p in pos for n in neg) / (len(pos) * len(neg))


def rates(scores, labels, t):
    """(false_accept, false_reject, n_neg, n_pos) at threshold t."""
    neg = [s for s, y in zip(scores, labels, strict=True) if y == 0]
    pos = [s for s, y in zip(scores, labels, strict=True) if y == 1]
    fa = sum(s >= t for s in neg) / len(neg) if neg else float("nan")
    fr = sum(s < t for s in pos) / len(pos) if pos else float("nan")
    return fa, fr, len(neg), len(pos)


def wilson(k, n, z=1.96):
    """95% interval for k successes in n. Keeps small-sample rates honest."""
    if not n:
        return "n/a"
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z / d * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5)
    return f"{max(c - h, 0):.0%}-{min(c + h, 1):.0%}"


def reliability(scores, labels, bins=5):
    rows = []
    for i in range(bins):
        lo, hi = i / bins, (i + 1) / bins
        inb = [(s, y) for s, y in zip(scores, labels, strict=True)
               if lo <= s < hi or (i == bins - 1 and s == 1.0)]
        if inb:
            rows.append((lo, hi, len(inb),
                         statistics.mean(s for s, _ in inb),
                         statistics.mean(y for _, y in inb)))
    return rows


def brier(scores, labels):
    return statistics.mean((s - y) ** 2 for s, y in zip(scores, labels, strict=True))


def loo_scores(X, y):
    """Leave-one-out predictions: every clip scored by a model that never saw it."""
    out = []
    for i in range(len(X)):
        Xi, yi = X[:i] + X[i + 1:], y[:i] + y[i + 1:]
        if len(set(yi)) < 2:
            out.append(float(statistics.mean(yi)))
            continue
        out.append(predict(X[i], *fit(Xi, yi)))
    return out


def pick_threshold(scores, y, budget=None):
    """Lowest threshold whose false-accept fits the budget, or None."""
    cap = MAX_FALSE_ACCEPT if budget is None else budget
    for t in [i / 20 for i in range(1, 20)]:
        fa, _, _, _ = rates(scores, y, t)
        if fa <= cap:
            return t
    return None


# ---------------------------------------------------------------- main

def main():
    t0 = time.perf_counter()
    print(f"gate calibration  ·  asr={ASR_MODEL}  ·  {datetime.now():%Y-%m-%d %H:%M}")
    print("collecting signals")
    data = collect()
    if not data:
        sys.exit("no labelled clips found - run collect.py first")

    print(f"\n{len(data)} clips, by category")
    cats = {}
    for _, cat, _, _, y in data:
        a, b = cats.get(cat, (0, 0))
        cats[cat] = (a + y, b + 1)
    for c, (a, b) in sorted(cats.items()):
        print(f"  {c:11} {a}/{b} transcribed correctly")

    # ---- layer 1: the deterministic rules, scored on their own
    ruled = [d for d in data if gate.reject(d[3])]
    gated = [d for d in data if not gate.reject(d[3])]

    print(f"\nlayer 1, rules: {len(ruled)} of {len(data)} clips dropped before"
          f" any model runs")
    # truth "" means the clip was deliberate non-speech. Whisper returning
    # nothing for it scores as y=1, but dropping it is exactly right, not a
    # cost. Only a REAL command caught by a rule is a bug worth warning about.
    wrongly = [d for d in ruled if d[4] == 1 and d[2].strip()]
    for _path, cat, truth, sig, _y in ruled:
        print(f"  {cat:11} {gate.reject(sig):34} said {truth[:24]!r:26}"
              f" heard {sig['text'][:24]!r}")
    if not ruled:
        print("  nothing to drop, so nothing to report. These rules earn their keep on")
        print("  the nonspeech and trailing clips, which are not recorded yet.")
    elif wrongly:
        print(f"  WARNING: {len(wrongly)} real command(s) caught by a rule."
              f" A rule is too aggressive.")
    else:
        print("  no real command was caught by a rule, so they cost nothing")

    # ---- layer 2: the probabilistic gate, on what survived
    y = [d[4] for d in gated]
    n_pos, n_neg = sum(y), len(y) - sum(y)
    print(f"\nlayer 2, gate: {len(gated)} clips reach the model - "
          f"{n_pos} correct, {n_neg} misheard ({n_neg / max(len(y), 1):.0%})")

    # The guard that was missing. If the two classes come from different
    # sittings, part of what the model separates is the recording session, not
    # the transcript - and that version of the number looks fine and does not
    # transfer to live turns.
    sessions = {}
    for path, _, _, _, yy in gated:
        day = datetime.fromtimestamp(os.path.getmtime(path)).strftime("%Y-%m-%d")
        a, b = sessions.get(day, (0, 0))
        sessions[day] = (a + yy, b + (1 - yy))
    print("\nclass balance by recording date")
    for day, (p, nn_) in sorted(sessions.items()):
        print(f"  {day}   {p:3} heard right, {nn_:3} misheard")
    mixed = [d for d, (p, nn_) in sessions.items() if p and nn_]
    if len(sessions) > 1 and not mixed:
        print("  WARNING: no single session contains both classes. Part of what the")
        print("  model separates is the recording session, not the transcript. Record")
        print("  clean positives in the same sitting:  python evals/collect.py --clean")
    elif len(sessions) > 1:
        share = sum(sum(sessions[d]) for d in mixed) / len(gated)
        print(f"  {len(mixed)} of {len(sessions)} session(s) carry both classes,"
              f" {share:.0%} of clips. Good.")

    print("\nsingle-feature AUC (what each signal knows on its own)")
    for f in gate.ALL_FEATURES:
        a = auc([d[3][f] for d in gated], y)
        mark = "  <- fitting on this" if f in FEATURES else ""
        print(f"  {f:20} {a:.3f}{mark}" if a == a else f"  {f:20}   n/a{mark}")
    print("  (below 0.5 means the feature predicts the opposite of what you would"
          " guess;\n   the fit works out the sign itself, this is only to show where"
          " signal lives)")

    if n_neg < MIN_NEGATIVES:
        print(f"\nSTOPPING. {n_neg} mishearings reach the model. Need {MIN_NEGATIVES}.")
        print("A threshold fitted on this would be a story about a handful of clips,")
        print("and shipping it turns a guess into something that looks like a"
              " measurement.")
        print("\nRun  python evals/collect.py  for more adversarial clips, then come back.")
        print("No gate.json written - the agent keeps acting on every transcript that")
        print("passes the rules, which is honest about what has been established.")
        return

    # ---- --sweep: compare feature sets before committing to one
    if SWEEP:
        print(f"\nfeature-set sweep ({VALIDATION}, {len(gated)} clips,"
              f" {n_neg} misheard)")
        print("  n  features                                     AUC   Brier   thr"
              "    FA      FR")
        best = None
        for feats in CANDIDATES:
            X = [[d[3][f] for f in feats] for d in gated]
            s = loo_scores(X, y)
            a, br = auc(s, y), brier(s, y)
            t = pick_threshold(s, y)
            if t is None:
                print(f"  {len(feats)}  {','.join(feats)[:42]:42} {a:.3f} {br:.4f}"
                      f"    -   over budget")
                continue
            fa, fr, nn, pp = rates(s, y, t)
            print(f"  {len(feats)}  {','.join(feats)[:42]:42} {a:.3f} {br:.4f}"
                  f"  {t:.2f}  {fa:5.1%}  {fr:5.1%}")
            if best is None or br < best[1]:
                best = (feats, br)
        print(f"\n  base-rate Brier for comparison: "
              f"{brier([statistics.mean(y)] * len(y), y):.4f}")
        print("  Lowest Brier here is NOT automatically the right answer. Six"
              " variants were\n  tried on one set of 41 clips, so the winner's"
              " number is optimistic by\n  however many were tried. Prefer the"
              " simplest set within noise of the best,\n  then re-run without"
              " --sweep using --features to fit and ship it.")
        print(f"\ntook {time.perf_counter() - t0:.1f}s")
        return

    X = [[d[3][f] for f in FEATURES] for d in gated]

    print(f"\n{VALIDATION} ({len(gated)} refits, {len(FEATURES)} feature(s):"
          f" {', '.join(FEATURES)})")
    loo = loo_scores(X, y)

    base = statistics.mean(y)
    b_model, b_base = brier(loo, y), brier([base] * len(y), y)
    print(f"  AUC                {auc(loo, y):.3f}")
    print(f"  Brier              {b_model:.4f}")
    print(f"  Brier, base rate   {b_base:.4f}   (predicting {base:.2f} every time)")
    if b_model >= b_base:
        print("  the model does not beat the base rate. Do not ship this gate -")
        print("  the signals are not carrying information about this failure mode.")

    print("\nreliability: when it says X, how often is it right?")
    print("  bin          n   said    was")
    for lo, hi, n, said, was in reliability(loo, y):
        print(f"  {lo:.1f}-{hi:.1f}  {n:4}   {said:.2f}   {was:.2f}")

    print(f"\nthreshold sweep ({VALIDATION})")
    print("  thr    false-accept    false-reject")
    print("         acts on junk    asks for nothing")
    choice = pick_threshold(loo, y)
    for t in [i / 20 for i in range(1, 20)]:
        fa, fr, _, _ = rates(loo, y, t)
        star = "   <- chosen" if choice is not None and abs(t - choice) < 1e-9 else ""
        print(f"  {t:.2f}   {fa:6.1%}          {fr:6.1%}{star}")

    if choice is None:
        print(f"\nSTOPPING. No threshold holds false-accept at or below"
              f" {MAX_FALSE_ACCEPT:.0%}.")
        print("These signals do not separate mishearings well enough to gate on.")
        print("Try --sweep to compare feature sets, use a stronger ASR model, or")
        print("raise MAX_FALSE_ACCEPT - but raise it on purpose, not to make this")
        print("message go away.")
        print("\nNo gate.json written.")
        return

    fa, fr, nn, pp = rates(loo, y, choice)
    k_fa, k_fr = round(fa * nn), round(fr * pp)
    print(f"\noperating point {choice:.2f} - the lowest threshold holding"
          f" false-accept at or")
    print(f"below {MAX_FALSE_ACCEPT:.0%}:")
    print(f"  acts on {k_fa}/{nn} mishearings       {fa:5.0%}   95% CI {wilson(k_fa, nn)}")
    print(f"  asks again on {k_fr}/{pp} it heard right  {fr:5.0%}   95% CI {wilson(k_fr, pp)}")
    print("  Those intervals are wide because n is small. The point estimates are")
    print("  encouraging. They are not yet precise, and quoting them without the")
    print("  interval would be the same mistake as the 2-negative AUC.")

    print(f"\nwhere it fails, by category (threshold {choice:.2f})")
    print("  category     rules  acted on junk  asked for nothing")
    per_cat = {}
    for cat in sorted(cats):
        rul = sum(1 for d in ruled if d[1] == cat)
        idx = [i for i, d in enumerate(gated) if d[1] == cat]
        jn = sum(1 for i in idx if y[i] == 0)
        ja = sum(1 for i in idx if y[i] == 0 and loo[i] >= choice)
        ap = sum(1 for i in idx if y[i] == 1)
        aa = sum(1 for i in idx if y[i] == 1 and loo[i] < choice)
        per_cat[cat] = {"rules": rul, "false_accept": [ja, jn], "false_reject": [aa, ap]}
        print(f"  {cat:11} {rul:5}  {f'{ja}/{jn}':<14} {f'{aa}/{ap}'}")
    print("  rules = dropped before the model ran. The middle column is what still")
    print("  gets through. The right column is what it costs you when it is wrong.")

    print("\nthresholds by risk tier (each from its own false-accept budget)")
    tiers = {}
    for risk, budget in BUDGETS.items():
        t = pick_threshold(loo, y, budget)
        if t is None:
            print(f"  {risk:12} no threshold meets a {budget:.0%} budget")
            continue
        tfa, tfr, tnn, tpp = rates(loo, y, t)
        tiers[risk] = t
        print(f"  {risk:12} {t:.2f}   budget {budget:>4.0%}   "
              f"acts on junk {round(tfa * tnn)}/{tnn} ({tfa:.0%})   "
              f"asks for nothing {round(tfr * tpp)}/{tpp} ({tfr:.0%})")
    print("  A safe action that goes through on a mishearing costs one keypress.")
    print("  A destructive one is also read back out loud before it runs.")

    w, b, mean, std = fit(X, y)
    print("\nweights (standardised, so comparable to each other)")
    for f, wi in zip(FEATURES, w, strict=True):
        print(f"  {f:20} {wi:+.3f}")
    print(f"  {'bias':20} {b:+.3f}")

    out = {"features": list(FEATURES),
           "mean": [float(x) for x in mean], "std": [float(x) for x in std],
           "w": [float(x) for x in w], "b": float(b), "threshold": choice,
           "thresholds": tiers, "budgets": BUDGETS,
           "asr_model": ASR_MODEL, "asr_prompt": ASR_PROMPT,
           "prompt_id": PROMPT_ID,
           "created": datetime.now().isoformat(timespec="seconds"),
           "rules_layer": {"dropped": len(ruled),
                           "real_commands_dropped": len(wrongly)},
           "fitted_on": {"clips": len(gated), "correct": n_pos, "misheard": n_neg,
                         "by_category": {c: list(v) for c, v in sorted(cats.items())}},
           "validation": {"method": VALIDATION,
                          "auc": round(auc(loo, y), 4),
                          "brier": round(b_model, 4),
                          "brier_base_rate": round(b_base, 4),
                          "false_accept": round(fa, 4),
                          "false_accept_n": [k_fa, nn],
                          "false_accept_ci95": wilson(k_fa, nn),
                          "false_reject": round(fr, 4),
                          "false_reject_n": [k_fr, pp],
                          "false_reject_ci95": wilson(k_fr, pp),
                          "max_false_accept_budget": MAX_FALSE_ACCEPT,
                          "per_category": per_cat}}

    if DRY:
        print("\n--dry: nothing written")
    else:
        with open(gate.GATE_FILE, "w") as f:
            json.dump(out, f, indent=2)
        print(f"\nwrote {gate.GATE_FILE}. python -m conduit picks it up on next start.")
    print(f"took {time.perf_counter() - t0:.1f}s")


if __name__ == "__main__":
    main()
