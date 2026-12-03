"""Tests for the approval gate. No audio, no models, no files harmed.

The claim being tested is narrow and worth stating: every path out of a
proposed destructive action except one explicit, clearly-heard confirmation
leaves the files where they are. A guard that is right most of the time is not
a guard, so each way of being wrong gets its own case.

Run: python tests/test_approval.py
"""

import os
import sys

# Run from anywhere: resolve the repo root, make conduit/gate importable, and
# work from the root so labels.csv, evalset/, gate.json and recordings/ resolve.
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)
import sys
import types

# Stub everything that touches hardware or the network, before importing conduit.
_sd = types.ModuleType("sounddevice")


class _Stream:
    def __init__(self, **kw):
        pass

    def start(self):
        pass

    def stop(self):
        pass


_sd.InputStream = _Stream
_sd.play = _sd.stop = _sd.wait = lambda *a, **k: None

_sf = types.ModuleType("soundfile")
_sf.write = lambda *a, **k: None
_sf.read = lambda *a, **k: (None, 16000)

_mw = types.ModuleType("mlx_whisper")
_mw.transcribe = lambda *a, **k: {"text": "", "segments": []}

_oa = types.ModuleType("openai")
_oa.OpenAI = lambda **k: types.SimpleNamespace(
    chat=types.SimpleNamespace(completions=types.SimpleNamespace(
        create=lambda **kw: None)))

_pk = types.ModuleType("pynput.keyboard")
_pk.Key = types.SimpleNamespace(alt_r="alt_r")
_pk.Listener = lambda **kw: types.SimpleNamespace(start=lambda: None, stop=lambda: None)
_pn = types.ModuleType("pynput")
_pn.keyboard = _pk

for name, mod in [("sounddevice", _sd), ("soundfile", _sf), ("mlx_whisper", _mw),
                  ("openai", _oa), ("pynput", _pn), ("pynput.keyboard", _pk)]:
    sys.modules.setdefault(name, mod)

import conduit
import gate

FAILS = []
SAID = []        # what the agent said, per turn
TRASHED = []     # every path that actually reached the Trash


def check(cond, msg):
    print(("  ok   " if cond else "  FAIL ") + msg)
    if not cond:
        FAILS.append(msg)


def fake_finish(user_text, t0, asr_ms, llm_ms, tool_ms, reply, path, conf=None):
    SAID.append({"reply": reply, "path": path, "conf": conf})
    return path


conduit.finish = fake_finish
conduit.to_trash = lambda paths: (TRASHED.extend(paths), (0, ""))[1]
gate.GATE = {"thresholds": {"safe": 0.50, "destructive": 0.80}, "threshold": 0.80}

FILES = [f"/Users/x/Downloads/Screenshot {i}.png" for i in range(1, 13)]
conduit.matching = lambda folder, kind: list(FILES) if kind == "screenshots" else []

ARGS = {"folder": "Downloads", "kind": "screenshots"}


def reset(conf=0.95):
    SAID.clear()
    TRASHED.clear()
    conduit.PENDING = None
    gate.confidence = lambda sig: conf


def offer(conf=0.95):
    """Get to the point where a destructive call is waiting on a yes."""
    reset(conf)
    conduit.propose("trash_files", dict(ARGS), "trash the screenshots", 0.0, 0, [], [], conf)


def answer(text, conf=0.95):
    gate.confidence = lambda sig: conf
    conduit.resolve_pending(text, {}, 0.0, 0)


print("\nrisk tiers")
check(conduit.risk_of("open_app") == "safe", "a listed tool is safe")
check(conduit.risk_of("list_files") == "safe", "reading a folder is safe")
check(conduit.risk_of("trash_files") == "destructive", "trashing files is destructive")
check(conduit.risk_of("send_all_my_money") == "destructive",
      "an UNLISTED tool is destructive, so a tool added later cannot become safe "
      "by being forgotten")

print("\nproposing")
offer()
check(not TRASHED, "proposing trashes nothing")
check(conduit.PENDING is not None, "a proposal is left waiting")
check("12" in SAID[-1]["reply"], "it says how many files (" + SAID[-1]["reply"] + ")")
check("Screenshot 1.png" in SAID[-1]["reply"], "and names one of them")
check(SAID[-1]["reply"].endswith("Say confirm."), "and says how to confirm")
check(SAID[-1]["path"] == "proposed", "logged as proposed")

reset()
conduit.propose("trash_files", {"folder": "Downloads", "kind": "pdfs"},
                "trash the pdfs", 0.0, 0, [], [], 0.95)
check(conduit.PENDING is None, "nothing matching means nothing to confirm")
check(not TRASHED, "and nothing trashed")

print("\nthe original command has to be heard well")
reset(conf=0.60)
conduit.propose("trash_files", dict(ARGS), "trash the screenshots", 0.0, 0, [], [], 0.60)
check(conduit.PENDING is None, "0.60 is under the destructive bar, so no proposal")
check(SAID[-1]["path"] == "refused_destructive", "logged as refused")
check(not TRASHED, "nothing trashed")

reset(conf=None)
conduit.propose("trash_files", dict(ARGS), "trash the screenshots", 0.0, 0, [], [], None)
check(conduit.PENDING is None, "no confidence at all is treated as not enough")

print("\nconfirming")
offer()
answer("confirm")
check(TRASHED == FILES, "an explicit confirm runs it, on all 12 files")
check(SAID[-1]["path"] == "confirmed", "logged as confirmed")
check(conduit.PENDING is None, "and the proposal is spent")

for word in ["confirmed", "go ahead", "do it"]:
    offer()
    answer(word)
    check(len(TRASHED) == 12, f"'{word}' also confirms")

offer()
answer("Confirm.")
check(len(TRASHED) == 12, "punctuation and case don't matter")

print("\nevery other answer leaves the files alone")
for word in ["cancel", "no", "stop", "never mind", "forget it"]:
    offer()
    answer(word)
    check(not TRASHED, f"'{word}' cancels")
    check(conduit.PENDING is None, f"'{word}' clears the proposal")

for word in ["open notes", "yes", "sure", "ok", "what", "confirm the booking", ""]:
    offer()
    answer(word)
    check(not TRASHED, f"'{word}' is not a confirmation, so nothing runs")
    check(conduit.PENDING is None, f"'{word}' clears the proposal")

print("\nthe confirmation itself has to be heard")
offer()
answer("confirm", conf=0.40)
check(not TRASHED, "a confirmation heard at 0.40 is not acted on")
check(SAID[-1]["path"] == "cancelled", "and it cancels rather than waiting")

print("\ntime")
offer()
conduit.PENDING.at -= conduit.CONFIRM_TTL + 1
answer("confirm")
check(not TRASHED, "an expired proposal is not confirmable")
check(SAID[-1]["path"] == "expired", "logged as expired")

print("\nsingle use")
offer()
answer("confirm")
first = len(TRASHED)
answer_failed = False
try:
    answer("confirm")
except AttributeError:
    answer_failed = True      # PENDING is None: there is nothing to confirm twice
check(conduit.PENDING is None and (answer_failed or len(TRASHED) == first),
      "one confirm cannot run the same action twice")

print("\nwhat runs is what was described")
offer()
conduit.PENDING.args["kind"] = "screenshots"
stored = dict(conduit.PENDING.args)
answer("confirm")
check(TRASHED == FILES, "execution uses the arguments that were read back, not the "
      "confirming turn's text")
check(stored == ARGS, "and those arguments are the ones that were proposed")

print("\nfailure still clears the proposal")
offer()
conduit.to_trash = lambda paths: (1, "Finder refused")
answer("confirm")
check(conduit.PENDING is None, "a failed execution does not leave a proposal armed")
check(SAID[-1]["path"] == "failed", "logged as failed")
conduit.to_trash = lambda paths: (TRASHED.extend(paths), (0, ""))[1]

print()
if FAILS:
    print(f"{len(FAILS)} FAILED:")
    for m in FAILS:
        print("  -", m)
    sys.exit(1)
print("all passed")
