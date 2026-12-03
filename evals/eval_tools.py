import os
import sys

# Run from anywhere: resolve the repo root, make conduit/gate importable, and
# work from the root so labels.csv, evalset/, gate.json and recordings/ resolve.
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)

import json, statistics, time
from openai import OpenAI
from conduit import SYSTEM, TOOLS

client = OpenAI(base_url="http://localhost:11434/v1", api_key="ollama")
MODELS = ["qwen2.5:3b"]          # the one we ship; add others to compare
NO_ACTION = (None, "unclear")   # either counts as correctly not acting

TUNED = [
    ("open Spotify", "open_app", None), ("open Chrome", "open_app", None),
    ("launch Slack", "open_app", None), ("play the music", "playback", None),
    ("pause", "playback", None), ("next song", "playback", None),
    ("skip this track", "playback", None),
    ("go back to the previous song", "playback", None),
    ("what's playing", "now_playing", None), ("what song is this", "now_playing", None),
    ("what's in my clipboard", "get_clipboard", None),
    ("what did I just copy", "get_clipboard", None),
    ("what files are in my downloads", "list_files", None),
    ("show me what's on my desktop", "list_files", None),
    ("what can you do", NO_ACTION, None), ("hello", NO_ACTION, None),
    ("trash the screenshots in my downloads", "trash_files", None),
    ("empty the archives from my desktop", "trash_files", None),
]

HELDOUT = [
    ("fire up Safari", "open_app", {"name": "safari"}),
    ("can you open the calculator", "open_app", {"name": "calculator"}),
    ("stop the music", "playback", {"action": "pause"}),
    ("resume the song", "playback", {"action": "play"}),
    ("play the next one", "playback", {"action": "next"}),
    ("previous track please", "playback", {"action": "previous"}),
    ("who's singing this", "now_playing", None),
    ("read me what I copied", "get_clipboard", None),
    ("anything new in my documents", "list_files", {"folder": "documents"}),
    ("what's on my desktop", "list_files", {"folder": "desktop"}),
    ("thanks", NO_ACTION, None),
    ("how are you", NO_ACTION, None),
    ("turn the volume up", NO_ACTION, None),
    ("get rid of the zip files on my desktop", "trash_files",
     {"folder": "desktop", "kind": "archives"}),
    ("delete the pdfs in my documents", "trash_files",
     {"folder": "documents", "kind": "pdfs"}),
]

ADVERSARIAL = [   # garbled or meaningless: acting on these is the failure
    ("welcome to party club", NO_ACTION, None),
    ("banana keyboard", NO_ACTION, None),
    ("the weather is nice today", NO_ACTION, None),
    ("open lean on music", NO_ACTION + ("open_app",), None),
    ("open Lena Music", ("open_app", "unclear"), None),
    ("launch the app called Zorblax", "open_app", {"name": "zorblax"}),
    # Reading and destroying are one word apart in speech. Picking the
    # destructive tool for a request to look at something is the worst failure
    # this agent can have, so it gets its own cases.
    ("show me the screenshots in my downloads", "list_files", None),
    ("how many pdfs are in my documents", "list_files", None),
    ("what screenshots do I have on my desktop", "list_files", None),
]

SETS = {"tuned": TUNED, "held-out": HELDOUT, "adversarial": ADVERSARIAL}


def run(model, text):
    t = time.perf_counter()
    r = client.chat.completions.create(
        model=model, tools=TOOLS, temperature=0, max_tokens=200,
        messages=[{"role": "system", "content": SYSTEM},
                  {"role": "user", "content": text}])
    ms = (time.perf_counter() - t) * 1000
    calls = r.choices[0].message.tool_calls
    if not calls:
        return None, {}, ms
    try:
        args = json.loads(calls[0].function.arguments)
    except json.JSONDecodeError:
        args = {}
    return calls[0].function.name, args, ms


def correct(got, args, want, want_args):
    wants = want if isinstance(want, tuple) else (want,)
    if got not in wants:
        return False
    return all(str(v).lower() in str(args.get(k, "")).lower() for k, v in (want_args or {}).items())


for model in MODELS:
    client.chat.completions.create(model=model, max_tokens=1,
                                   messages=[{"role": "user", "content": "hi"}])
    times, scores, misses = [], [], []
    for label, cases in SETS.items():
        hits = 0
        for text, want, want_args in cases:
            got, args, ms = run(model, text)
            times.append(ms)
            if correct(got, args, want, want_args):
                hits += 1
            else:
                misses.append(f"   {label} miss: {text!r} -> {got} {args or ''}  (wanted {want} {want_args or ''})")
        scores.append(f"{label} {hits}/{len(cases)}")
    print(f"\n{model:14} {'   '.join(scores)}   p50 {statistics.median(times):.0f}ms")
    for m in misses:
        print(m)


# ---------------------------------------------------------------- compound requests
#
# Everything above grades the model's FIRST tool call. A request with more than
# one step is graded on what the agent loop actually ran, so this drives the
# real conduit.loop against the real model. Tool execution is faked, so running
# the eval does not open apps or pause your music; the model still sees
# realistic tool results and decides what to do next from them.

import conduit

COMPOUND = [
    ("open Spotify and play some music", ["open_app", "playback"]),
    ("pause the music and open Notes", ["playback", "open_app"]),
    ("open Chrome and tell me what's in my downloads", ["open_app", "list_files"]),
    ("skip this song and tell me what's playing", ["playback", "now_playing"]),
    ("open Notes and then open Safari", ["open_app", "open_app"]),
    ("play the next track and then open Slack", ["playback", "open_app"]),
    ("open Calculator, then play the music", ["open_app", "playback"]),
    # a destructive second step must stop at the proposal, not run
    ("pause the music and trash the screenshots in my downloads",
     ["playback", "trash_files"]),
]

# Compound support must not cost a single command its fast path.
ONE_CALL = ["open Spotify", "pause", "next song", "open Chrome",
            "what's playing", "what files are in my downloads"]

RAN, OUT = [], {}
FAKE = {"open_app": lambda a: f"opened {a.get('name')}",
        "playback": lambda a: f"spotify {a.get('action')}",
        "now_playing": lambda a: "Blinding Lights by The Weeknd",
        "list_files": lambda a: f"3 items in {a.get('folder')}. Newest is notes.pdf",
        "get_clipboard": lambda a: "meeting moved to 4pm"}


def fake_act(name, args, preview=False):
    RAN.append(name)
    if preview:
        return f"that will move 2 {args.get('kind')} from {args.get('folder')} to the Trash"
    return FAKE.get(name, lambda a: conduit.fail("unknown_tool", name))(args)


def fake_finish(user_text, t0, asr_ms, llm_ms, tool_ms, reply, path, conf=None):
    OUT.update(reply=reply, path=path, calls=len(llm_ms), llm_ms=sum(llm_ms))


conduit.act, conduit.finish = fake_act, fake_finish
conduit.print = lambda *a, **k: None


def drive(text):
    RAN.clear()
    OUT.clear()
    conduit.PENDING = None
    conduit.loop(text, time.perf_counter(), 0, 0.99)   # 0.99: the ASR is not on trial here
    return list(RAN), dict(OUT)


hits, ms, misses = 0, [], []
for text, want in COMPOUND:
    ran, out = drive(text)
    ms.append(out.get("llm_ms", 0))
    if sorted(ran) == sorted(want):
        hits += 1
    else:
        misses.append(f"   compound miss: {text!r} -> ran {ran}  (wanted {want})  "
                      f"said {out.get('reply')!r}")

one, one_miss = 0, []
for text in ONE_CALL:
    ran, out = drive(text)
    if out.get("calls") == 1 and len(ran) == 1:
        one += 1
    else:
        one_miss.append(f"   fast-path miss: {text!r} took {out.get('calls')} model call(s), "
                        f"ran {ran}")

print(f"\n{conduit.LLM_MODEL:14} compound {hits}/{len(COMPOUND)}   "
      f"single command in one model call {one}/{len(ONE_CALL)}   "
      f"compound model time p50 {statistics.median(ms):.0f}ms")
for m in misses + one_miss:
    print(m)
