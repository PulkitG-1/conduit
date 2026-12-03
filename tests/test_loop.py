"""Tests for the agent loop, driven by a scripted model. No audio, no Ollama.

Two properties are being protected, and they pull against each other:

  A single command costs exactly one model call. The reply is built from what
  the tool returned instead of asking the model to phrase it, and that is most
  of why an action answers in under a second.

  A request with more than one step runs every step. Before this, the fast
  path returned after the first action, so "open Spotify and play something"
  opened Spotify and silently dropped the rest.

Run: python tests/test_loop.py
"""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)

import json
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
_oa.OpenAI = lambda **k: None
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


def check(cond, msg):
    print(("  ok   " if cond else "  FAIL ") + msg)
    if not cond:
        FAILS.append(msg)


# ---------------------------------------------------------------- the fakes

class Call:
    """Quacks like an OpenAI tool call."""
    _n = 0

    def __init__(self, tool, **args):
        Call._n += 1
        self.id = f"call_{Call._n}"
        self.function = types.SimpleNamespace(name=tool, arguments=json.dumps(args))

    def model_dump(self):
        return {"id": self.id, "type": "function",
                "function": {"name": self.function.name,
                             "arguments": self.function.arguments}}


def says(text):
    return types.SimpleNamespace(content=text, tool_calls=None)


def calls(*cs):
    return types.SimpleNamespace(content="", tool_calls=list(cs))


class Model:
    """Returns scripted responses in order, and counts how often it was asked."""
    def __init__(self, *script):
        self.script, self.asked = list(script), 0
        self.chat = types.SimpleNamespace(completions=types.SimpleNamespace(create=self.create))

    def create(self, **kw):
        self.asked += 1
        if not self.script:
            raise AssertionError("the loop asked the model more times than the script allows")
        return types.SimpleNamespace(choices=[types.SimpleNamespace(message=self.script.pop(0))])


RAN = []      # every tool call that actually executed (previews excluded)
OUT = {}      # what the turn ended with


def fake_act(name, args, preview=False):
    if preview:
        return f"that will move 2 {args['kind']} from {args['folder']} to the Trash"
    RAN.append((name, dict(args)))
    if name == "open_app":
        if args["name"].lower() == "zorblax":
            return conduit.fail("app_not_found", "No application named 'Zorblax' is installed.")
        return f"opened {args['name']}"
    if name == "playback":
        return f"spotify {args['action']}"
    if name == "now_playing":
        return "Blinding Lights by The Weeknd"
    if name == "list_files":
        return f"3 items in {args['folder']}. Newest is notes.pdf"
    if name == "get_clipboard":
        return "meeting moved to 4pm"
    return conduit.fail("unknown_tool", name)


def fake_finish(user_text, t0, asr_ms, llm_ms, tool_ms, reply, path, conf=None):
    OUT.update(reply=reply, path=path, model_calls=len(llm_ms))
    return path


conduit.act = fake_act
conduit.finish = fake_finish
conduit.print = lambda *a, **k: None          # keep the test output readable
gate.GATE = {"thresholds": {"safe": 0.50, "destructive": 0.80}, "threshold": 0.80}


def turn(text, *script, conf=0.95):
    RAN.clear()
    OUT.clear()
    conduit.PENDING = None
    conduit.client = model = Model(*script)
    conduit.loop(text, 0.0, 0, conf)
    return model


# ---------------------------------------------------------------- tests

print("\ncounting steps")
for text, n in [("open Spotify", 1),
                ("open Spotify and play some music", 2),
                ("open Notes and then play music", 2),
                ("pause, then skip", 2),
                ("open Notes and Chrome and Safari", 3),
                ("what's in my clipboard", 1)]:
    check(conduit.expected_steps(text) == n, f"{text!r} -> {n} step(s)")

print("\nsingle commands keep the fast path")
m = turn("open Notes", calls(Call("open_app", name="Notes")))
check(m.asked == 1, "one action, one model call")
check(OUT["reply"] == "Opened Notes." and OUT["path"] == "fast",
      f"reply built from the tool, not the model ({OUT['reply']!r}, {OUT['path']})")

m = turn("what's playing", calls(Call("now_playing")))
check(m.asked == 1 and OUT["path"] == "tool", "a query whose result is a sentence: one call")
check(OUT["reply"] == "Blinding Lights by The Weeknd.", "and the result is what gets spoken")

m = turn("what's in my clipboard", calls(Call("get_clipboard")),
         says("Your clipboard says the meeting moved to 4pm."))
check(m.asked == 2 and OUT["path"] == "model",
      "raw clipboard text still goes back to the model to be phrased: two calls")

print("\ncompound requests run every step")
m = turn("open Spotify and play some music",
         calls(Call("open_app", name="Spotify")),
         calls(Call("playback", action="play")))
check([n for n, _ in RAN] == ["open_app", "playback"], "both steps run, in order")
check(OUT["reply"] == "Opened Spotify. Playing.", f"both are spoken ({OUT['reply']!r})")
check(m.asked == 2 and OUT["path"] == "multi", "one model call per step, no summarising call")

m = turn("open Spotify and play some music",
         calls(Call("open_app", name="Spotify"), Call("playback", action="play")))
check(m.asked == 1 and len(RAN) == 2,
      "when the model asks for both at once, one call covers it")

m = turn("open Notes and Chrome and Safari",
         calls(Call("open_app", name="Notes")),
         calls(Call("open_app", name="Chrome")),
         calls(Call("open_app", name="Safari")))
check(OUT["reply"] == "Opened Notes. Opened Chrome. Opened Safari.", "three steps, three sentences")

m = turn("open Chrome and tell me what's in my downloads",
         calls(Call("open_app", name="Chrome")),
         calls(Call("list_files", folder="Downloads")))
check(OUT["reply"] == "Opened Chrome. 3 items in Downloads. Newest is notes.pdf.",
      "an action and a query mix in one reply")

print("\nnothing is claimed that didn't happen")
m = turn("open Spotify and play some music",
         calls(Call("open_app", name="Spotify")),
         says("Done! Spotify is open and playing your music."))
check(RAN == [("open_app", {"name": "Spotify"})], "the model stopping early runs nothing more")
check(OUT["reply"] == "Opened Spotify.",
      "and only the step that ran is spoken, not the model's claim that it played")

m = turn("open Zorblax and play music",
         calls(Call("open_app", name="Zorblax")),
         calls(Call("open_app", name="Zorblax")))
check(OUT["path"] == "stuck" and "Zorblax" in OUT["reply"],
      "the same failure twice still ends the turn, compound or not")

print("\novercounting costs a call, never a repeat")
m = turn("play some rock and roll",
         calls(Call("playback", action="play")),
         calls(Call("playback", action="play")))
check(RAN == [("playback", {"action": "play"})], "a repeated step is not run twice")
check(OUT["reply"] == "Playing.", f"or said twice ({OUT['reply']!r})")

m = turn("play some rock and roll", calls(Call("playback", action="play")), says(""))
check(OUT["reply"] == "Playing." and m.asked == 2,
      "a joiner that wasn't a second request costs one extra call and nothing else")

print("\na destructive step mid-request still stops for confirmation")
m = turn("pause the music and trash the screenshots in my downloads",
         calls(Call("playback", action="pause")),
         calls(Call("trash_files", folder="Downloads", kind="screenshots")))
check(RAN == [("playback", {"action": "pause"})], "the pause runs, the trash does not")
check(conduit.PENDING is not None and conduit.PENDING.name == "trash_files",
      "the trash is left waiting for a yes")
check(OUT["reply"].startswith("Paused. That will move 2 screenshots")
      and OUT["reply"].endswith("Say confirm."),
      "and the reply says what already happened before asking")

m = turn("pause the music and trash the screenshots in my downloads",
         calls(Call("playback", action="pause")),
         calls(Call("trash_files", folder="Downloads", kind="screenshots")), conf=0.60)
check(conduit.PENDING is None and OUT["path"] == "refused_destructive",
      "heard too poorly for a destructive step: refused, nothing left armed")
check(OUT["reply"].startswith("Paused."), "and the step that did run is still reported")

print("\nthe old single-turn behaviour is unchanged")
m = turn("what's playing", says("Now playing Blinding Lights."))
check(OUT["path"] == "caught_claim", "a claim with no tool behind it is still caught")
m = turn("make me a sandwich", says(""))
check(OUT["reply"] == "Sorry, I can't do that yet." and OUT["path"] == "failed",
      "nothing to do and nothing said: the honest fallback")

print()
if FAILS:
    print(f"{len(FAILS)} FAILED:")
    for f in FAILS:
        print("  -", f)
    sys.exit(1)
print("all passed")
