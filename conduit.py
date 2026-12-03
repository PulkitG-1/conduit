import collections, hashlib, json, os, queue, re, urllib.request, subprocess, threading, time
from datetime import datetime
import numpy as np
import sounddevice as sd, soundfile as sf, mlx_whisper
from openai import OpenAI
from pynput import keyboard

import gate

# recordings/, tts_cache/, the Kokoro model files and turns.jsonl all live next
# to this file. Run from anywhere.
os.chdir(os.path.dirname(os.path.abspath(__file__)))

ASR_MODEL = "mlx-community/whisper-small-mlx"
# The prompt is part of the calibration. avg_logprob depends on what the decoder
# was primed with, so gate.json records this exact string and the agent refuses a
# gate fitted under a different one. Change it, then rerun evals/calibrate.py.
ASR_PROMPT = ("Voice commands for a Mac: open Spotify, open Notes, play the music, "
              "pause, next song, what's playing, what's on my calendar, "
              "what's in my clipboard, what files are in my downloads, open Chrome, "
              "trash the screenshots in my downloads, confirm, cancel.")
LLM_MODEL = "qwen2.5:3b"
TEMP = 0
RATE = 16000
HOTKEY = keyboard.Key.alt_r      # hold RIGHT Option to talk
MIN_SECONDS = 0.3                # ignore accidental taps
os.makedirs("recordings", exist_ok=True)
os.makedirs("tts_cache", exist_ok=True)
TTS_MODEL, TTS_VOICES, VOICE = "kokoro-v1.0.onnx", "voices-v1.0.bin", "af_heart"
kokoro = None

client = OpenAI(base_url="http://localhost:11434/v1", api_key="ollama")

SYSTEM = ("You control a Mac. Call a tool for any action the user asks for. "
          "Reply in one short sentence. State only what the tool returned.")

TOOLS = [
    {"type": "function", "function": {
        "name": "open_app",
        "description": "Open or launch an application window.",
        "parameters": {"type": "object",
                       "properties": {"name": {"type": "string"}},
                       "required": ["name"]}}},
    {"type": "function", "function": {
        "name": "playback",
        "description": "Play, pause, skip or go back a song.",
        "parameters": {"type": "object",
                       "properties": {"action": {"type": "string",
                                      "enum": ["play", "pause", "next", "previous"]}},
                       "required": ["action"]}}},
    {"type": "function", "function": {
        "name": "now_playing",
        "description": "Name of the track currently playing.",
        "parameters": {"type": "object", "properties": {}}}},
    {"type": "function", "function": {
        "name": "get_clipboard",
        "description": "Current clipboard contents.",
        "parameters": {"type": "object", "properties": {}}}},
    {"type": "function", "function": {
        "name": "list_files",
        "description": "List files in one of the user's folders.",
        "parameters": {"type": "object",
                       "properties": {"folder": {"type": "string",
                                      "enum": ["Downloads", "Documents", "Desktop", "Home"]}},
                       "required": ["folder"]}}},
    {"type": "function", "function": {
        "name": "trash_files",
        "description": "Move files of one kind from a folder to the Trash.",
        "parameters": {"type": "object",
                       "properties": {
                           "folder": {"type": "string",
                                      "enum": ["Downloads", "Desktop", "Documents"]},
                           "kind": {"type": "string",
                                    "enum": ["screenshots", "images", "archives", "pdfs"]}},
                       "required": ["folder", "kind"]}}},
]

# Everything is destructive unless it is named here. A tool added later has to
# be declared safe on purpose; it does not become safe by being forgotten.
SAFE = {"open_app", "playback", "now_playing", "get_clipboard", "list_files"}


def risk_of(name):
    return "safe" if name in SAFE else "destructive"


KINDS = {
    "screenshots": lambda n: n.lower().startswith(("screenshot", "screen shot")),
    "images": lambda n: n.lower().endswith((".png", ".jpg", ".jpeg", ".gif", ".heic")),
    "archives": lambda n: n.lower().endswith((".zip", ".tar", ".gz", ".dmg")),
    "pdfs": lambda n: n.lower().endswith(".pdf"),
}

NO_OP = "nothing to do: "   # a preview that found no work; never worth confirming


def matching(folder, kind):
    """Files of one kind in one folder, sorted. None if the folder can't be read."""
    path = os.path.expanduser(f"~/{folder}")
    test = KINDS[kind]
    try:
        return sorted(os.path.join(path, e.name) for e in os.scandir(path)
                      if e.is_file() and not e.name.startswith(".") and test(e.name))
    except OSError:
        return None


def to_trash(paths):
    """Finder's delete, which moves to the Trash. Not rm. Recoverable on purpose:
    the demo of a destructive action should not cost you the files."""
    items = ", ".join('POSIX file "%s"' % p.replace("\\", "\\\\").replace('"', '\\"')
                      for p in paths)
    code, _, err = osa(f'tell application "Finder" to delete {{{items}}}')
    return code, err


def sentence(s):
    return s[:1].upper() + s[1:] + ("" if s.endswith((".", "!", "?")) else ".")


def osa(script):
    p = subprocess.run(["osascript", "-e", script], capture_output=True, text=True)
    return p.returncode, (p.stdout or "").strip(), (p.stderr or "").strip()


def fail(error_type, message, try_instead=None):
    """A failure the model can act on, instead of a bare string."""
    out = {"ok": False, "error_type": error_type, "message": message}
    if try_instead:
        out["try_instead"] = try_instead
    return json.dumps(out)


def act(name, args, preview=False):   # args passed validate(), so enums are safe to index
    if name == "open_app":
        p = subprocess.run(["open", "-a", args["name"]], capture_output=True, text=True)
        if p.returncode != 0:
            return fail("app_not_found", f"No application named {args['name']!r} is installed.",
                        "Tell the user it is not installed. Do not retry the same name.")
        return f"opened {args['name']}"

    if name == "playback":
        verbs = {"play": "play", "pause": "pause", "next": "next track", "previous": "previous track"}
        code, _, err = osa(f'tell application "Spotify" to {verbs[args["action"]]}')
        if code != 0:
            return fail("spotify_error", err or "Spotify did not respond.",
                        "Open Spotify with open_app, then try again.")
        return f"spotify {args['action']}"

    if name == "now_playing":
        code, out, err = osa('tell application "Spotify" to (name of current track) '
                             '& " by " & (artist of current track)')
        if code != 0:
            return fail("spotify_error", err or "Spotify did not respond.", "Spotify may not be open.")
        return out or "nothing playing"

    if name == "get_clipboard":
        p = subprocess.run(["pbpaste"], capture_output=True, text=True)
        return p.stdout.strip()[:500] or "clipboard is empty"

    if name == "list_files":
        folder = args.get("folder", "Home")
        path = os.path.expanduser("~" if folder == "Home" else f"~/{folder}")
        try:
            entries = [e for e in os.scandir(path) if not e.name.startswith(".")]
        except OSError as e:
            return fail("cannot_read_folder", str(e))
        if not entries:
            return f"{folder} is empty"
        newest = max(entries, key=lambda e: e.stat().st_mtime).name
        return f"{len(entries)} items in {folder}. Newest is {newest}"

    if name == "trash_files":
        paths = matching(args["folder"], args["kind"])
        if paths is None:
            return fail("cannot_read_folder", f"Could not read {args['folder']}.")
        if not paths:
            return f"{NO_OP}there are no {args['kind']} in {args['folder']}"
        if preview:
            return (f"that will move {len(paths)} {args['kind']} from {args['folder']} "
                    f"to the Trash, starting with {os.path.basename(paths[0])}")
        code, err = to_trash(paths)
        if code != 0:
            return fail("trash_failed", err or "Finder refused.",
                        "Tell the user it did not work. Do not retry.")
        return f"moved {len(paths)} files to the Trash"

    return fail("unknown_tool", f"There is no tool called {name!r}.")


speaker = None                     # a `say` process, used only as a fallback
speaking = threading.Event()       # true while audio is playing
TTS_CACHE = {}                     # text -> (samples, rate), so repeats cost nothing

DIDNT_CATCH = "Sorry, I didn't catch that. Could you say it again?"
PRESET_LINES = ["Playing.", "Paused.", "Next track.", "Previous track.",
                "Sorry, I can't do that yet.", "I didn't manage to do that.",
                DIDNT_CATCH]


def load_tts():
    """Kokoro's first call costs ~800ms of setup. Pay it here, not mid-conversation."""
    global kokoro
    if not (os.path.exists(TTS_MODEL) and os.path.exists(TTS_VOICES)):
        print("  [kokoro files missing, falling back to macOS say]")
        return
    from kokoro_onnx import Kokoro
    kokoro = Kokoro(TTS_MODEL, TTS_VOICES)
    kokoro.create("warm up", voice=VOICE)
    threading.Thread(target=lambda: [synth(t) for t in PRESET_LINES], daemon=True).start()


def synth(text):
    """(samples, rate, ms_generating). 0ms means it came from the cache."""
    if text in TTS_CACHE:
        samples, rate = TTS_CACHE[text]
        return samples, rate, 0.0
    path = os.path.join("tts_cache", hashlib.sha1(text.encode()).hexdigest()[:16] + ".wav")
    if os.path.exists(path):
        samples, rate = sf.read(path, dtype="float32")
        TTS_CACHE[text] = (samples, rate)
        return samples, rate, 0.0
    t = time.perf_counter()
    samples, rate = kokoro.create(text, voice=VOICE)
    ms = (time.perf_counter() - t) * 1000
    TTS_CACHE[text] = (samples, rate)
    sf.write(path, samples, rate)
    return samples, rate, ms


def stop_speaking():
    """Cut off whatever is playing. True if there was anything."""
    global speaker
    hit = False
    if speaking.is_set():
        sd.stop()
        hit = True
    if speaker is not None and speaker.poll() is None:
        speaker.terminate()
        hit = True
    return hit


def speak(text):
    """Returns ms spent generating audio: 0 when the line was already cached."""
    global speaker
    if not text:
        return 0.0
    if kokoro is None:
        speaker = subprocess.Popen(["say", text])
        speaker.wait()
        speaker = None
        return 0.0
    samples, rate, ms = synth(text)
    speaking.set()
    try:
        sd.play(np.asarray(samples), rate)
        sd.wait()
    finally:
        speaking.clear()
    return ms


class Recorder:
    """Mic stays open; ~320ms of pre-roll so the first syllable isn't clipped."""
    def __init__(self):
        self.recording = False
        self.frames = []
        self.preroll = collections.deque(maxlen=10)   # 10 x 32ms blocks
        self.stream = sd.InputStream(samplerate=RATE, channels=1, dtype="float32",
                                     blocksize=512, callback=self._cb)
        self.stream.start()

    def _cb(self, indata, frames, t, status):
        if self.recording:
            self.frames.append(indata.copy())
        elif not speaking.is_set():
            # Never bank the agent's own voice. The mic is open while Kokoro
            # plays, so without this the pre-roll fills with TTS coming back
            # through the speakers, and a barge-in turn hands Whisper 320ms of
            # the agent talking over itself. That showed up as the gate
            # refusing correct commands, but only ever right after an
            # interrupt - the gate was right and the recorder was wrong.
            self.preroll.append(indata.copy())

    def start(self):
        if not self.recording:
            self.frames = list(self.preroll)
            self.recording = True

    def stop(self):
        if not self.recording:
            return None
        self.recording = False
        return np.concatenate(self.frames).flatten() if self.frames else None


def pin_model():
    """Ask Ollama to keep the model loaded indefinitely (its default unloads after 5 idle minutes)."""
    req = urllib.request.Request(
        "http://localhost:11434/api/generate",
        data=json.dumps({"model": LLM_MODEL, "keep_alive": -1}).encode(),
        headers={"Content-Type": "application/json"})
    urllib.request.urlopen(req, timeout=120).read()


def warmup():
    t = time.perf_counter()
    pin_model()
    load_tts()
    # The first AppleEvent a process sends to Finder pays a handshake that
    # measured ~9s on a cold run. Pay it here instead of inside the one tool
    # where the user is waiting to hear whether their files moved.
    tf = time.perf_counter()
    osa('tell application "Finder" to get name of home')
    finder_ms = (time.perf_counter() - tf) * 1000
    subprocess.run(["say", "-o", "recordings/_warmup.aiff", "warming up"])
    mlx_whisper.transcribe("recordings/_warmup.aiff", path_or_hf_repo=ASR_MODEL, language="en", temperature=0.0)
    client.chat.completions.create(model=LLM_MODEL,
                                   messages=[{"role": "user", "content": "hi"}], max_tokens=1)
    print(f"warm in {(time.perf_counter() - t) * 1000:.0f}ms "
          f"(finder handshake {finder_ms:.0f}ms of it)")


rec, jobs, busy = Recorder(), queue.Queue(), threading.Event()


def on_press(key):
    if key != HOTKEY:
        return
    if stop_speaking():          # barge-in: cut the reply short and listen again
        print("  [interrupted]")
        rec.start()
    elif not busy.is_set():
        rec.start()


def on_release(key):
    if key == HOTKEY:
        audio = rec.stop()
        if audio is not None:
            jobs.put((audio, time.perf_counter()))   # clock starts when you let go


# The non-speech rules that used to live here are now gate.reject(), so the
# live agent and calibrate.py apply exactly the same ones. Anything that gets
# past them goes to gate.confidence(), which is fitted, not guessed.


def transcribe(audio, t0):
    path = f"recordings/{datetime.now():%Y%m%d-%H%M%S}.wav"
    sf.write(path, audio, RATE)
    res = mlx_whisper.transcribe(path, path_or_hf_repo=ASR_MODEL,
                                 language="en", initial_prompt=ASR_PROMPT, temperature=0.0)
    sig = gate.signals(res, audio, RATE)
    return sig["text"], sig, (time.perf_counter() - t0) * 1000


def record(said, asr_ms, llm_ms, tool_ms, total_ms, path="model", tts_ms=0, conf=None):
    row = {"ts": datetime.now().isoformat(timespec="seconds"), "said": said,
           "model": LLM_MODEL, "asr": ASR_MODEL, "temp": TEMP, "input": "hotkey", "asr_prompt": True,
           "gate": gate.GATE["created"] if gate.calibrated() else None,
           "conf": None if conf is None else round(conf, 3),
           "asr_ms": round(asr_ms), "llm_ms": [round(x) for x in llm_ms],
           "tool_ms": [round(x) for x in tool_ms], "calls": len(llm_ms),
           "to_speech_ms": round(total_ms), "path": path, "tts_ms": round(tts_ms)}
    with open("turns.jsonl", "a") as f:
        f.write(json.dumps(row) + "\n")
    print(f"  asr {row['asr_ms']}ms | llm {sum(row['llm_ms'])}ms "
          f"({row['calls']} calls) | tool {sum(row['tool_ms'])}ms "
          f"| TOTAL {row['to_speech_ms']}ms | tts {row['tts_ms']}ms")


SCHEMAS = {t["function"]["name"]: t["function"]["parameters"] for t in TOOLS}


def validate(name, args):
    """The schema is only a hint to the model. This is what actually enforces it."""
    schema = SCHEMAS.get(name)
    if schema is None:
        return f"unknown tool {name}"
    if not isinstance(args, dict):
        return "arguments must be an object"
    props = schema.get("properties", {})
    for key in schema.get("required", []):
        if key not in args:
            return f"missing argument '{key}'; expected: {list(props)}"
    for key, val in list(args.items()):
        if key not in props:
            return f"unexpected argument '{key}'; allowed: {list(props)}"
        allowed = props[key].get("enum")
        if allowed:
            match = next((a for a in allowed if str(a).lower() == str(val).lower()), None)
            if match is None:
                return f"'{val}' is not a valid {key}; allowed: {allowed}"
            args[key] = match
    return None


ACTIONS = {"open_app", "playback"}
# tools whose result is already a spoken answer: no second model call needed
SPEAKABLE = {"now_playing", "list_files"}


def ok(result):
    return not result.startswith('{"ok": false')


def confirm(name, args):
    if name == "open_app":
        return f"Opened {args.get('name', 'it')}."
    return {"play": "Playing.", "pause": "Paused.", "next": "Next track.",
            "previous": "Previous track."}.get(args.get("action"), "Done.")


CLAIMS = [
    (re.compile(r"\b(opened|launched)\b", re.I), {"open_app"}),
    (re.compile(r"\b(paused|skipped|resumed|now playing|is playing)\b", re.I),
     {"playback", "now_playing"}),
]


def unbacked_claim(text, succeeded):
    """True if the reply claims an action that no successful tool call this turn backs up."""
    return any(pat.search(text or "") and not (tools & succeeded) for pat, tools in CLAIMS)


def finish(user_text, t0, asr_ms, llm_ms, tool_ms, reply, path, conf=None):
    print("agent:", reply, "" if path == "model" else f" [{path}]")
    total = (time.perf_counter() - t0) * 1000
    tts_ms = speak(reply)
    record(user_text, asr_ms, llm_ms, tool_ms, total, path=path, tts_ms=tts_ms, conf=conf)


PENDING = None            # a destructive call described out loud, not yet run
CONFIRM_TTL = 30.0        # seconds before it has to be asked for again

CONFIRM_WORDS = {"confirm", "confirmed", "yes confirm", "go ahead", "do it"}
CANCEL_WORDS = {"cancel", "no", "stop", "never mind", "nevermind", "forget it"}


class Proposal:
    """A destructive call that has been read back but not executed.

    Carries its own arguments, so what eventually runs is exactly what was
    described, not whatever the confirming turn happens to parse into. Taken
    off the shelf before it executes, so one 'confirm' can never run it twice.
    """
    __slots__ = ("name", "args", "preview", "at", "conf")

    def __init__(self, name, args, preview, conf):
        self.name, self.args, self.preview = name, args, preview
        self.at, self.conf = time.monotonic(), conf

    def expired(self):
        return time.monotonic() - self.at > CONFIRM_TTL


def propose(name, args, user_text, t0, asr_ms, llm_ms, tool_ms, conf, prefix=""):
    """Describe a destructive call and stop. Nothing runs until it is confirmed.

    `prefix` is what earlier steps of the same request already did, so "pause
    the music and trash the screenshots" says "Paused." before asking.
    """
    global PENDING
    lead = f"{prefix} " if prefix else ""
    need = gate.threshold("destructive")
    if gate.calibrated() and (conf is None or conf < need):
        return finish(user_text, t0, asr_ms, llm_ms, tool_ms,
                      lead + "I think you asked me to delete something, but I'm not sure "
                      "I heard it right. Say it again.", "refused_destructive", conf)

    t = time.perf_counter()
    preview = act(name, args, preview=True)
    tool_ms = tool_ms + [(time.perf_counter() - t) * 1000]
    print(f"  preview {name} -> {preview}")

    if not ok(preview):
        return finish(user_text, t0, asr_ms, llm_ms, tool_ms,
                      lead + "Sorry, I couldn't check that.", "failed", conf)
    if preview.startswith(NO_OP):
        return finish(user_text, t0, asr_ms, llm_ms, tool_ms,
                      lead + sentence(preview[len(NO_OP):]), "nothing", conf)

    PENDING = Proposal(name, args, preview, conf)
    return finish(user_text, t0, asr_ms, llm_ms, tool_ms,
                  lead + sentence(preview) + " Say confirm.", "proposed", conf)


def resolve_pending(said, sig, t0, asr_ms):
    """Every way out of here except one explicit yes leaves the files alone."""
    global PENDING
    p, PENDING = PENDING, None     # single use, cleared before anything can fail
    word = re.sub(r"[^\w\s]", "", said.lower()).strip()
    conf = gate.confidence(sig)

    def say(reply, path):
        return finish(said, t0, asr_ms, [], [], reply, path, conf)

    if p.expired():
        return say("That took too long, so I cancelled it.", "expired")
    if word in CANCEL_WORDS:
        return say("Cancelled.", "cancelled")
    if word not in CONFIRM_WORDS:
        return say("That wasn't a confirmation, so I cancelled it.", "cancelled")
    if conf < gate.threshold("safe"):
        return say("I didn't hear that clearly enough to confirm. Cancelled.", "cancelled")

    t = time.perf_counter()
    result = act(p.name, p.args)
    tool_ms = [(time.perf_counter() - t) * 1000]
    print(f"  tool {p.name} -> {result}")
    if not ok(result):
        return finish(said, t0, asr_ms, [], tool_ms, "Sorry, that didn't work.",
                      "failed", conf)
    return finish(said, t0, asr_ms, [], tool_ms, sentence(result), "confirmed", conf)


# Words that join two requests in one breath. Each one found is read as one
# more action wanted: "open Spotify and play something" is two.
STEP_JOINERS = re.compile(r"\b(?:and then|and|then|also|after that|plus)\b", re.I)


def expected_steps(text):
    """How many actions a request asks for, judged crudely from its joiners.

    Overcounting costs one extra model call that finds nothing left to do.
    Undercounting is what used to happen on every compound request: the fast
    path returned after the first action and the rest was dropped without a
    word. Of the two, overcounting is the one worth risking.
    """
    return 1 + len(STEP_JOINERS.findall(text or ""))


def loop(user_text, t0, asr_ms, conf=None):
    """One request, as many tool calls as it needs, and one spoken reply.

    A single action still costs exactly one model call: the reply is built from
    what the tool returned, not asked of the model. A request with more than one
    step keeps going until each step has run, then speaks them in order. The
    model is only asked to phrase something when a tool's output isn't already
    a sentence.
    """
    messages = [{"role": "system", "content": SYSTEM},
                {"role": "user", "content": user_text}]
    llm_ms, tool_ms = [], []
    succeeded, failures = set(), {}
    want = expected_steps(user_text)
    spoken = []           # one sentence per step that finished, in order
    steps = 0             # tool calls that succeeded
    needs_model = False   # a step whose raw output isn't fit to read aloud
    ran = set()           # (tool, args) already done in this request

    def reply(text, path):
        return finish(user_text, t0, asr_ms, llm_ms, tool_ms, text, path, conf)

    for _ in range(5):
        t = time.perf_counter()
        r = client.chat.completions.create(model=LLM_MODEL, messages=messages,
                                           tools=TOOLS, max_tokens=400, temperature=TEMP)
        llm_ms.append((time.perf_counter() - t) * 1000)
        m = r.choices[0].message
        text = (m.content or "").strip()

        if not m.tool_calls:
            if spoken:
                # The model stopped calling tools partway through. Say what the
                # tools actually did. Add the model's own sentence only when a
                # step needed phrasing, and never one that claims something no
                # tool did.
                extra = ([text] if needs_model and text
                         and not unbacked_claim(text, succeeded) else [])
                return reply(" ".join(spoken + extra), "multi")
            if not text:
                break   # at temperature 0 the same request returns the same nothing
            if unbacked_claim(text, succeeded):
                return reply("I didn't manage to do that.", "caught_claim")
            return reply(text, "model")

        messages.append({"role": "assistant", "content": m.content or "",
                         "tool_calls": [tc.model_dump() for tc in m.tool_calls]})

        names, round_ok, stuck, new_steps = [], True, None, 0
        for tc in m.tool_calls:
            t = time.perf_counter()
            name = tc.function.name
            names.append(name)
            call, repeat = None, False
            try:
                args = json.loads(tc.function.arguments)
                err = validate(name, args)
                call = (name, json.dumps(args, sort_keys=True))
                if err:
                    result = fail("invalid_arguments", err,
                                  "Call the tool again using only the allowed arguments.")
                elif call in ran:
                    # Asked to keep going, a small model sometimes repeats the
                    # step it just took. Running it twice would say it twice.
                    result, repeat = "already done", True
                elif risk_of(name) == "destructive":
                    # The gate moves here, after the model has chosen, because
                    # only now is there a price on being wrong. Anything this
                    # request already did is said first.
                    return propose(name, args, user_text, t0, asr_ms, llm_ms, tool_ms,
                                   conf, prefix=" ".join(spoken))
                else:
                    result = act(name, args)
            except json.JSONDecodeError:
                args = {}
                result = fail("malformed_json", "Arguments were not valid JSON.",
                              "Send the arguments as a JSON object.")
            tool_ms.append((time.perf_counter() - t) * 1000)
            print(f"  tool {name} -> {result}")
            messages.append({"role": "tool", "tool_call_id": tc.id, "content": result})

            if repeat:
                continue
            if ok(result):
                ran.add(call)
                succeeded.add(name)
                steps += 1
                new_steps += 1
                if name in ACTIONS:
                    spoken.append(confirm(name, args))
                elif name in SPEAKABLE:
                    spoken.append(sentence(result))
                else:
                    needs_model = True
            else:
                round_ok = False
                key = (name, json.dumps(args, sort_keys=True))
                failures[key] = failures.get(key, 0) + 1
                if failures[key] >= 2:
                    stuck = json.loads(result).get("message", "")

        if stuck is not None:   # same call, same failure, twice: retrying won't help
            lead = " ".join(spoken + ["Sorry, I couldn't do the rest."]) if spoken \
                else "Sorry, I couldn't do that."
            return reply(f"{lead} {stuck}", "stuck")

        if round_ok and new_steps == 0 and spoken:
            return reply(" ".join(spoken), "multi")   # only repeats: nothing left to do

        if round_ok and steps >= want and not needs_model:
            if want == 1 and all(n in ACTIONS for n in names):
                path = "fast"
            elif want == 1 and all(n in SPEAKABLE for n in names):
                path = "tool"
            else:
                path = "multi"
            return reply(" ".join(spoken), path)

    if spoken:
        return reply(" ".join(spoken + ["I couldn't do the rest."]), "partial")
    return reply("Sorry, I can't do that yet.", "failed")


if __name__ == "__main__":
    warmup()
    listener = keyboard.Listener(on_press=on_press, on_release=on_release)
    listener.start()
    if gate.calibrated() and gate.GATE.get("asr_prompt") not in (None, True, ASR_PROMPT):
        print("gate off · gate.json was fitted under a different ASR prompt, so its "
              "threshold\n           no longer describes this decoder. run evals/calibrate.py")
        gate.GATE = None
    if gate.calibrated():
        v, f = gate.GATE["validation"], gate.GATE["fitted_on"]
        risky = sorted(t["function"]["name"] for t in TOOLS
                       if risk_of(t["function"]["name"]) == "destructive")
        print(f"gate on  · safe {gate.threshold('safe'):.2f} · "
              f"destructive {gate.threshold('destructive'):.2f} + spoken confirmation "
              f"({v['method']}, {f['clips']} clips, {f['misheard']} misheard)")
        print(f"           needs confirming: {', '.join(risky) or 'nothing'}")
    else:
        print("gate off · no gate.json, so every transcript passing the rules is acted on. "
              "run evals/calibrate.py")
    print("hold RIGHT OPTION to talk, release to send. say 'quit' or Ctrl+C to stop.")
    try:
        while True:
            audio, t0 = jobs.get()
            if len(audio) < RATE * MIN_SECONDS:
                continue
            busy.set()
            try:
                said, sig, asr_ms = transcribe(audio, t0)
                print("heard:", said)
                why = gate.reject(sig)
                if why:
                    print(f"  [dropped: {why}]")
                    continue
                if PENDING is not None:
                    resolve_pending(said, sig, t0, asr_ms)
                    continue
                if said.lower().strip(".!? ") in ("quit", "exit"):
                    break
                # Only the loose bar here: this drops audio too poor to be worth a
                # model call. What the action costs is priced after the model has
                # picked a tool.
                call, conf, why = gate.verdict(sig, "safe")
                if call == "clarify":
                    print(f"  [{why}] asking again instead of guessing")
                    finish(said, t0, asr_ms, [], [], DIDNT_CATCH, "clarify", conf)
                    continue
                loop(said, t0, asr_ms, conf)
            finally:
                busy.clear()
    except KeyboardInterrupt:
        pass
    finally:
        listener.stop()
