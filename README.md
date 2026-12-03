# Conduit

**A voice agent for macOS that runs entirely on your laptop, and knows when not to act.**

Hold a key and say what you want. A single command is done and spoken back in
under a second. When it isn't sure it heard you, it asks again instead of
guessing. When the action can't be undone, it reads it back and waits for you to
say "confirm". No cloud API, no network call, nothing leaves the machine.

[![tests](https://github.com/PulkitG-1/conduit/actions/workflows/tests.yml/badge.svg)](https://github.com/PulkitG-1/conduit/actions/workflows/tests.yml)
![macOS on Apple Silicon](https://img.shields.io/badge/macOS-Apple%20Silicon-black)
![Python 3.12](https://img.shields.io/badge/python-3.12-blue)
![fully local](https://img.shields.io/badge/network-none-success)
[![MIT](https://img.shields.io/badge/license-MIT-lightgrey)](LICENSE)

One live session on 4 December, trimmed to the turns. `TOTAL` is when the reply
is ready; `tts` is the time to generate speech it hasn't said before, which is
zero when the line is cached.

```
$ python conduit.py
gate on  · safe 0.65 · destructive 0.75 + spoken confirmation (leave-one-out, 57 clips, 11 misheard)
           needs confirming: trash_files

heard: open Spotify and play some music.
  tool open_app -> opened Spotify
  tool playback -> spotify play
agent: Opened Spotify. Playing.  [multi]
  asr 263ms | llm 961ms (2 calls) | tool 299ms | TOTAL 1525ms | tts 444ms

heard: Open Notes.
  tool open_app -> opened Notes
agent: Opened Notes.  [fast]
  asr 247ms | llm 425ms (1 calls) | tool 77ms | TOTAL 749ms | tts 0ms

heard: I'm not sure if it's a Mac or something.
  [confidence 0.08 below 0.65] asking again instead of guessing
agent: Sorry, I didn't catch that. Could you say it again?  [clarify]
  asr 204ms | llm 0ms (0 calls) | tool 0ms | TOTAL 204ms | tts 0ms

heard: Trash the screenshots in my downloads.
  preview trash_files -> that will move 3 screenshots from Downloads to the Trash, starting with Screenshot 2026-12-04 at 11.00.00.png
agent: That will move 3 screenshots from Downloads to the Trash, starting with Screenshot 2026-12-04 at 11.00.00.png. Say confirm.  [proposed]
  asr 192ms | llm 581ms (1 calls) | tool 28ms | TOTAL 801ms | tts 3023ms
  [interrupted]

heard: Confirm.
  tool trash_files -> moved 3 files to the Trash
agent: Moved 3 files to the Trash.  [confirmed]
  asr 274ms | llm 0ms (0 calls) | tool 200ms | TOTAL 474ms | tts 463ms
```

## What it does

- **Six tools.** Open any app, play, pause and skip in Spotify, say what's playing,
  list a folder, read the clipboard, and move files to the Trash.
- **More than one thing per sentence.** "Open Chrome and tell me what's in my
  downloads" runs both and answers both.
- **Under a second for a single command.** 875 ms median from releasing the key
  to hearing the reply, across 30 logged commands. A two-step request takes
  about 1.5 s.
- **Fully local.** Whisper on MLX for speech, qwen2.5:3b through Ollama for
  decisions, Kokoro for the voice. One M5 MacBook Air.

## Why it's built this way

Connecting speech to a tool-calling model takes an afternoon. The hard part is
that a 3B model acting on a sentence it misheard does the wrong thing with total
confidence, and a voice agent mishears all the time. Most of this repo is about
that, and every claim below is measured:

| Problem | What Conduit does | Measured |
|---|---|---|
| Acting on a sentence it misheard | A confidence gate fitted on 65 labelled clips, 26 of them recorded to be hard, asks you to repeat instead of guessing | AUC 0.92, leave-one-out |
| The same caution for opening an app as for deleting files | The threshold is priced by what the action costs: 0.65 for safe tools, 0.75 for destructive ones | good commands refused: 17% → 7% |
| A model talking itself into a destructive action | Deletions are read back and run only on a spoken "confirm", matched without asking the model | confirming: no model call, ready in under 500 ms |
| A small model claiming things it didn't do | Replies are built from what the tools returned, not from what the model says happened | 30 checks in `tests/test_loop.py` |
| Benchmarks nobody else can rerun | Every eval clip is committed, decoding is pinned, two runs are byte-identical | 122 checks run in CI |

## How it works

```mermaid
flowchart TD
    A["Hold Right Option<br/>mic always open, 320 ms pre-roll"] --> B["Whisper small on MLX<br/>primed with the command list, temperature 0"]
    B --> C{"Rules: silence, loops,<br/>impossible speech rate"}
    C -- "not speech" --> X(["dropped, no reply"])
    C --> D{"confidence ≥ 0.65?"}
    D -- no --> R(["Sorry, I didn't catch that"])
    D -- yes --> E["qwen2.5:3b picks a tool<br/>arguments validated in code"]
    E --> F{"what does it cost<br/>if this is wrong?"}
    F -- "safe: open, play, list, read" --> G["run it<br/>reply built from the tool's own output"]
    G -- "another step in the sentence" --> E
    F -- "destructive: trash" --> H{"confidence ≥ 0.75?"}
    H -- no --> R
    H -- yes --> I(["read it back:<br/>will move 3 screenshots... Say confirm."])
    I --> J{"next turn is 'confirm'?<br/>word match, no model"}
    J -- yes --> K["run it"]
    J -- "anything else" --> L(["cancelled"])
    G --> S["Kokoro TTS<br/>cached to disk"]
    K --> S
```

Three things in that picture are deliberate and tested:

- **The real decision happens after the model picks a tool**, because only then
  is there a price on being wrong. Before the model, the gate only drops audio
  too poor to be worth a model call.
- **Tools are destructive unless declared safe.** A tool added later has to be
  marked safe on purpose; it can't become safe by being forgotten.
- **Nothing except an explicit "confirm" runs a destructive action.** Cancel
  words, other words, silence, low confidence and a 30-second timeout all
  cancel. "Yes", "sure" and "ok" are deliberately not confirmations.

## Results

| | | how it's measured |
|---|---|---|
| **Latency, single command** | 875 ms p50, 1462 ms p90 | 30 live turns, key release to hearing the reply |
| **Latency, two-step request** | 1544 ms p50 | 3 live turns |
| **Confirming a deletion** | no model call, ready in 474 ms | live |
| **Tool choice** | 17/18 tuned, 14/15 held-out, 5/9 adversarial | `evals/eval_tools.py` |
| **Compound requests** | 7/8 ran every step | real loop against the real model |
| **Single commands** | 6/6 in one model call | same eval, regression check |
| **Speech recognition** | 46/65 exact at 113 ms | whisper-small + prompt beat large-v3-turbo (42/65, 398 ms) |
| **Confidence gate** | AUC 0.921 | leave-one-out over 57 clips |
| **Acts on a mishearing** (destructive tier) | 1 of 11 | 95% CI 2–38% |

The intervals are wide and stated: eleven mishearings is enough to calibrate
and not enough to be precise. How each number was arrived at, and every wrong
turn on the way, is in **[docs/ENGINEERING.md](docs/ENGINEERING.md)**.

## Run it

Needs an Apple Silicon Mac, Python 3.12 and [Ollama](https://ollama.com).

```bash
git clone https://github.com/PulkitG-1/conduit && cd conduit
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
ollama pull qwen2.5:3b

# the voice (optional; without these it falls back to macOS `say`)
curl -LO https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.1/kokoro-v1.0.onnx
curl -LO https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.1/voices-v1.0.bin

python conduit.py
```

Hold **right Option** to talk and release to send. The first run asks your
terminal for Microphone, Accessibility and Input Monitoring, and for permission
to control Finder, which is how files get moved to the Trash.

**No microphone handy?** Drive the whole agent with typed text:

```bash
python tools/run_text.py "open Spotify and play some music"
```

## Tests and evals

```bash
python tests/test_loop.py       # agent loop, scripted model: fast path, compound, no false claims
python tests/test_approval.py   # every way a deletion can go wrong leaves the files alone
python tests/test_gate.py       # the gate's maths

python evals/eval_tools.py      # tool choice + compound requests, against the real model
python evals/asr_eval.py        # Whisper sizes and prompts on the 65 committed clips
python evals/calibrate.py --dry # refit the gate and print the full report
```

The tests need nothing but numpy, which is why they run in CI. The evals need
the Mac and the models.

## Layout

```
conduit.py        the agent: mic → Whisper → gate → model → tools → speech
gate.py           confidence gate: hard rules, calibrated model, risk tiers
gate.json         the shipped calibration, written by evals/calibrate.py
labels.csv        what was actually said in each eval clip
evalset/          65 labelled clips, committed so every number reruns
evals/            eval_tools, asr_eval, calibrate, collect, label, and two diagnostics
tests/            the three suites CI runs
tools/            run_text (typed input), stats (latency from turns.jsonl)
docs/             ENGINEERING.md, the full write-up
```

## Three things I got wrong

- **Two features that each worked combined into a bug neither had.** The mic
  stays open so a buffer can save your first syllable, and you can interrupt the
  agent mid-reply. Together, the buffer filled with the agent's own voice from
  the speakers, so every interrupted turn started with 320 ms of it talking over
  itself. It looked like the gate wrongly refusing good commands. The gate was
  right; the recorder was wrong.
- **I assumed better speech recognition would make the gate better.** It made
  it worse. Fixing the easy mishearings leaves only the hard ones in the negative
  class, so the threshold climbs and starts refusing good commands too.
- **The fast path that got actions under a second silently dropped the second
  half of every compound request.** Found by reading the loop, not by a test,
  because no test had ever asked for two things at once. Now one does.

[The full list, and how each one was caught](docs/ENGINEERING.md#things-i-got-wrong).

## License

MIT
