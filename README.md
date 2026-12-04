# Conduit

**A voice agent for macOS that runs entirely on your laptop, and knows when not to act.**

Hold a key and say what you want. A single command is done and spoken back in
under a second. When it isn't sure it heard you, it asks again instead of
guessing. When the action can't be undone, it reads it back and waits for you to
say "confirm". Ask it about your own notes and it answers from them, citing the
passage, or says they don't cover it. No cloud API, no network call, nothing
leaves the machine.

[![tests](https://github.com/PulkitG-1/conduit/actions/workflows/tests.yml/badge.svg)](https://github.com/PulkitG-1/conduit/actions/workflows/tests.yml)
![macOS on Apple Silicon](https://img.shields.io/badge/macOS-Apple%20Silicon-black)
![Python 3.12](https://img.shields.io/badge/python-3.12-blue)
![fully local](https://img.shields.io/badge/network-none-success)
[![MIT](https://img.shields.io/badge/license-MIT-lightgrey)](LICENSE)

One live session, trimmed to the turns. *Ready* is when the reply is decided and
any action is done; *heard* adds speech synthesis before the first sound, which is
zero when the opening sentence is cached.

```
$ python -m conduit
warm in 2608ms (finder handshake 111ms of it)
gate on  · safe 0.65 · destructive 0.75 + spoken confirmation (leave-one-out, 57 clips, 11 misheard)
           needs confirming: trash_files
hold RIGHT OPTION to talk, release to send. say 'quit' or Ctrl+C to stop.

heard: Open Spotify, play some music.
  tool open_app -> opened Spotify
  tool playback -> spotify play
agent: Opened Spotify. Playing.  [fast]
  asr 191ms | llm 850ms (1 calls) | tool 223ms | ready 1267ms | heard 1267ms

heard: Open Notes.
  tool open_app -> opened Notes
agent: Opened Notes.  [fast]
  asr 257ms | llm 537ms (1 calls) | tool 69ms | ready 863ms | heard 863ms

heard: What's playing.
  tool now_playing -> Let You Down by NF
agent: Let You Down by NF.  [tool]
  asr 258ms | llm 375ms (1 calls) | tool 151ms | ready 785ms | heard 1115ms

heard: What files are in my...
  [confidence 0.47 below 0.65] asking again instead of guessing
agent: Sorry, I didn't catch that. Could you say it again?  [clarify]
  asr 183ms | llm 0ms (0 calls) | tool 0ms | ready 183ms | heard 183ms
```

The last turn was a barge-in: the key went down while the agent was still
talking, the reply stopped, and the half-sentence that followed was heard too
poorly to act on. Deletions are read back and wait for a spoken "confirm";
[that transcript is here](docs/ENGINEERING.md#confirming-what-cant-be-undone).

## What it does

- **Six tools.** Open any app, play, pause and skip in Spotify, say what's playing,
  list a folder, read the clipboard, and move files to the Trash.
- **More than one thing per sentence.** "Open Chrome and tell me what's in my
  downloads" runs both and answers both.
- **Under a second for a single command.** 875 ms median from releasing the key
  to hearing the reply, across 30 logged commands. A two-step request takes
  about 1.5 s.
- **Answers from your own notes.** Questions about the markdown in `docs/` are
  answered from it with a citation, or refused when it doesn't say.
- **Fully local.** Whisper on MLX for speech, qwen2.5:3b through Ollama for
  decisions, Kokoro for the voice, nomic-embed-text for search. One M5 MacBook Air.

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
| A small model claiming things it didn't do | Replies are built from what the tools returned, not from what the model says happened | `tests/test_agent.py`, against a scripted model |
| Answering about your notes from the model's own knowledge | A router sends document questions to search instead of the tools; an answer must cite a passage it was given | 0 of 12 unanswerable questions answered; 0 of 26 commands misrouted |
| Benchmarks nobody else can rerun | Every eval clip is committed, decoding is pinned, two runs are byte-identical | 178 tests, ruff and mypy in CI |
| Waiting for a whole reply to be synthesised | Speech is cached and played a sentence at a time; the next sentence is made while this one plays, and filenames are shown but not read out | a query with a new answer: 1.1–1.2 s heard, was 1.4 s |

## How it works

```mermaid
flowchart TD
    A["Hold Right Option<br/>mic always open, 320 ms pre-roll"] --> B["Whisper small on MLX<br/>primed with the command list, temperature 0"]
    B --> C{"Rules: silence, loops,<br/>impossible speech rate"}
    C -- "not speech" --> X(["dropped, no reply"])
    C --> D{"confidence ≥ 0.65?"}
    D -- no --> R(["Sorry, I didn't catch that"])
    D -- yes --> Q{"closer to your notes than<br/>to any known command?"}
    Q -- "a question for the notes" --> N["search the notes<br/>answer only from passages, cited"]
    N --> S
    Q -- "a command" --> E["qwen2.5:3b picks a tool<br/>arguments validated in code"]
    E --> F{"what does it cost<br/>if this is wrong?"}
    F -- "safe: open, play, list, read" --> G["run it<br/>reply built from the tool's own output"]
    G -- "another step in the sentence" --> E
    F -- "destructive: trash" --> H{"confidence ≥ 0.75?"}
    H -- no --> R
    H -- yes --> I(["read it back:<br/>will move 3 screenshots... Say confirm."])
    I --> J{"next turn is 'confirm'?<br/>word match, no model"}
    J -- yes --> K["run it"]
    J -- "anything else" --> L(["cancelled"])
    G --> S["Kokoro, a sentence at a time<br/>cached; the next is made while this one plays"]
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
| **Questions about your notes** | 23/34 correct and cited, 0/12 unanswerable answered | `evals/rag_eval.py`, real model |
| **Routing notes vs commands** | 1/39 questions and 0/26 held-out commands misrouted | leave-one-out |
| **Search, recall@3** | dense 82%, hybrid 71%, BM25 59% | 34 reworded questions, 57 passages |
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
ollama pull nomic-embed-text   # for questions about your notes

# the voice (optional; without these it falls back to macOS `say`)
curl -LO https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.1/kokoro-v1.0.onnx
curl -LO https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.1/voices-v1.0.bin

python -m conduit
```

Hold **right Option** to talk and release to send. The first run asks your
terminal for Microphone, Accessibility and Input Monitoring, and for permission
to control Finder, which is how files get moved to the Trash.

**No microphone handy?** Drive the whole agent with typed text:

```bash
python tools/run_text.py "open Spotify and play some music"
```

Questions are answered from the markdown and text files in `docs/`. Point
`CONDUIT_DOCS` at another folder to search your own notes. The routing and
refusal thresholds in `docs_gate.json` were fitted on this repo's notes; refit
them for a very different corpus with `python evals/rag_eval.py --write`.

## Tests and evals

```bash
pip install -r requirements-dev.txt
pytest                          # 178 tests: agent loop, approval, gate maths, audio, speech, search
ruff check . && mypy            # lint and types, as CI runs them

python evals/eval_tools.py      # tool choice + compound requests, against the real model
python evals/asr_eval.py        # Whisper sizes and prompts on the 65 committed clips
python evals/calibrate.py --dry # refit the gate and print the full report
python evals/rag_eval.py        # search, routing and refusal on 46 questions; --answer for end to end
```

The tests need nothing but numpy: the agent takes its model, tools, gate and
clock as arguments, and the audio classes take their streams, so every decision
runs on a Linux CI runner with no microphone and no model. The evals need the
Mac and the models.

## Layout

```
conduit/
  __main__.py     the only place hardware is touched: mic, speaker, models, hotkey
  agent.py        one transcript in, one Reply out: the tool loop and confirmations
  gate.py         confidence gate: hard rules, calibrated model, risk tiers
  tools.py        the six tools, their schemas, and which are safe
  speech.py       Whisper (Ears) and Kokoro (Voice), sentence-level cache and pipelining
  audio.py        mic and speaker streams, opened once and never stopped
  text.py         what to print vs what to say
  retrieval.py    questions about your notes: routing, search, refusal, citation check
  config.py       models, paths, constants
gate.json         the shipped calibration, written by evals/calibrate.py
docs_gate.json    routing and refusal thresholds, written by evals/rag_eval.py
labels.csv        what was actually said in each eval clip
evalset/          65 labelled clips, 46 questions and the frozen notes they ask about
evals/            eval_tools, rag_eval, asr_eval, calibrate, collect, label, two diagnostics
tests/            pytest suites, with a scripted model and fake audio streams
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
