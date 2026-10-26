# Conduit

A voice agent for macOS. Hold a key, say what you want, your machine does it.
Runs entirely on-device. No cloud API, no network call, no bill.

**Status:** week 3. Actions answer in under a second, it refuses to act when it
isn't sure it heard you, and anything it cannot undo is read back before it
runs. The eval set is committed and reproducible.

## Why

Voice loses to a keyboard on short, precise tasks. It wins on compound errands,
like "move my 3pm to tomorrow and tell Priya why", which cost 30 to 120 seconds
of navigating and context-switching, and four seconds spoken.

## Latency

Key released to spoken reply. qwen2.5:3b at temperature 0 via Ollama,
whisper-small on MLX, M5 MacBook Air 16GB.

| turn type | what happens | n | p50 |
|---|---|---|---|
| action, phrase already cached | 1 model call, no speech to generate | 2 | ~790 ms |
| action, new phrase | 1 model call plus ~300 ms of speech | 1 | ~960 ms |
| query answered from the tool result | 1 model call, no summarising call | 2 | ~800 ms |
| can't do it | 1 model call, honest fallback | 1 | 696 ms |

Sample sizes on the current configuration are still small and will firm up with use.
Started at 10,432 ms.

## What moved the numbers

| change | effect |
|---|---|
| reasoning model (qwen3) to non-reasoning (qwen2.5) | 10.4 s to about 1.9 s |
| push-to-talk instead of a fixed 5 s recording window | no more waiting out the window |
| list_files returns a count plus the 5 newest, not 20 names | 11.4 s to 3.9 s on that query |
| ASR primed with the command list | first-word errors 4/9 to 1/9 on saved clips |
| successful actions skip the second model call | about 1.9 s to 1.3 s |
| qwen2.5:7b to 3b, chosen by the eval below | actions from about 1.3 s to under 1 s |

## Tool-choice eval

32 utterances with a known correct tool, and correct arguments for the held-out set.
The held-out cases were never looked at while tuning.

| model | tuned (18) | held-out (14) | p50 |
|---|---|---|---|
| qwen2.5:7b | 17 | 12 | 868 ms |
| qwen2.5:3b | 17 | 14 | 441 ms |
| qwen2.5:1.5b | 18 | 10 | 300 ms |

1.5b was perfect on the cases I tuned against and 10/14 on unseen ones, so it overfit.
3b generalised, so it's the default.

## Speech recognition eval

All 65 clips, clean and adversarial. Exact = the whole utterance transcribed
correctly, including the deliberately hard ones.

| setup | size | exact | WER | p50 |
|---|---|---|---|---|
| whisper-small, no prompt | 481 MB | 27/65 | 60.5% | 111 ms |
| **whisper-small, command prompt** | **481 MB** | **46/65** | **48.1%** | **113 ms** |
| large-v3-turbo, no prompt | 1.6 GB | 34/65 | 51.6% | 377 ms |
| large-v3-turbo, command prompt | 1.6 GB | 42/65 | 407.2% | 398 ms |

The model three times the size still loses, and priming it is actively harmful:
turbo with the prompt emits paragraph-long repetition loops on degenerate audio
("Eh eh eh eh" two hundred times), which is where that 407% comes from. The
earlier version of this table used 23 clean clips and showed small+prompt at
21/23; it holds on a set three times harder, for a new reason.

Naming a command in the prompt lifts both its transcription and its confidence.
Adding "open Notes" moved that command's median `avg_logprob` from -0.612 to
-0.538, clear of the gate's threshold, and exact match from 44 to 46:

| prompt | exact | negatives left | threshold | false accept | false reject |
|---|---|---|---|---|---|
| without "open Notes" | 44/65 | 14 | 0.80 | 7.1% | 16.3% |
| with "open Notes" | 46/65 | 12 | 0.85 | 8.3% | 24.4% |

Note what that costs. Two clips moved from misheard to correct, which took two
easy cases out of the negative class, which pushed the threshold up, which
refused more good commands. **Improving the ASR made the gate worse**, because
what is left over is the part no confidence signal reads well. The same thing
happened when the decoder temperature was pinned: accuracy up, gate down.

## Acting on what it misheard

The agent's worst failure was acting on a wrong transcript with full confidence.
Typing the garbled text straight in reproduces it, so this is the agent, not the ASR.

Two layers, separate because they fail differently.

**Rules** (`gate.reject`) catch output that cannot be real speech: empty strings,
known Whisper filler on silence, more than 30 characters per second, repetition
loops. Rules rather than probabilities, because each describes something
impossible, and a model fitted on sixty clips should not have to rediscover that
silence is silence. A rejected turn is dropped with no reply, since nothing was
asked.

**A fitted gate** (`gate.confidence`) scores whatever survives, returning
P(the transcript is exactly right). Below the operating point the agent says
"Sorry, I didn't catch that" instead of guessing. That line is in the preset
cache, so asking again costs no speech-generation time.

### The eval set

65 clips. 39 clean, plus 26 recorded to be hard on purpose.

| category | clips | heard correctly | what it is |
|---|---|---|---|
| clean | 39 | 37 | ordinary commands, quiet room, three sessions |
| homophone | 6 | 0 | "open nodes", "next sonnet", "open the colander" |
| partial | 4 | 0 | cut off mid-word |
| mumble | 4 | 1 | barely opening my mouth |
| noise | 3 | 3 | music playing out loud |
| nonspeech | 3 | 1 | silence, a cough, tapping the desk |
| distance | 2 | 1 | from across the room |
| fast | 2 | 1 | words run together |
| trailing | 2 | 2 | key held through 3 s of silence |

ASR failures only. Whether the agent picks the right tool for a sentence it heard
perfectly is a different failure and lives in `eval_tools.py`. Mixing the two
gives a number that cannot tell you which half is broken.

The clips are in `evalset/` and committed. `recordings/` is a plain log of every
live turn and is not.

### Results

Rules drop 8 of 65 before any model runs, and none was a real command, so they
cost nothing. 57 clips reach the gate: 45 heard right, 12 misheard.

Every number is leave-one-out. Each clip is scored by a model refitted without
it, because one held-out split at this sample size is too noisy to mean anything.

| | |
|---|---|
| signals | `avg_logprob`, `duration` |
| AUC | 0.937 |
| Brier | 0.0945 |
| Brier, base rate | 0.1662 |
| operating point | 0.80 |
| acts on a mishearing | 1/12 &nbsp; 8% &nbsp; (95% CI 1–35%) |
| asks again when it heard right | 8/45 &nbsp; 18% &nbsp; (95% CI 9–31%) |
| of those, on clean commands | 5/37 &nbsp; 13.5% |

Where the remaining errors are, at threshold 0.80:

| category | caught by rules | acts on junk | asks for nothing |
|---|---|---|---|
| clean | 0 | 0/2 | 5/37 |
| homophone | 1 | 1/5 | 0/0 |
| partial | 2 | 0/2 | 0/0 |
| mumble | 2 | 0/1 | 1/1 |
| noise | 0 | 0/0 | 2/3 |
| nonspeech | 1 | 0/2 | 0/0 |
| distance | 1 | 0/0 | 0/1 |
| fast | 1 | 0/0 | 0/1 |
| trailing | 0 | 0/0 | 0/2 |

### The feature set is a measurement, not a guess

`calibrate.py --sweep` fits each candidate set and reports leave-one-out.

| features | AUC | Brier | thr | false accept | false reject |
|---|---|---|---|---|---|
| **avg_logprob, duration** | **0.937** | **0.0945** | 0.80 | 8.3% | **17.8%** |
| avg_logprob, compression_ratio | 0.911 | 0.1052 | 0.85 | 8.3% | 22.2% |
| avg_logprob | 0.906 | 0.1006 | 0.85 | 8.3% | 24.4% |
| avg_logprob, n_tokens | 0.906 | 0.1022 | 0.85 | 8.3% | 24.4% |
| avg_logprob, no_speech_prob | 0.902 | 0.0960 | 0.95 | 0.0% | 62.2% |
| four signals | 0.880 | 0.1041 | 0.95 | 0.0% | 60.0% |
| all seven | 0.885 | 0.1064 | 0.95 | 0.0% | 53.3% |

The sets that reach 0% false accept do it by refusing more than half of what they
heard correctly, which is not a gate, it is an off switch.

Calibration is refused rather than fudged. `calibrate.py` will not write a gate
with fewer than 8 mishearings past the rules; will not report accuracy from the
clips it fitted on; will not pick a threshold whose false-accept rate exceeds
10%; prints a reliability table, because a confidence of 0.8 that is right half
the time is a number that lies; and warns when the two classes come from
different recording sessions. Without `gate.json` the gate returns 1.0 and
changes nothing, because an uncalibrated threshold is worse than no threshold.

### What is still wrong with it

**A global threshold is the wrong shape.** Catching 4 of 5 homophones needs
threshold 0.80, and that threshold refuses 5 of 37 clean commands. Opening the
wrong app costs one keypress; deleting the wrong file does not. The gate should
be coupled to what the action costs, which means scoring after the model has
picked a tool rather than before. That is the next change, and it makes the
fail-closed approval gate the answer to a measured problem rather than a feature.

**The intervals are wide.** 1/12 is a 95% interval of 1–35%. Twelve negatives is
enough to calibrate and not enough to be precise.

**Seven feature sets were compared on one set of 57 clips**, so the winner's
numbers are optimistic by however many were tried.

**Sub-second clips can score terribly while being perfectly transcribed.** One
0.61 s "pause" produced `avg_logprob` of -1.659, worse than any actual
mishearing in the set.

**Everything here is tied to this ASR model, this prompt, and my voice.**
`gate.json` records the prompt it was fitted under and `conduit.py` refuses a
gate whose prompt no longer matches, because `avg_logprob` depends on what the
decoder was primed with.

## Actions that can't be undone

The confidence gate above had the wrong shape. One threshold covered every
action, so catching homophones meant refusing 13.5% of clean commands, and the
agent was equally cautious about launching Notes and about deleting things.

The gate now runs **after** the model picks a tool, because only then is there
a price on being wrong.

| tier | threshold | budget | acts on a mishearing | refuses a good command |
|---|---|---|---|---|
| safe | 0.65 | 50% | 4/11 (36%) | 3/46 (7%) |
| destructive | 0.75 | 10% | 1/11 (9%) | 8/46 (17%) |

Each threshold comes from its own false-accept budget, written down as a number
rather than argued each time. A mishearing that opens the wrong app costs one
keypress, so letting a third of them through buys back ten points of needless
re-asks on every command. A mishearing that deletes files is not recoverable,
so the bar is high and the action is read back before it runs.

Everyday false-rejects went from 17% to 7% with no change to the signal, the
features or the data. Only to where the decision happens.

### The confirmation

`trash_files` moves files to the Trash by kind and folder. Asking for it does
not run it:

    heard: trash the screenshots in my downloads
      preview trash_files -> that will move 5 screenshots from Downloads
    agent: That will move 5 screenshots from Downloads to the Trash, starting
           with Screenshot 2026-10-26 at 11.00.00.png. Say confirm.  [proposed]
      asr 300ms | llm 648ms | tool 53ms | TOTAL 1003ms

    heard: Confirm.
      tool trash_files -> moved 5 files to the Trash
    agent: Moved 5 files to the Trash.  [confirmed]
      asr 189ms | llm 0ms (0 calls) | tool 221ms | TOTAL 410ms

**Zero model calls on the confirming turn.** The confirmation is a closed-set
word match plus a confidence check. The model can propose a destructive action;
it is never asked whether you agreed to one. What decides whether files move is
not the model.

Four properties, each with a test:

- **Unlisted tools are destructive.** `risk_of()` reads from a list of *safe*
  tools. A tool added later has to be declared safe on purpose; it cannot become
  safe by being forgotten.
- **The proposal carries its own arguments.** What runs is exactly what was read
  back, not whatever the confirming turn parses into.
- **Single use.** The proposal is taken off the shelf before it executes, so one
  "confirm" cannot run it twice, and a failed execution leaves nothing armed.
- **Everything that isn't a yes is a no.** Cancel words, unrecognised words, an
  empty transcript, a confirmation heard below the safe threshold, and anything
  older than 30 seconds all cancel. `test_approval.py` covers 13 of these.

### Reading versus destroying

The worst failure available to this agent is hearing a request to look at
something as a request to delete it. Three adversarial cases cover it: "show me
the screenshots in my downloads", "how many pdfs are in my documents", "what
screenshots do I have on my desktop". All three must return `list_files`.

| set | score |
|---|---|
| tuned (20) | 19 |
| held-out (16) | 16 |
| adversarial (9) | 6 |

Adding the destructive tool caused no regressions, and both held-out argument
checks passed. The three adversarial misses are older ones where small talk
lands on `now_playing`. Worth noting what they have in common: every failure in
this eval picks a *benign* tool. Nothing mistakes conversation for deletion.

### Defense in depth, demonstrated by accident

A live turn transcribed as "Trash the Screenscorter in my downloads."

The ASR got it wrong. The gate passed it. The model still called
`trash_files(kind="screenshots")`, because `kind` is an enum and "Screenscorter"
is not in it. Then the confirmation read back "5 screenshots from Downloads"
before anything moved.

Four layers, one of them failed, and the outcome was still correct.

## Things I got wrong

- **Enums don't make wrong answers unrepresentable.** 1.5b sent `{"app": "Safari"}` instead of `{"name": ...}` and invented an action called `volume_up`. The schema is only a hint. Arguments are now validated in code before any tool runs, which also fixed a KeyError that would have crashed the agent.
- **A tool's name is part of its prompt, and fixing one leak can create another.** Small models sent "open Spotify" to `spotify_control`. Renaming it `music_control` fixed that, then pulled "open Lena Music" and "welcome to party club" into playing music. Renaming it `playback` fixed both with no regressions (adversarial cases 2/6 to 4/6).
- **A retry needs a reason to succeed.** The model retried a missing app under the same name. Tool errors now say what to try instead, and the same failed call twice ends the turn.
- **Retrying at temperature 0 is pointless.** The same request gets the same answer.
- **A benchmark without its configuration is contaminated data.** Every turn now logs the model, ASR settings and which path it took.
- **Telling a small model to be brief does not work.** "Reply in at most 15 words" was ignored, and it cost an adversarial eval case. Shaping what the tool returns worked instead.
- **An eval set in a gitignored folder is not an eval set.** The clips the ASR table came from were excluded by `*.wav`. They are in `evalset/` now and committed.
- **More signals made the gate worse.** Four features scored 0.931 against 0.987 for one. I picked those four on 2 mishearings, and three of the four flipped sign when 14 existed. Feature choice on a tiny negative class is the same overfitting the 1.5b model did on the tool eval, one layer down.
- **Two features that each worked combined into a bug neither had.** The mic stays open so a pre-roll buffer can save the first syllable; barge-in lets you cut off a reply. Together, the pre-roll filled with Kokoro's own voice coming back through the speakers, so interrupting handed Whisper 320 ms of the agent talking over itself. It surfaced as the gate refusing correct commands, but only ever on the turn right after an interrupt. The gate was right and the recorder was wrong.
- **The decoder was hiding its own failures and I did not know it was on.** mlx-whisper retries decoding at rising temperature when `avg_logprob` drops below -1.0, which is exactly the region the gate thresholds on. Same clip, two runs, two different transcripts. Pinning `temperature=0.0` made the eval reproducible (two `--fresh` runs now byte-identical) and *improved* accuracy, because a bad clip keeps its bad decode instead of being rescued into something plausible.
- **I chose the feature set three times and was wrong twice.** Four signals, picked before any adversarial clips existed: second from last. Then `n_tokens`, proposed with a confident mechanical story about `avg_logprob` being a mean over tokens: AUC 0.569, never helped once. The winner was `duration`, which I had rejected earlier with an equally confident story about it leaking category information.
- **What fixed the first live failure was data, not features.** Same signal, same threshold, false-reject 11% to 5% purely because the positive class gained short commands recorded in a normal voice. 21 of my positives came from one session in September and all the negatives from October, so the gate was partly learning which day a clip was recorded. `calibrate.py` now reports class balance by date and says so.
- **I changed two things at once and lost the ability to attribute a regression.** Prompt and temperature in the same step, then the gate got worse. Isolating it afterwards took an extra script.
- **A nine-second tool call was a permission dialog.** The first Finder call took 9008 ms and I diagnosed an AppleEvent handshake. The handshake is 104 ms. The nine seconds was macOS asking whether this process may control Finder, and me reading it. Warming it at startup is still right, because that prompt should not appear mid-command, but "9s to 104ms" would have been a false optimisation claim.
- **The report talked me into loosening a working rule.** It warned that a rule had caught a correctly-transcribed clip. The clip was silence, correctly transcribed as nothing, which is exactly what that rule is for. A metric that scores "dropped the silence" as a cost is the wrong metric.

## Known issues

- The 30-second confirmation window and the confirmation word list are both picked, not measured. Nothing says 30 is right.
- `trash_files` works by kind and folder only. "the ones from last week" is not expressible, which is a limit of keeping arguments enumerable.
- Homophones are the hardest case: the ASR gets 0 of 6 right, the gate catches 4 of the 5 that reach it, and each one costs a re-ask.
- Sub-second commands can score worse than real mishearings while being transcribed correctly.
- `turns.jsonl` now logs the confidence and which gate produced it, so the operating point can be checked against live turns. Not yet analysed.

## Speech

Kokoro (82M, ONNX, CPU) instead of the macOS `say` voice. Its first call costs about
800 ms of setup, paid during warmup; after that a sentence takes 240 to 320 ms. Spoken
lines are cached to disk, so repeated confirmations cost nothing and the common commands
are faster than they were with `say`. Pressing the hotkey while it speaks cuts the audio
off and starts listening.

Some tool results are already an answer ("39 items in Downloads"), so those are spoken
directly instead of asking the model to summarise them. That removed a whole model call
and took the query path from about 2.3 s to 0.8 s.

## Tools

open_app, playback, now_playing, get_calendar_today, get_clipboard, list_files, trash_files

`trash_files` is the only one that needs confirming. Everything else is reversible by
doing it again.

## Running

    uv venv && source .venv/bin/activate
    uv pip install sounddevice soundfile mlx-whisper openai pynput numpy
    ollama pull qwen2.5:3b
    python conduit.py

Hold right Option to talk. macOS will ask for Microphone, Accessibility and
Input Monitoring permission for your terminal.

    python test_gate.py     # the gate's maths, no audio or models needed
    python test_approval.py # the approval gate, 13 ways of getting it wrong
    python eval_tools.py    # tool-choice eval
    python asr_eval.py      # ASR eval across models and prompts
    python stats.py         # latency by model and turn type

    python collect.py              # record the adversarial ASR set
    python collect.py --list       # see the script without recording
    python label.py                # pull real turns from recordings/ into evalset/
    python calibrate.py --sweep    # compare feature sets, write nothing
    python calibrate.py --dry      # full report, write nothing
    python calibrate.py --features avg_logprob    # fit and ship
