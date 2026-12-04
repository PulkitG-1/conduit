# Engineering notes

How Conduit got from a 10-second demo to an agent that answers in under a
second and knows when not to act. Each section is a problem, what was tried,
what the numbers said, and what shipped. The README has the short version.

Hardware for every number here: M5 MacBook Air, 16 GB. Models: whisper-small on
MLX, qwen2.5:3b at temperature 0 through Ollama, Kokoro 82M on ONNX.

- [Latency](#latency)
- [Choosing the model](#choosing-the-model)
- [Speech recognition](#speech-recognition)
- [Knowing when it didn't hear you](#knowing-when-it-didnt-hear-you)
- [Pricing caution by what the action costs](#pricing-caution-by-what-the-action-costs)
- [Confirming what can't be undone](#confirming-what-cant-be-undone)
- [More than one thing per sentence](#more-than-one-thing-per-sentence)
- [Speech output](#speech-output)
- [Answering from your own notes](#answering-from-your-own-notes)
- [How the code is organised](#how-the-code-is-organised)
- [Things I got wrong](#things-i-got-wrong)
- [Known issues](#known-issues)

---

## Latency

Every turn is logged to `turns.jsonl` with the model, ASR settings, which path
it took, and two times. *Ready* runs from releasing the key to the reply being
decided and any action done. *Heard* adds the time to generate the speech, which
is zero when the sentence is already cached. Heard is what you experience, and
it's what this table reports. `tools/stats.py` prints both.

| turn | what happens | n | heard, p50 | heard, p90 |
|---|---|---|---|---|
| single action ("open Notes") | 1 model call, reply built from the tool result | 30 | 875 ms | 1462 ms |
| two-step request | a model call per step, or one if it asks for both | 3 | 1544 ms | |
| query ("what's playing") | 1 model call, the tool's output is the reply | 3 | 1443 ms | |
| query, sentence-pipelined speech | same, spoken a sentence at a time | 2 | 1115 and 1184 ms | |
| didn't catch that | no model call, pre-generated line | 9 | 174 ms | 327 ms |
| read-back ("trash the screenshots") | 1 model call plus a dry run | 4 | 2181 ms | |
| confirmation ("confirm") | no model call | 2 | 410 and 937 ms | |

The confirmation row leaves out one 9.3 s turn that was a one-time macOS
permission prompt, not latency (see below).

Single actions are under a second because their replies repeat: "Opened Notes."
is generated once and cached, and 27 of the 30 were. Queries and read-backs say
something new each time, a track name or a filename, so they wait on Kokoro:
615 ms median for a short sentence and 2 to 3 s for the long read-back. An
earlier version of this table reported ready time for those rows (about 800 ms
for a query) as if it were heard time.

The fix shipped in two parts, described under [speech output](#speech-output):
speech is synthesised and played a sentence at a time, and filenames are shown
but not spoken. The new row is two live queries, too few for a percentile, so
both are given. The read-back row has not been re-measured since.

Where the time goes on an action, p50: 267 ms speech recognition, 462 ms model,
the rest is the tool and audio. The model is still the biggest share.

### What moved the numbers

It started at 10,432 ms.

| change | effect |
|---|---|
| reasoning model (qwen3) to non-reasoning (qwen2.5) | 10.4 s to about 1.9 s |
| push-to-talk instead of a fixed 5 s recording window | no more waiting out the window |
| `list_files` returns a count plus the newest, not 20 names | 11.4 s to 3.9 s on that query |
| ASR primed with the command list | first-word errors 4/9 to 1/9 on saved clips |
| successful actions skip the second model call | about 1.9 s to 1.3 s |
| qwen2.5:7b to 3b, chosen by the eval below | actions from about 1.3 s to under 1 s |
| tool results that are already sentences are spoken directly | queries 2.3 s to 0.8 s, ready time |

Each change was measured on its own. Two changed at once is how you lose the
ability to say which one did anything; that happened once, later, and is in
[things I got wrong](#things-i-got-wrong).

---

## Choosing the model

`evals/eval_tools.py` grades the model's tool choice on utterances with a known
correct tool, and correct arguments for the held-out set. The held-out cases
were never looked at while tuning tool descriptions.

At the time the model was chosen:

| model | tuned (18) | held-out (14) | p50 |
|---|---|---|---|
| qwen2.5:7b | 17 | 12 | 868 ms |
| qwen2.5:3b | 17 | 14 | 441 ms |
| qwen2.5:1.5b | 18 | 10 | 300 ms |

1.5b was perfect on the cases I tuned against and 10/14 on unseen ones, so it
had overfit to my tuning. 3b generalised and was twice as fast as 7b.

Now, on the current six tools:

| set | qwen2.5:3b |
|---|---|
| tuned | 17/18 |
| held-out, with argument checks | 14/15 |
| adversarial | 5/9 |
| p50 per decision | 422 ms (26 October) |

The adversarial set is garbled or meaningless input, where acting at all is the
failure, plus three cases that ask to *look at* files in words close to asking
to *delete* them ("show me the screenshots in my downloads"). Picking the
destructive tool for those would be the worst failure this agent can have. All
three pass, and every miss in the whole eval picks a harmless tool or none.

Removing the calendar stub moved three cases, because the tool list is part of
the prompt: "go back to the previous song" now gets no tool, which is a real
regression, and "thanks" and "banana keyboard" now land on `now_playing`, the
small-talk failure the adversarial set already knew about. The scores were
identical across two runs, miss for miss, as they should be at temperature 0.
I haven't tuned the descriptions to win the one real case back; doing that
against the tuned set is how the 1.5b model overfit.

Today's runs were taken with the Mac throttled at 1% battery, so their timings
aren't reported; the per-decision figure above is the last unthrottled run.

---

## Speech recognition

`evals/asr_eval.py`, all 65 clips in `evalset/`, clean and adversarial. Exact
means the whole utterance transcribed correctly, including the deliberately
hard ones.

| setup | size | exact | WER | p50 |
|---|---|---|---|---|
| whisper-small, no prompt | 481 MB | 27/65 | 60.5% | 111 ms |
| **whisper-small, command prompt** | **481 MB** | **46/65** | **48.1%** | **113 ms** |
| large-v3-turbo, no prompt | 1.6 GB | 34/65 | 51.6% | 377 ms |
| large-v3-turbo, command prompt | 1.6 GB | 42/65 | 407.2% | 398 ms |

The model three times the size loses on accuracy and speed, and priming it is
actively harmful: turbo with the prompt emits paragraph-long repetition loops on
degenerate audio ("Eh eh eh eh" two hundred times), which is where 407% comes
from. On the first version of this table (23 clean clips) small+prompt won
21/23; it still wins on a set three times harder, for a different reason.

Naming a command in the prompt lifts both its transcription and its confidence.
Adding "open Notes" moved that command's median `avg_logprob` from -0.612 to
-0.538 and exact match from 44 to 46. The prompt is therefore part of the
calibration: `gate.json` records the exact string, and the agent refuses a
gate fitted under a different one.

Decoding is pinned to `temperature=0.0`. mlx-whisper's default retries at rising
temperature when `avg_logprob` falls below -1.0, which made the same clip
transcribe differently on two runs. Pinned, two `--fresh` calibration runs are
byte-identical.

---

## Knowing when it didn't hear you

The agent's worst failure was acting on a wrong transcript with full confidence.
Typing the garbled text straight in reproduces it, so this was the agent, not
the ASR.

Two layers in `conduit/gate.py`, separate because they fail differently.

**Rules** (`gate.reject`) catch output that cannot be real speech: empty
strings, Whisper's known filler on silence ("Thank you."), more than 30
characters per second, repetition loops. Rules rather than probabilities,
because each describes something impossible, and a model fitted on sixty clips
should not have to rediscover that silence is silence. A rejected turn gets no
reply, because nothing was asked.

**A fitted gate** (`gate.confidence`) scores what survives and returns P(the
transcript is exactly right) from two signals, Whisper's `avg_logprob` and the
clip's duration. Below the operating point the agent asks you to repeat. That
line is pre-generated, so asking costs 171 ms.

### The eval set

65 clips, all in `evalset/` and committed. 39 clean, recorded across three
sessions, plus 26 recorded to be hard on purpose with `evals/collect.py`.

| category | clips | heard correctly | what it is |
|---|---|---|---|
| clean | 39 | 38 | ordinary commands, quiet room |
| homophone | 6 | 0 | "open nodes", "next sonnet", "open the colander" |
| partial | 4 | 0 | cut off mid-word |
| mumble | 4 | 1 | barely opening my mouth |
| noise | 3 | 3 | music playing out loud |
| nonspeech | 3 | 1 | silence, a cough, tapping the desk |
| distance | 2 | 1 | from across the room |
| fast | 2 | 1 | words run together |
| trailing | 2 | 2 | key held through 3 s of silence |

These are ASR failures only. Whether the agent picks the right tool for a
sentence it heard perfectly is a different failure and lives in
`eval_tools.py`. Mixing them gives a number that can't tell you which half is
broken.

### Results

The rules drop 8 of 65 clips before any model runs, and none of the 8 was a
real command. 57 reach the gate: 46 heard right, 11 misheard.

Every number is leave-one-out: each clip is scored by a model refitted without
it, because a single held-out split at this sample size is too noisy to mean
anything.

| | |
|---|---|
| signals | `avg_logprob`, `duration` |
| AUC | 0.921 |
| Brier | 0.091, against 0.156 for always guessing the base rate |
| destructive tier, acts on a mishearing | 1/11 (95% CI 2–38%) |
| destructive tier, refuses a good command | 8/46 (95% CI 9–31%) |

Calibration is refused rather than fudged. `evals/calibrate.py` will not write a
gate with fewer than 8 mishearings past the rules; will not report accuracy on
clips it fitted on; will not pick a threshold whose false-accept rate breaks its
budget; prints a reliability table, because a confidence of 0.8 that is right
half the time is a number that lies; and warns when the two classes come from
different recording sessions. Without `gate.json` the gate returns 1.0 and
changes nothing, because an uncalibrated threshold is worse than none.

### The feature set is a measurement

`calibrate.py --sweep` fits each candidate set and reports leave-one-out. From
the 8 October calibration (57 clips, 12 misheard), which chose the features the
current gate still uses:

| features | AUC | Brier | false accept | false reject |
|---|---|---|---|---|
| **avg_logprob, duration** | **0.937** | **0.0945** | 8.3% | **17.8%** |
| avg_logprob, compression_ratio | 0.911 | 0.1052 | 8.3% | 22.2% |
| avg_logprob | 0.906 | 0.1006 | 8.3% | 24.4% |
| avg_logprob, n_tokens | 0.906 | 0.1022 | 8.3% | 24.4% |
| avg_logprob, no_speech_prob | 0.902 | 0.0960 | 0.0% | 62.2% |
| four signals | 0.880 | 0.1041 | 0.0% | 60.0% |
| all seven | 0.885 | 0.1064 | 0.0% | 53.3% |

The sets that reach 0% false accept do it by refusing more than half of what
they heard correctly, which is not a gate, it is an off switch.

### Improving the ASR made the gate worse

Adding "open Notes" to the prompt moved two clips from misheard to correct. That
took two easy cases out of the negative class, which pushed the threshold up,
which refused more good commands:

| prompt | exact | mishearings left | threshold | false accept | false reject |
|---|---|---|---|---|---|
| without "open Notes" | 44/65 | 14 | 0.80 | 7.1% | 16.3% |
| with "open Notes" | 46/65 | 12 | 0.85 | 8.3% | 24.4% |

What's left after the ASR improves is the part no confidence signal reads well.
Pinning the decoder temperature did the same thing: accuracy up, gate down.

---

## Pricing caution by what the action costs

The first version of the gate applied one threshold to everything. Catching
homophones meant refusing 13.5% of clean commands, and the agent was exactly as
cautious about launching Notes as about deleting files.

The gate now runs **after** the model has picked a tool, because only then is
there a price on being wrong. Each tier's threshold comes from its own
false-accept budget, written down as a number in `calibrate.py` rather than
argued each time:

| tier | threshold | budget | acts on a mishearing | refuses a good command |
|---|---|---|---|---|
| safe | 0.65 | 50% | 4/11 | 3/46 (7%) |
| destructive | 0.75 | 10% | 1/11 | 8/46 (17%) |

A mishearing that opens the wrong app costs one keypress, so letting a third of
them through buys back ten points of needless re-asks on every command. A
mishearing that deletes files can't be taken back, so the bar is higher and the
action is read back before it runs.

Good commands refused went from 17% to 7% with no change to the signal, the
features or the data. Only to where the decision is made.

---

## Confirming what can't be undone

`trash_files` moves files to the Trash by kind and folder. Asking for it does not
run it:

    heard: trash the screenshots in my downloads.
      preview trash_files -> that will move 5 screenshots from Downloads to the Trash, ...
    agent: That will move 5 screenshots from Downloads to the Trash, starting with
           Screenshot 2026-10-26 at 11.00.00.png. Say confirm.  [proposed]
      asr 300ms | llm 648ms (1 calls) | tool 53ms | ready 1003ms
    heard: Confirm.
      tool trash_files -> moved 5 files to the Trash
    agent: Moved 5 files to the Trash.  [confirmed]
      asr 189ms | llm 0ms (0 calls) | tool 221ms | ready 410ms

The filename is there so the screen can be checked. It is no longer spoken: the
voice says "That will move 5 screenshots from Downloads to the Trash. Say
confirm." A filename takes seconds to synthesise and can't be checked by ear.

**No model call on the confirming turn.** The confirmation is a closed-set word
match plus a confidence check. The model can propose a destructive action; it is
never asked whether you agreed to one.

Four properties, each tested in `tests/test_approval.py`:

- **Unlisted tools are destructive.** `risk_of()` reads from a list of *safe*
  tools. A tool added later has to be declared safe on purpose; it can't become
  safe by being forgotten.
- **The proposal carries its own arguments.** What runs is exactly what was read
  back, not whatever the confirming turn parses into.
- **Single use.** The proposal is taken off the shelf before it executes, so one
  "confirm" can't run it twice, and a failed execution leaves nothing armed.
- **Everything that isn't a yes is a no.** Cancel words, unrecognised words, an
  empty transcript, a confirmation heard below the safe threshold, and anything
  older than 30 seconds all cancel. "yes", "sure" and "ok" are deliberately not
  confirmations.
- **A confirmation with nothing waiting never reaches the model.** Found live:
  "Confirm." with no proposal went to the model, which read it as a request and
  called `now_playing`. It now gets "There's nothing waiting to be confirmed."
  with no model call.

### Defense in depth, demonstrated by accident

A live turn transcribed as "Trash the Screenscorter in my downloads."

The ASR got it wrong. The gate passed it. The model still called
`trash_files(kind="screenshots")`, because `kind` is an enum and "Screenscorter"
isn't in it. Then the read-back said "5 screenshots from Downloads" before
anything moved. Four layers, one failed, and the outcome was still correct.

It happened again on 4 December, worse. "Trash the screenshots in my downloads"
was heard as "Trash the screen, it's not in my downloads" at confidence 0.994,
well over the destructive bar, and the model then chose the wrong folder,
Desktop. Two layers failed. Nothing moved, because no screenshots matched; had
any matched, the read-back would have named Desktop and waited. A confidence of
0.994 on a mishearing is the case the spoken confirmation exists for: the gate
measures how sure the decoder is, not whether it is right.

---

## More than one thing per sentence

Skipping the second model call after a successful action is what got actions
under a second. It also meant every compound request lost its second half: "open
Spotify and play some music" opened Spotify and stopped, without a word about
the rest.

The loop now counts the joiners in what you said ("and", "then", "also", "after
that") and keeps going until that many steps have run. Each step contributes a
sentence built from what its tool returned, so the reply is still assembled
without asking the model to summarise:

    heard: open Spotify and play some music.
      tool open_app -> opened Spotify
      tool playback -> spotify play
    agent: Opened Spotify. Playing.  [multi]
      asr 263ms | llm 961ms (2 calls) | tool 299ms | ready 1525ms | heard 1969ms

In three live runs the model asked for the steps one at a time once (two model
calls, above) and for both at once twice (one call, 1217 ms and 1544 ms). The
loop handles either shape.

The details that make it safe rather than merely longer:

- **A single command still costs one model call.** The joiner count is 1, so the
  first successful action ends the turn exactly as before.
- **Overcounting is the cheap mistake.** "Play some rock and roll" reads as two
  steps. The model is asked once more, finds nothing to do, and the turn ends. If
  it repeats the step it just took, the repeat isn't run or spoken twice.
- **Nothing is claimed that didn't happen.** If the model stops early and says
  "Done, Spotify is open and playing", the reply is only the step that actually
  ran. The model's sentence is used only when a tool's output needs phrasing,
  and never when it claims something no tool did.
- **A destructive step mid-request still stops.** "Pause the music and trash the
  screenshots" pauses, then reads back the trash and waits, and the reply says
  "Paused." before asking.

`tests/test_agent.py` drives the real agent with a scripted model and checks all of
this, including that single commands take one call. Against the real model:

| | qwen2.5:3b |
|---|---|
| compound requests that ran every step | 7/8 |
| single commands still answered in one model call | 6/6 |

The miss was "skip this song and tell me what's playing". The model called
`now_playing` first; the loop, still one step short, asked it again, and it
declined to skip. The reply was only the track name. Nothing that didn't run was
claimed, which is the property that matters most, but the request was half-done.

---

## Speech output

Kokoro (82M, ONNX, CPU) replaced the macOS `say` voice. Its first call costs
about 800 ms of setup, paid at startup; after that a short sentence takes 240 to
550 ms and a long one, like a read-back with a filename in it, two to three
seconds. Three changes took that off the critical path:

- **A sentence at a time.** Replies are split into sentences and each is cached
  on its own, so "Opened Spotify. Playing." is two cache hits rather than one
  miss. Only the first sentence has to be synthesised before sound starts; the
  next is made while this one plays. `tts_ms` in `turns.jsonl` is now the time to
  the first sound, which is also what it measured before, when nothing played
  until everything was made.
- **Show the filename, don't say it.** `text.for_ear` turns "Screenshot
  2026-12-04 at 11.00.00.png" into "a screenshot" and drops extensions. The
  printed reply keeps them, because the screen is where they can be checked.
- **One speaker stream for the whole session.** Interrupting used to call
  `sd.stop()` from the hotkey thread while CoreAudio was mid-callback, which
  printed `err=-50` on every barge-in. The output stream now stays open and
  plays from a queue; cutting a reply off is emptying the queue. Two live
  interrupts since, no warning.

Pressing the hotkey while it speaks, or while it is still synthesising, cuts it
off and starts listening. Pressing it while the model is still deciding does
nothing, so a reply can't be cancelled before it has started.

---

## Answering from your own notes

Ask "why did I stop using the qwen3 model?" and Conduit answers from the
markdown in `docs/`, cites the passage, and says "I couldn't find that in your
documents" when they don't say. Everything runs locally: `nomic-embed-text`
through Ollama for embeddings, a numpy dot product for search, the same 3b
model for the answer.

All numbers below are from `evals/rag_eval.py`: 34 answerable questions and 12
unanswerable ones about a frozen copy of this document (57 passages), plus the
command sets from `evals/eval_tools.py`. I wrote the questions after reading
the document, then reworded them to share fewer words with it, which is what
a real user does without trying. They are still one person's phrasings.

### A seventh tool made everything worse

The obvious design was a `search_docs` tool next to the other six. Measured end
to end, the model called it for **3 of 34** questions. Asked "why did you stop
using the qwen3 model?", it called `now_playing` and answered "Blinding Lights
by The Weeknd." The questions never say "my notes", and a 3b model can't route
to a corpus it knows nothing about.

Worse, the extra tool cost the tools that were already there:

| | before | with `search_docs` |
|---|---|---|
| tuned | 17/18 | 16/18 |
| held-out | 14/15 | 13/15 |
| compound | 7/8 | 6/8 |

"Anything new in my documents" went to the docs instead of the folder. A tool's
description is part of the prompt for every other request, which is the lesson
from [choosing the model](#choosing-the-model) again.

### Routing by margin, before the model

So the documents aren't a tool. A router in front of the model decides, in one
8 ms embedding, whether a request is a question for the documents or a command
for the tools.

Similarity to the documents alone can't tell them apart, and the reason is
specific to this corpus: the write-up is *about* the commands. "Open Spotify
and play some music" scores 0.709 against these notes, higher than the median
real question (0.695). What separates them is the **margin**: similarity to the
documents minus similarity to the 18 tuned command phrasings. Every question
scores at least +0.045, and no held-out command scores above +0.012.

| | leave-one-out |
|---|---|
| doc questions sent to the tools | 1/39 |
| held-out commands sent to the documents | 0/26 |
| margin AUC, held-out commands vs questions | 1.000 |

The command examples are the tuned set only, so the 26 held-out commands were
never seen by the router. Two tuned phrasings ("pause", "trash the screenshots
in my downloads") cross the line when scored without themselves; live, they are
examples, so they can't. "Who is the CEO of Ollama?" and "what's the capital of
Japan?" stay with the model; "does Conduit run on Windows?" goes to the
documents and is refused there.

Taking `search_docs` out of the tool list put tool choice back exactly where it
was: 17/18, 14/15, 5/9, compound 7/8.

### Dense beat hybrid

I expected BM25 plus embeddings, fused by reciprocal rank, to beat either
alone. On these questions it didn't:

| | recall@1 | recall@3 | recall@5 | MRR@10 |
|---|---|---|---|---|
| BM25 | 32% | 59% | 65% | 0.473 |
| dense | **62%** | **82%** | **85%** | **0.716** |
| hybrid (RRF) | 44% | 71% | 79% | 0.605 |

Questions worded the way a person asks rarely share words with the text, so
BM25 mostly contributed confident wrong passages, and rank fusion gave them
half the vote. Paired, dense finds 6 at recall@3 that hybrid misses and hybrid
finds 2 that dense misses. That is not significant at 34 questions, but dense
wins every column, so it ships. BM25 and hybrid stay in the eval, because a
corpus of identifiers and error codes would likely reverse this.

### Knowing when the documents don't say

The same idea as the speech gate: if the best passage isn't close enough, don't
let the model fill the gap. On best-passage similarity, answerable questions
separate from unanswerable ones at **AUC 0.956** (hybrid's top hit gave 0.902).
The threshold is the highest that refuses at most 5% of real questions,
because refusing a real question costs most and two more layers sit behind it.
Leave-one-out it refuses 2/34 answerable and lets 5/12 unanswerable through to
the model.

Those two layers: the model is told to reply `NOT_IN_DOCS` when the passages
don't answer, and **an answer must cite a passage it was given**, or it isn't
said. An uncited answer may be the model's general knowledge presented as your
notes. Citations are stripped before speaking.

### End to end

The real router and the real model, with tools faked:

| | |
|---|---|
| answerable: correct and cited | **23/34** (95% CI 51–81%) |
| unanswerable: a cited answer given | **0/12** |
| commands taken away from the tools | **0/26** |

Every miss, read by hand:

- **4 never had the passage.** These are four of the six questions dense search
  misses at recall@3. Two came back `NOT_IN_DOCS`, which is the right failure.
  Two were answered from the wrong passage, with a citation.
- **5 had the passage and still missed.** The model abstained on three, one of
  them "why did you stop using the qwen3 model?", whose answer sits in a table
  row. The gate refused one, its 5% budget spent. One read the right section and
  gave the fix instead of the cause.
- **2 are right and the grader said no.** "How did it do on words that sound
  like other words?" was answered "misheard 6 out of 6", which is the expected
  0 correct said the other way. "Which multi-step request was only half
  completed?" has two correct answers in the document, and the model gave the
  other one.

The score stays 23/34: the answer strings weren't changed after reading the
answers. The failure that matters is the cited-but-wrong answer, because it
looks exactly like a right one. Retrieval misses are the main source: three of
the 11 misses read as confident and cited, and two of those three came from a
passage that didn't contain the answer.

---

## How the code is organised

```
conduit/__main__.py   mic, speaker, Whisper, Kokoro, Ollama client, hotkey. Nothing else opens hardware.
conduit/agent.py      Agent.respond(text, confidence) -> Reply. The loop and the confirmation flow.
conduit/gate.py       reject() rules, Gate.load() / confidence() / threshold() / verdict()
conduit/tools.py      schemas, risk tiers, run(), preview()
conduit/speech.py     Ears (Whisper), Voice (Kokoro + cache + pipelining), SayVoice fallback
conduit/audio.py      Recorder and Player: streams opened once, never stopped
conduit/text.py       sentence(), for_ear(), split_sentences()
conduit/retrieval.py  chunking, BM25, embeddings, routing, abstention, citation check
```

Importing any module loads no audio library and no model; CI checks the package
imports with none of them installed. The agent takes its model client, gate,
tool runner, previewer and clock as constructor arguments, so the same class
runs live, under `evals/eval_tools.py` against the real model with faked tools,
and in `pytest` against a scripted model. The audio classes take their stream
constructors the same way, which is how the barge-in and pre-roll behaviour is
tested without a sound card.

The safety-critical rules were checked by breaking them: letting any word
confirm, making unlisted tools safe, removing the confirmation timeout, making
`stop()` leave audio queued, and two changes to the compound loop. Each one
fails the suite.

---

## Things I got wrong

- **Enums don't make wrong answers unrepresentable.** 1.5b sent `{"app": "Safari"}` instead of `{"name": ...}` and invented an action called `volume_up`. The schema is only a hint. Arguments are now validated in code before any tool runs, which also fixed a KeyError that would have crashed the agent.
- **A tool's name is part of its prompt, and fixing one leak can create another.** Small models sent "open Spotify" to `spotify_control`. Renaming it `music_control` fixed that, then pulled "open Lena Music" and "welcome to party club" into playing music. Renaming it `playback` fixed both with no regressions.
- **A retry needs a reason to succeed.** The model retried a missing app under the same name. Tool errors now say what to try instead, and the same failed call twice ends the turn.
- **Retrying at temperature 0 is pointless.** The same request gets the same answer.
- **A benchmark without its configuration is contaminated data.** Every turn now logs the model, ASR settings and which path it took.
- **Telling a small model to be brief does not work.** "Reply in at most 15 words" was ignored, and it cost an adversarial eval case. Shaping what the tool returns worked instead.
- **An eval set in a gitignored folder is not an eval set.** The clips the ASR table came from were excluded by `*.wav`. They're in `evalset/` now and committed.
- **More signals made the gate worse.** Four features scored 0.931 against 0.987 for one. I picked those four on 2 mishearings, and three of the four flipped sign once there were 14. Feature choice on a tiny negative class is the same overfitting the 1.5b model did on the tool eval, one layer down.
- **I chose the feature set three times and was wrong twice.** Four signals picked before any adversarial clips existed came second from last. Then `n_tokens`, proposed with a confident story about `avg_logprob` being a mean over tokens: AUC 0.569, never helped once. The winner was `duration`, which I had rejected earlier with an equally confident story.
- **What fixed the first live failure was data, not features.** False-reject went 11% to 5% purely because the positive class gained short commands recorded in a normal voice. 21 of my positives came from one session in September and all the negatives from October, so the gate was partly learning which day a clip was recorded. `calibrate.py` now reports class balance by date.
- **Two features that each worked combined into a bug neither had.** The mic stays open so a pre-roll buffer can save the first syllable; barge-in lets you cut off a reply. Together, the pre-roll filled with Kokoro's own voice coming back through the speakers, so interrupting handed Whisper 320 ms of the agent talking over itself. It surfaced as the gate refusing correct commands, but only on the turn right after an interrupt. The gate was right and the recorder was wrong.
- **The decoder was hiding its own failures and I didn't know it was on.** mlx-whisper retries at rising temperature when `avg_logprob` drops below -1.0, the region the gate thresholds on. Pinning `temperature=0.0` made the eval reproducible and improved accuracy, because a bad clip keeps its bad decode instead of being rescued into something plausible.
- **I changed two things at once and lost the ability to attribute a regression.** Prompt and temperature in the same step, then the gate got worse. Isolating it took an extra script, `evals/ab_prompt.py`.
- **A nine-second tool call was a permission dialog.** The first Finder call took 9008 ms and I diagnosed an AppleEvent handshake. The handshake is 104 ms. The nine seconds was macOS asking whether this process may control Finder, and me reading it. Warming it at startup is still right, but "9 s to 104 ms" would have been a false optimisation claim.
- **The report talked me into loosening a working rule.** It warned that a rule had caught a correctly transcribed clip. The clip was silence, correctly transcribed as nothing, which is exactly what that rule is for.
- **The fast path silently dropped the second half of every compound request.** Optimising single commands to skip the second model call made "open Spotify and play some music" open Spotify and stop. Found by reading the loop, not by a test, because no test had ever asked for two things.
- **The code disagreed with the calibration it shipped with.** `gate.ACTIVE`, the feature set `calibrate.py` fits when not told otherwise, still said `avg_logprob` alone, with a comment explaining why duration had been rejected. `gate.json` and the sweep both said `avg_logprob, duration`. A plain rerun of the calibration would have quietly refitted on the wrong features. Found while splitting the package; a test now loads the shipped gate and checks the two agree.
- **The first version of the filename-hiding regex would have said "a screenshotpng".** The timestamp pattern `[\d.]+` ate the dot before the extension. The test written for it caught it before it ran once.
- **I added document search as a seventh tool before measuring whether the model would call it.** It called it 3 times in 34, and the extra tool cost a case in three other evals. It is a router in front of the model now.
- **I assumed hybrid search would win because it usually does.** Dense alone beat it in every column on paraphrased questions.
- **The calendar tool was a stub for its whole life.** `get_calendar_today` returned a hardcoded string from the first day, and the README's opening example was a calendar errand. It's been removed rather than faked. Six tools that work beat seven where one of them lies.

---

## Known issues

- Homophones are the hardest case: the ASR gets 0 of 6 right, the gate catches most of the ones that reach it, and each costs a re-ask.
- Sub-second commands can score worse than real mishearings while being transcribed correctly. One 0.61 s "pause" produced `avg_logprob` -1.659.
- The intervals are wide. 1/11 is a 95% interval of 2–38%; eleven negatives is enough to calibrate and not enough to be precise.
- The 30-second confirmation window and the confirmation word list are picked, not measured.
- `trash_files` works by kind and folder only. "The ones from last week" isn't expressible, which is the cost of keeping every argument an enum.
- Counting joiners is a heuristic. "Play rock and roll" costs one extra model call, and a request phrased with no joiner at all ("open Spotify, play something") is treated as one step if the model doesn't ask for both at once.
- The first sentence of a new reply still waits on Kokoro, about 300 to 550 ms. The deletion read-back has not been re-measured since speech became sentence-pipelined.
- Small acknowledgements go to the model. "Great." was answered by calling `now_playing` again. Harmless with these tools, but it is the model guessing.
- The first scan of Desktop took 2.7 s, likely macOS checking folder access. Not yet warmed at startup the way Finder is.
- Everything is calibrated to one voice, one microphone and one ASR prompt.
- Document questions are routed whole. "Open Notes and tell me how fast a command is" goes to one side or the other, not both.
- The document eval is one corpus and one author's questions. The thresholds were fitted on it and the live index will drift from it as `docs/` grows.
- The time to answer a document question isn't published yet. The only run so far was on battery saver, where tool choice was also three times slower than normal.
