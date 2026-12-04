import os
import sys

# Run from anywhere: resolve the repo root, make the conduit package importable, and
# work from the root so labels.csv, evalset/, gate.json and recordings/ resolve.
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)

import json
import statistics
import time

from cases import ADVERSARIAL, COMPOUND, HELDOUT, ONE_CALL, TUNED  # evals/, beside this file
from openai import OpenAI

from conduit import config, tools
from conduit.agent import SYSTEM, Agent
from conduit.tools import TOOLS

client = OpenAI(base_url=f"{config.LLM_URL}/v1", api_key="ollama")
MODELS = [config.LLM_MODEL]      # the one we ship; add others to compare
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
                misses.append(f"   {label} miss: {text!r} -> {got} {args or ''}  "
                              f"(wanted {want} {want_args or ''})")
        scores.append(f"{label} {hits}/{len(cases)}")
    print(f"\n{model:14} {'   '.join(scores)}   p50 {statistics.median(times):.0f}ms")
    for m in misses:
        print(m)


# ---------------------------------------------------------------- compound requests
#
# Everything above grades the model's FIRST tool call. A request with more than
# one step is graded on what the agent loop actually ran, so this drives the
# real Agent against the real model. Tool execution is faked, so running
# the eval does not open apps or pause your music; the model still sees
# realistic tool results and decides what to do next from them.

RAN: list[str] = []
FAKE = {"open_app": lambda a: f"opened {a.get('name')}",
        "playback": lambda a: f"spotify {a.get('action')}",
        "now_playing": lambda a: "Blinding Lights by The Weeknd",
        "list_files": lambda a: f"3 items in {a.get('folder')}. Newest is notes.pdf",
        "get_clipboard": lambda a: "meeting moved to 4pm"}


def fake_run(name, args):
    RAN.append(name)
    return FAKE.get(name, lambda a: tools.fail("unknown_tool", name))(args)


def fake_preview(name, args):
    RAN.append(name)
    move = f"that will move 2 {args.get('kind')} from {args.get('folder')} to the Trash"
    return tools.Preview(move, move)


def drive(text):
    RAN.clear()
    agent = Agent(client, run=fake_run, preview=fake_preview)
    r = agent.respond(text, 0.99)   # 0.99: the ASR is not on trial here
    return list(RAN), {"reply": r.text, "path": r.path, "calls": len(r.llm_ms),
                       "llm_ms": sum(r.llm_ms)}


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

print(f"\n{config.LLM_MODEL:14} compound {hits}/{len(COMPOUND)}   "
      f"single command in one model call {one}/{len(ONE_CALL)}   "
      f"compound model time p50 {statistics.median(ms):.0f}ms")
for m in misses + one_miss:
    print(m)
