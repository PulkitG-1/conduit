"""Drive the full agent with typed text instead of speech.

Each argument is one turn. Typed input never went through speech recognition,
so it counts as heard perfectly and the confidence gate never refuses it.
Everything after that is the real agent with real tools: "open Notes" opens
Notes, and a deletion is still read back and waits for a "confirm" turn.

    python tools/run_text.py "open Spotify and play some music"
    python tools/run_text.py "trash the screenshots in my downloads" "confirm"
    python tools/run_text.py "why did you stop using the qwen3 model?"
"""

import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from openai import OpenAI

from conduit import config, retrieval
from conduit.__main__ import show_trace
from conduit.agent import Agent
from conduit.gate import Gate

show_trace()
llm = OpenAI(base_url=f"{config.LLM_URL}/v1", api_key="ollama")
docs, docs_line = retrieval.open_index()
print(docs_line)
agent = Agent(llm, Gate.load(asr_prompt=config.ASR_PROMPT), docs=docs)

for text in sys.argv[1:]:
    print(f"\n>>> {text}")
    t0 = time.perf_counter()
    reply = agent.respond(text, conf=1.0)  # typed, not heard
    ms = (time.perf_counter() - t0) * 1000
    print(f"agent: {reply.text}  [{reply.path}, {len(reply.llm_ms)} model call(s), {ms:.0f}ms]")
    if reply.speech != reply.text:
        print(f"  says: {reply.speech}")
