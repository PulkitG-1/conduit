"""Turning one transcript into actions and one reply.

The agent decides; it does not listen or speak. It takes text and a confidence
and returns a ``Reply``, so every decision in here can be tested with a
scripted model and no audio, Ollama or macOS.

Three rules shape everything below:

* A single action costs one model call. The reply is built from what the tool
  returned instead of asking the model to phrase it.
* A request with several steps runs every step, then says them in order.
* Nothing destructive runs on the turn that asked for it. It is read back, and
  runs only on a separate, explicit "confirm".
"""

from __future__ import annotations

import json
import logging
import re
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Protocol

from conduit import config, retrieval, tools
from conduit.gate import Gate
from conduit.text import for_ear, sentence

log = logging.getLogger("conduit")

SYSTEM = ("You control a Mac. Call a tool for any action the user asks for. "
          "Reply in one short sentence. State only what the tool returned.")

MAX_ROUNDS = 5  # model calls per request before giving up
CONFIRM_TTL = 30.0  # seconds a proposal stays valid
CONFIRM_WORDS = frozenset({"confirm", "confirmed", "yes confirm", "go ahead", "do it"})
CANCEL_WORDS = frozenset({"cancel", "no", "stop", "never mind", "nevermind", "forget it"})

DIDNT_CATCH = "Sorry, I didn't catch that. Could you say it again?"
CANT = "Sorry, I can't do that yet."
DIDNT_MANAGE = "I didn't manage to do that."
NOTHING_PENDING = "There's nothing waiting to be confirmed."

# Lines every session needs, worth synthesising before the first request.
PRESET_LINES = ("Playing.", "Paused.", "Next track.", "Previous track.",
                CANT, DIDNT_MANAGE, DIDNT_CATCH, NOTHING_PENDING, "Cancelled.",
                "Say confirm.")

# A reply that claims one of these actions needs a successful call to one of
# these tools in the same turn, or it is not said.
CLAIMS = (
    (re.compile(r"\b(opened|launched)\b", re.I), frozenset({"open_app"})),
    (re.compile(r"\b(paused|skipped|resumed|now playing|is playing)\b", re.I),
     frozenset({"playback", "now_playing"})),
)

# Words that join two requests in one breath. Each one found is read as one more
# action wanted: "open Spotify and play something" is two.
STEP_JOINERS = re.compile(r"\b(?:and then|and|then|also|after that|plus)\b", re.I)


class ChatClient(Protocol):
    """The slice of the OpenAI client the agent uses. Ollama serves the same API."""

    @property
    def chat(self) -> Any: ...


@dataclass
class Reply:
    """What the agent decided to say, and what it cost to decide."""

    text: str  # printed
    path: str  # which branch produced it; turns.jsonl groups latency by this
    llm_ms: list[float] = field(default_factory=list)
    tool_ms: list[float] = field(default_factory=list)
    spoken: str | None = None  # when the ear needs something other than for_ear(text)

    @property
    def speech(self) -> str:
        return self.spoken if self.spoken is not None else for_ear(self.text)


@dataclass
class Proposal:
    """A destructive call that has been read back but not executed.

    It carries its own arguments, so what eventually runs is exactly what was
    described, not whatever the confirming turn happens to parse into.
    """

    name: str
    args: tools.Args
    made_at: float


def unbacked_claim(text: str, succeeded: set[str]) -> bool:
    """True if ``text`` claims an action no successful tool call this turn backs up."""
    return any(pat.search(text) and not (backing & succeeded) for pat, backing in CLAIMS)


def expected_steps(text: str) -> int:
    """How many actions a request asks for, judged crudely from its joiners.

    Overcounting costs one extra model call that finds nothing left to do.
    Undercounting is what used to happen on every compound request: the fast
    path returned after the first action and the rest was dropped without a
    word. Of the two, overcounting is the one worth risking.
    """
    return 1 + len(STEP_JOINERS.findall(text))


def _words(text: str) -> str:
    return re.sub(r"[^\w\s]", "", text.lower()).strip()


def _key(name: str, args: Any) -> tuple[str, str]:
    return name, json.dumps(args, sort_keys=True)


class Agent:
    """One conversation's worth of decisions.

    Everything with a side effect comes in through the constructor, so the
    same class runs live, under the eval harness, and in tests.
    """

    def __init__(
        self,
        llm: ChatClient,
        gate: Gate | None = None,
        *,
        run: Callable[[str, tools.Args], str] = tools.run,
        preview: Callable[[str, tools.Args], tools.Preview | str] = tools.preview,
        clock: Callable[[], float] = time.monotonic,
        model: str = config.LLM_MODEL,
        docs: retrieval.Docs | None = None,
    ) -> None:
        self.llm = llm
        self.gate = gate or Gate()
        self.run = run
        self.preview = preview
        self.clock = clock
        self.model = model
        self.docs = docs
        self.pending: Proposal | None = None

    def respond(self, text: str, conf: float | None = None) -> Reply:
        """The reply to one transcript, heard with confidence ``conf``.

        ``conf`` is the gate's P(heard right). None means unknown, which a
        calibrated gate treats as not enough for anything destructive. Typed
        input passes 1.0.

        While a proposal is waiting, the next thing said answers it, whatever
        it is. Anything except a clear "confirm" cancels.
        """
        if self.pending is not None:
            return self._resolve(text, conf)
        if _words(text) in CONFIRM_WORDS:
            # A confirmation with nothing to confirm. Given to the model, "Confirm."
            # was read as a request and ran whatever tool seemed closest.
            return Reply(NOTHING_PENDING, "nothing_pending")
        if self.docs is not None:
            t = time.perf_counter()
            found = self.docs.lookup(text)
            ms = (time.perf_counter() - t) * 1000
            if found is not None:
                return self._from_docs(text, found, ms)
        return self._handle(text, conf)

    # ------------------------------------------------------------ documents

    def _from_docs(self, text: str, found: retrieval.Found, lookup_ms: float) -> Reply:
        """Answer a question about the user's documents, or say they don't cover it.

        Not a tool. Offered as a seventh tool, a 3b model called it for 3 of 34
        questions and chose worse among the other six, so the router in front of
        the model decides and the model only ever sees the passages.
        """
        if not found.answerable:
            return Reply(retrieval.NOT_FOUND, "docs_abstain", [], [lookup_ms])
        t = time.perf_counter()
        r = self.llm.chat.completions.create(model=self.model, messages=retrieval.prompt(
            text, found.hits), max_tokens=150, temperature=config.TEMP)
        llm_ms = [(time.perf_counter() - t) * 1000]
        content = (r.choices[0].message.content or "").strip()
        log.info("docs answer %r", content)
        # An answer has to cite a passage it was given. An uncited one may be the
        # model's own knowledge dressed up as the user's notes, so it is not said.
        if retrieval.grounded(content, len(found.hits)):
            return Reply(content, "docs", llm_ms, [lookup_ms])
        return Reply(retrieval.NOT_FOUND, "docs_abstain", llm_ms, [lookup_ms])

    # ------------------------------------------------------------ confirmation

    def _propose(self, name: str, args: tools.Args, conf: float | None, done: list[str],
                 llm_ms: list[float], tool_ms: list[float]) -> Reply:
        """Describe a destructive call and stop. Nothing runs until it is confirmed.

        ``done`` is what earlier steps of the same request already did, so
        "pause the music and trash the screenshots" says "Paused." first.
        """
        lead = " ".join(done)

        def reply(display: str, path: str, spoken: str | None = None) -> Reply:
            joined = f"{lead} {display}".strip()
            said = None if spoken is None else f"{for_ear(lead)} {spoken}".strip()
            return Reply(joined, path, llm_ms, tool_ms, said)

        # The gate is priced here, after the model has chosen, because only now
        # is there a cost on being wrong.
        if self.gate.calibrated and (conf or 0.0) < self.gate.threshold("destructive"):
            return reply("I think you asked me to delete something, but I'm not sure "
                         "I heard it right. Say it again.", "refused_destructive")

        t = time.perf_counter()
        p = self.preview(name, args)
        tool_ms.append((time.perf_counter() - t) * 1000)
        log.info("preview %s -> %s", name, p if isinstance(p, str) else p.display)

        if isinstance(p, str):
            return reply("Sorry, I couldn't check that.", "failed")
        if p.empty:
            return reply(sentence(p.display), "nothing")
        self.pending = Proposal(name, dict(args), self.clock())
        return reply(f"{sentence(p.display)} Say confirm.", "proposed",
                     f"{sentence(p.spoken)} Say confirm.")

    def _resolve(self, text: str, conf: float | None) -> Reply:
        """Every way out of here except one explicit yes leaves things alone."""
        p, self.pending = self.pending, None  # single use, cleared before anything can fail
        assert p is not None
        word = _words(text)

        if self.clock() - p.made_at > CONFIRM_TTL:
            return Reply("That took too long, so I cancelled it.", "expired")
        if word in CANCEL_WORDS:
            return Reply("Cancelled.", "cancelled")
        if word not in CONFIRM_WORDS:
            return Reply("That wasn't a confirmation, so I cancelled it.", "cancelled")
        if self.gate.calibrated and (conf or 0.0) < self.gate.threshold("safe"):
            return Reply("I didn't hear that clearly enough to confirm. Cancelled.", "cancelled")

        t = time.perf_counter()
        result = self.run(p.name, p.args)
        tool_ms = [(time.perf_counter() - t) * 1000]
        log.info("tool %s -> %s", p.name, result)
        if not tools.ok(result):
            return Reply("Sorry, that didn't work.", "failed", [], tool_ms)
        return Reply(sentence(result), "confirmed", [], tool_ms)

    # ------------------------------------------------------------ the loop

    def _handle(self, text: str, conf: float | None) -> Reply:
        """One request, as many tool calls as it needs, and one reply.

        A single action still costs exactly one model call. A request with
        more than one step keeps going until each step has run. The model is
        only asked to phrase something when a tool's output isn't already a
        sentence.
        """
        messages: list[dict[str, Any]] = [{"role": "system", "content": SYSTEM},
                                          {"role": "user", "content": text}]
        llm_ms: list[float] = []
        tool_ms: list[float] = []
        succeeded: set[str] = set()
        failures: dict[tuple[str, str], int] = {}
        ran: set[tuple[str, str]] = set()  # (tool, args) already done in this request
        spoken: list[str] = []  # one sentence per finished step, in order
        want = expected_steps(text)
        steps = 0
        needs_model = False  # a step whose raw output isn't fit to read aloud

        def reply(said: str, path: str) -> Reply:
            return Reply(said, path, llm_ms, tool_ms)

        for _ in range(MAX_ROUNDS):
            t = time.perf_counter()
            r = self.llm.chat.completions.create(model=self.model, messages=messages,
                                                 tools=tools.TOOLS, max_tokens=400,
                                                 temperature=config.TEMP)
            llm_ms.append((time.perf_counter() - t) * 1000)
            m = r.choices[0].message
            content = (m.content or "").strip()

            if not m.tool_calls:
                if spoken:
                    # The model stopped partway. Say what the tools actually did,
                    # plus its own sentence only when a step needed phrasing and
                    # the sentence claims nothing no tool did.
                    extra = ([content] if needs_model and content
                             and not unbacked_claim(content, succeeded) else [])
                    return reply(" ".join(spoken + extra), "multi")
                if not content:
                    break  # at temperature 0 the same request returns the same nothing
                if unbacked_claim(content, succeeded):
                    return reply(DIDNT_MANAGE, "caught_claim")
                return reply(content, "model")

            messages.append({"role": "assistant", "content": m.content or "",
                             "tool_calls": [tc.model_dump() for tc in m.tool_calls]})

            names: list[str] = []
            round_ok, stuck, new_steps = True, None, 0
            for tc in m.tool_calls:
                t = time.perf_counter()
                name = tc.function.name
                names.append(name)
                repeat = False
                try:
                    args = json.loads(tc.function.arguments)
                except json.JSONDecodeError:
                    args = {}
                    result = tools.fail("malformed_json", "Arguments were not valid JSON.",
                                        "Send the arguments as a JSON object.")
                else:
                    err = tools.validate(name, args)
                    if err:
                        result = tools.fail("invalid_arguments", err, "Call the tool again "
                                            "using only the allowed arguments.")
                    elif _key(name, args) in ran:
                        # Asked to keep going, a small model sometimes repeats the
                        # step it just took. Running it twice would say it twice.
                        result, repeat = "already done", True
                    elif tools.risk_of(name) == "destructive":
                        return self._propose(name, args, conf, spoken, llm_ms, tool_ms)
                    else:
                        result = self.run(name, args)
                tool_ms.append((time.perf_counter() - t) * 1000)
                log.info("tool %s -> %s", name, result)
                messages.append({"role": "tool", "tool_call_id": tc.id, "content": result})

                if repeat:
                    continue
                if tools.ok(result):
                    ran.add(_key(name, args))
                    succeeded.add(name)
                    steps += 1
                    new_steps += 1
                    if name in tools.ACTIONS:
                        spoken.append(tools.confirm(name, args))
                    elif name in tools.SPEAKABLE:
                        spoken.append(sentence(result))
                    else:
                        needs_model = True
                else:
                    round_ok = False
                    k = _key(name, args)
                    failures[k] = failures.get(k, 0) + 1
                    if failures[k] >= 2:
                        stuck = json.loads(result).get("message", "")

            if stuck is not None:  # same call, same failure, twice: retrying won't help
                lead = (" ".join([*spoken, "Sorry, I couldn't do the rest."]) if spoken
                        else "Sorry, I couldn't do that.")
                return reply(f"{lead} {stuck}", "stuck")

            if round_ok and new_steps == 0 and spoken:
                return reply(" ".join(spoken), "multi")  # only repeats: nothing left

            if round_ok and steps >= want and not needs_model:
                if want == 1 and all(n in tools.ACTIONS for n in names):
                    path = "fast"
                elif want == 1 and all(n in tools.SPEAKABLE for n in names):
                    path = "tool"
                else:
                    path = "multi"
                return reply(" ".join(spoken), path)

        if spoken:
            return reply(" ".join([*spoken, "I couldn't do the rest."]), "partial")
        return reply(CANT, "failed")
