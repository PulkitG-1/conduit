"""The agent loop, driven by a scripted model. No audio, no Ollama, no macOS.

Two properties are protected here, and they pull against each other:

  A single command costs exactly one model call. The reply is built from what
  the tool returned instead of asking the model to phrase it, which is most of
  why an action answers in under a second.

  A request with more than one step runs every step. Before this, the fast path
  returned after the first action, so "open Spotify and play something" opened
  Spotify and silently dropped the rest.
"""

from __future__ import annotations

import pytest
from fakes import TEST_GATE, Call, FakeMac, Model, calls, says

from conduit import retrieval
from conduit.agent import Agent, Reply, expected_steps, unbacked_claim


@pytest.fixture
def mac() -> FakeMac:
    return FakeMac()


@pytest.fixture
def turn(mac: FakeMac):
    """Run one request against a scripted model. Returns (reply, model, agent)."""

    def go(text: str, *script, conf: float = 0.95) -> tuple[Reply, Model, Agent]:
        model = Model(*script)
        agent = Agent(model, TEST_GATE, run=mac.run, preview=mac.preview)
        return agent.respond(text, conf), model, agent

    return go


@pytest.mark.parametrize(("text", "n"), [
    ("open Spotify", 1),
    ("open Spotify and play some music", 2),
    ("open Notes and then play music", 2),
    ("pause, then skip", 2),
    ("open Notes and Chrome and Safari", 3),
    ("what's in my clipboard", 1),
])
def test_counts_steps_from_joiners(text: str, n: int) -> None:
    assert expected_steps(text) == n


class TestSingleCommandsKeepTheFastPath:
    def test_one_action_one_model_call(self, turn) -> None:
        reply, model, _ = turn("open Notes", calls(Call("open_app", name="Notes")))
        assert model.asked == 1
        assert (reply.text, reply.path) == ("Opened Notes.", "fast")

    def test_a_query_whose_result_is_a_sentence_is_one_call(self, turn) -> None:
        reply, model, _ = turn("what's playing", calls(Call("now_playing")))
        assert model.asked == 1 and reply.path == "tool"
        assert reply.text == "Blinding Lights by The Weeknd."

    def test_raw_clipboard_text_goes_back_to_the_model(self, turn) -> None:
        reply, model, _ = turn("what's in my clipboard", calls(Call("get_clipboard")),
                               says("Your clipboard says the meeting moved to 4pm."))
        assert model.asked == 2 and reply.path == "model"


class TestCompoundRequestsRunEveryStep:
    def test_both_steps_run_in_order_and_are_spoken(self, turn, mac) -> None:
        reply, model, _ = turn("open Spotify and play some music",
                               calls(Call("open_app", name="Spotify")),
                               calls(Call("playback", action="play")))
        assert mac.names == ["open_app", "playback"]
        assert reply.text == "Opened Spotify. Playing."
        assert model.asked == 2 and reply.path == "multi"  # no summarising call

    def test_both_at_once_costs_one_call(self, turn, mac) -> None:
        _, model, _ = turn("open Spotify and play some music",
                           calls(Call("open_app", name="Spotify"),
                                 Call("playback", action="play")))
        assert model.asked == 1 and len(mac.ran) == 2

    def test_three_steps_three_sentences(self, turn) -> None:
        reply, _, _ = turn("open Notes and Chrome and Safari",
                           calls(Call("open_app", name="Notes")),
                           calls(Call("open_app", name="Chrome")),
                           calls(Call("open_app", name="Safari")))
        assert reply.text == "Opened Notes. Opened Chrome. Opened Safari."

    def test_an_action_and_a_query_mix(self, turn) -> None:
        reply, _, _ = turn("open Chrome and tell me what's in my downloads",
                           calls(Call("open_app", name="Chrome")),
                           calls(Call("list_files", folder="Downloads")))
        assert reply.text == "Opened Chrome. 3 items in Downloads. Newest is notes.pdf."
        assert reply.speech == "Opened Chrome. 3 items in Downloads. Newest is notes."


class TestNothingIsClaimedThatDidntHappen:
    def test_the_model_stopping_early_runs_and_says_nothing_more(self, turn, mac) -> None:
        reply, _, _ = turn("open Spotify and play some music",
                           calls(Call("open_app", name="Spotify")),
                           says("Done! Spotify is open and playing your music."))
        assert mac.ran == [("open_app", {"name": "Spotify"})]
        assert reply.text == "Opened Spotify."

    def test_the_same_failure_twice_ends_the_turn(self, turn) -> None:
        reply, _, _ = turn("open Zorblax and play music",
                           calls(Call("open_app", name="Zorblax")),
                           calls(Call("open_app", name="Zorblax")))
        assert reply.path == "stuck" and "Zorblax" in reply.text

    def test_a_claim_with_no_tool_behind_it_is_caught(self, turn) -> None:
        reply, _, _ = turn("what's playing", says("Now playing Blinding Lights."))
        assert reply.path == "caught_claim"

    def test_nothing_to_do_gets_the_honest_fallback(self, turn) -> None:
        reply, _, _ = turn("make me a sandwich", says(""))
        assert (reply.text, reply.path) == ("Sorry, I can't do that yet.", "failed")

    def test_unbacked_claim(self) -> None:
        assert unbacked_claim("I opened Notes", set())
        assert not unbacked_claim("I opened Notes", {"open_app"})
        assert not unbacked_claim("Your clipboard is empty", set())


class TestOvercountingCostsACallNeverARepeat:
    def test_a_repeated_step_is_not_run_or_said_twice(self, turn, mac) -> None:
        reply, _, _ = turn("play some rock and roll",
                           calls(Call("playback", action="play")),
                           calls(Call("playback", action="play")))
        assert mac.ran == [("playback", {"action": "play"})]
        assert reply.text == "Playing."

    def test_a_joiner_that_wasnt_a_second_request(self, turn) -> None:
        reply, model, _ = turn("play some rock and roll",
                               calls(Call("playback", action="play")), says(""))
        assert reply.text == "Playing." and model.asked == 2


class TestBadToolCallsAreCorrectedNotRun:
    def test_an_invalid_argument_goes_back_to_the_model(self, turn, mac) -> None:
        reply, model, _ = turn("play something",
                               calls(Call("playback", action="shuffle")),
                               calls(Call("playback", action="play")))
        assert mac.ran == [("playback", {"action": "play"})]
        assert model.asked == 2 and reply.text == "Playing."

    def test_malformed_json_goes_back_to_the_model(self, turn, mac) -> None:
        reply, _, _ = turn("pause", calls(Call("playback", raw="{action: pause")),
                           calls(Call("playback", action="pause")))
        assert mac.names == ["playback"] and reply.text == "Paused."

    def test_enum_case_is_normalised(self, turn, mac) -> None:
        turn("what's in my downloads", calls(Call("list_files", folder="downloads")))
        assert mac.ran == [("list_files", {"folder": "Downloads"})]


class TestADestructiveStepMidRequestStillStops:
    TEXT = "pause the music and trash the screenshots in my downloads"

    def script(self):
        return (calls(Call("playback", action="pause")),
                calls(Call("trash_files", folder="Downloads", kind="screenshots")))

    def test_the_pause_runs_the_trash_waits(self, turn, mac) -> None:
        reply, _, agent = turn(self.TEXT, *self.script())
        assert mac.ran == [("playback", {"action": "pause"})]
        assert agent.pending is not None and agent.pending.name == "trash_files"
        assert reply.text.startswith("Paused. That will move 2 screenshots")
        assert reply.text.endswith("Say confirm.")

    def test_the_filename_is_shown_but_not_said(self, turn) -> None:
        reply, _, _ = turn(self.TEXT, *self.script())
        assert "Screenshot 1.png" in reply.text
        assert "Screenshot" not in reply.speech
        assert reply.speech == ("Paused. That will move 2 screenshots from Downloads "
                                "to the Trash. Say confirm.")

    def test_heard_too_poorly_is_refused_with_nothing_armed(self, turn) -> None:
        reply, _, agent = turn(self.TEXT, *self.script(), conf=0.60)
        assert agent.pending is None and reply.path == "refused_destructive"
        assert reply.text.startswith("Paused.")  # the step that ran is still reported


def test_timings_are_reported_per_call(turn) -> None:
    reply, _, _ = turn("open Spotify and play some music",
                       calls(Call("open_app", name="Spotify")),
                       calls(Call("playback", action="play")))
    assert len(reply.llm_ms) == 2 and len(reply.tool_ms) == 2
    assert all(ms >= 0 for ms in reply.llm_ms + reply.tool_ms)


def passage(section: str, text: str) -> retrieval.Hit:
    return retrieval.Hit(retrieval.Chunk("x:0", "ENGINEERING.md", section, text), 1.0, 0.7)


HITS = [passage("Choosing the model", "The 1.5b model overfit the prompt."),
        passage("Latency", "A simple command answers in 875 ms.")]


class FakeDocs:
    """A router with its answers fixed: questions with "why"/"how fast" are about the docs."""

    def __init__(self, answerable: bool = True) -> None:
        self.answerable, self.asked = answerable, list[str]()

    def lookup(self, text: str) -> retrieval.Found | None:
        self.asked.append(text)
        if not text.startswith(("why", "how fast", "which vector")):
            return None
        return retrieval.Found(HITS, 0.1, self.answerable)


@pytest.fixture
def ask(mac: FakeMac):
    def go(text: str, *script, docs: FakeDocs | None = None) -> tuple[Reply, Model, Agent]:
        model = Model(*script)
        agent = Agent(model, TEST_GATE, run=mac.run, preview=mac.preview,
                      docs=docs or FakeDocs())
        return agent.respond(text, 0.95), model, agent

    return go


class TestAnsweringFromDocuments:
    """Questions about the user's documents never reach the tool loop."""

    def test_a_cited_answer_is_said_without_its_citation(self, ask, mac) -> None:
        reply, model, _ = ask("why not the smallest model", says("It overfit the prompt [1]."))
        assert model.asked == 1 and mac.ran == []
        assert (reply.text, reply.path) == ("It overfit the prompt [1].", "docs")
        assert reply.speech == "It overfit the prompt."

    def test_the_model_sees_the_passages_and_no_tools(self, ask) -> None:
        seen = {}
        model = Model(says("About 875 ms [2]."))
        create = model.create

        def spy(**kw):
            seen.update(kw)
            return create(**kw)

        model.chat.completions.create = spy
        Agent(model, TEST_GATE, docs=FakeDocs()).respond("how fast is a command", 0.95)
        assert "tools" not in seen
        assert "[2] (ENGINEERING.md > Latency)" in seen["messages"][-1]["content"]

    def test_an_uncited_answer_is_not_trusted(self, ask) -> None:
        reply, _, _ = ask("why not the smallest model",
                          says("Smaller models are usually less accurate."))
        assert (reply.text, reply.path) == (retrieval.NOT_FOUND, "docs_abstain")

    def test_citing_a_passage_that_was_never_given_is_not_trusted(self, ask) -> None:
        reply, _, _ = ask("how fast is it", says("About 875 ms [3]."))
        assert reply.path == "docs_abstain"

    def test_the_model_saying_the_passages_dont_answer_is_an_abstention(self, ask) -> None:
        reply, _, _ = ask("which vector database", says(retrieval.NO_ANSWER))
        assert (reply.text, reply.path) == (retrieval.NOT_FOUND, "docs_abstain")

    def test_nothing_close_enough_costs_no_model_call(self, ask) -> None:
        reply, model, _ = ask("which vector database", docs=FakeDocs(answerable=False))
        assert model.asked == 0
        assert (reply.text, reply.path) == (retrieval.NOT_FOUND, "docs_abstain")

    def test_commands_still_go_to_the_tools(self, ask, mac) -> None:
        reply, model, _ = ask("open Notes", calls(Call("open_app", name="Notes")))
        assert (reply.text, reply.path, model.asked) == ("Opened Notes.", "fast", 1)

    def test_a_pending_confirmation_is_never_routed(self, mac) -> None:
        docs = FakeDocs()
        agent = Agent(Model(calls(Call("trash_files", folder="Downloads", kind="screenshots"))),
                      TEST_GATE, run=mac.run, preview=mac.preview, docs=docs)
        agent.respond("trash the screenshots in my downloads", 0.95)
        assert agent.respond("why", 0.95).path != "docs"
        assert docs.asked == ["trash the screenshots in my downloads"]
