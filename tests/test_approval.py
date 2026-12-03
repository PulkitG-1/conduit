"""The confirmation flow for destructive tools.

These use the real ``tools.preview`` and ``tools.run``; only the two functions
that read the disk and call Finder are replaced. The question every test asks:
under what conditions do files actually reach the Trash?
"""

from __future__ import annotations

import pytest
from fakes import TEST_GATE, Call, Clock, Model, calls

from conduit import tools
from conduit.agent import CONFIRM_TTL, Agent

FILES = [f"/Users/x/Downloads/Screenshot {i}.png" for i in range(1, 13)]
ARGS = {"folder": "Downloads", "kind": "screenshots"}


@pytest.fixture
def trashed(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Every path that reached the Trash."""
    out: list[str] = []

    def to_trash(paths: list[str]) -> tuple[int, str]:
        out.extend(paths)
        return 0, ""

    monkeypatch.setattr(tools, "to_trash", to_trash)
    monkeypatch.setattr(tools, "matching",
                        lambda folder, kind: list(FILES) if kind == "screenshots" else [])
    return out


@pytest.fixture
def clock() -> Clock:
    return Clock()


def offer(clock: Clock, conf: float | None = 0.95, args: dict | None = None) -> tuple[Agent, str]:
    """An agent asked to trash something. Returns it and what it said."""
    model = Model(calls(Call("trash_files", **(args or ARGS))))
    agent = Agent(model, TEST_GATE, clock=clock)
    reply = agent.respond("trash the screenshots in my downloads", conf)
    return agent, reply.path


@pytest.mark.parametrize(("tool", "risk"), [
    ("open_app", "safe"),
    ("list_files", "safe"),
    ("trash_files", "destructive"),
    # An UNLISTED tool is destructive, so a tool added later cannot become safe
    # by being forgotten.
    ("send_all_my_money", "destructive"),
])
def test_risk_tiers(tool: str, risk: str) -> None:
    assert tools.risk_of(tool) == risk


class TestProposing:
    def test_proposing_trashes_nothing_and_waits(self, trashed, clock) -> None:
        agent, path = offer(clock)
        assert not trashed
        assert agent.pending is not None
        assert path == "proposed"

    def test_the_read_back(self, trashed, clock) -> None:
        model = Model(calls(Call("trash_files", **ARGS)))
        reply = Agent(model, TEST_GATE, clock=clock).respond("trash the screenshots", 0.95)
        assert "12" in reply.text  # how many
        assert "Screenshot 1.png" in reply.text  # one of them, on screen
        assert reply.text.endswith("Say confirm.")
        assert "Screenshot 1" not in reply.speech  # but not read out
        assert reply.speech == ("That will move 12 screenshots from Downloads to the Trash. "
                                "Say confirm.")

    def test_nothing_matching_means_nothing_to_confirm(self, trashed, clock) -> None:
        agent, path = offer(clock, args={"folder": "Downloads", "kind": "pdfs"})
        assert agent.pending is None and path == "nothing"
        assert not trashed

    def test_an_unreadable_folder_proposes_nothing(self, trashed, clock, monkeypatch) -> None:
        monkeypatch.setattr(tools, "matching", lambda folder, kind: None)
        agent, path = offer(clock)
        assert agent.pending is None and path == "failed"


class TestTheCommandHasToBeHeardWell:
    def test_under_the_destructive_bar_is_refused(self, trashed, clock) -> None:
        agent, path = offer(clock, conf=0.60)
        assert agent.pending is None
        assert path == "refused_destructive"
        assert not trashed

    def test_no_confidence_at_all_is_not_enough(self, trashed, clock) -> None:
        agent, _ = offer(clock, conf=None)
        assert agent.pending is None


class TestConfirming:
    def test_an_explicit_confirm_runs_it_once(self, trashed, clock) -> None:
        agent, _ = offer(clock)
        reply = agent.respond("confirm", 0.95)
        assert trashed == FILES
        assert reply.path == "confirmed"
        assert reply.text == "Moved 12 files to the Trash."
        assert agent.pending is None

    @pytest.mark.parametrize("word", ["confirmed", "go ahead", "do it", "Confirm.", "DO IT!"])
    def test_other_confirmations(self, trashed, clock, word: str) -> None:
        agent, _ = offer(clock)
        agent.respond(word, 0.95)
        assert len(trashed) == 12

    def test_confirming_costs_no_model_call(self, trashed, clock) -> None:
        agent, _ = offer(clock)
        reply = agent.respond("confirm", 0.95)  # the scripted model has nothing left
        assert reply.llm_ms == []


class TestEveryOtherAnswerLeavesTheFilesAlone:
    @pytest.mark.parametrize("word", ["cancel", "no", "stop", "never mind", "forget it"])
    def test_cancel_words(self, trashed, clock, word: str) -> None:
        agent, _ = offer(clock)
        reply = agent.respond(word, 0.95)
        assert not trashed and agent.pending is None
        assert reply.text == "Cancelled."

    @pytest.mark.parametrize("word", ["open notes", "yes", "sure", "ok", "what",
                                      "confirm the booking", ""])
    def test_anything_else(self, trashed, clock, word: str) -> None:
        agent, _ = offer(clock)
        reply = agent.respond(word, 0.95)
        assert not trashed and agent.pending is None
        assert reply.path == "cancelled"

    def test_a_confirmation_heard_badly_cancels(self, trashed, clock) -> None:
        agent, _ = offer(clock)
        reply = agent.respond("confirm", 0.40)
        assert not trashed and reply.path == "cancelled"


class TestTime:
    def test_within_the_window_is_confirmable(self, trashed, clock) -> None:
        agent, _ = offer(clock)
        clock.now += CONFIRM_TTL - 1
        agent.respond("confirm", 0.95)
        assert trashed == FILES

    def test_an_expired_proposal_is_not(self, trashed, clock) -> None:
        agent, _ = offer(clock)
        clock.now += CONFIRM_TTL + 1
        reply = agent.respond("confirm", 0.95)
        assert not trashed and reply.path == "expired"


class TestSingleUseAndExactness:
    def test_one_confirm_cannot_run_twice(self, trashed, clock) -> None:
        agent, _ = offer(clock)
        agent.respond("confirm", 0.95)
        reply = agent.respond("confirm", 0.95)
        assert reply.path == "nothing_pending"
        assert len(trashed) == 12

    @pytest.mark.parametrize("word", ["Confirm.", "go ahead", "do it"])
    def test_a_confirmation_with_nothing_waiting_never_reaches_the_model(self, word) -> None:
        model = Model()  # an empty script: any model call fails the test
        reply = Agent(model, TEST_GATE).respond(word, 0.95)
        assert reply.path == "nothing_pending" and model.asked == 0

    def test_what_runs_is_what_was_read_back(self, trashed, clock) -> None:
        agent, _ = offer(clock)
        assert agent.pending is not None
        assert agent.pending.args == ARGS
        agent.respond("confirm", 0.95)
        assert trashed == FILES

    def test_a_failed_execution_does_not_stay_armed(self, trashed, clock, monkeypatch) -> None:
        agent, _ = offer(clock)
        monkeypatch.setattr(tools, "to_trash", lambda paths: (1, "Finder refused"))
        reply = agent.respond("confirm", 0.95)
        assert agent.pending is None and reply.path == "failed"
