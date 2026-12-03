"""Stand-ins for the model and the Mac, so the agent can be tested with nothing running."""

from __future__ import annotations

import json
import types
from typing import Any

from conduit import tools
from conduit.gate import Gate

# Thresholds chosen to sit either side of the confidences the tests use.
TEST_GATE = Gate({"features": [], "mean": [], "std": [], "w": [], "b": 0.0,
                  "threshold": 0.80, "thresholds": {"safe": 0.50, "destructive": 0.80}})


class Call:
    """Quacks like an OpenAI tool call."""

    _n = 0

    def __init__(self, tool: str, raw: str | None = None, **args: Any) -> None:
        Call._n += 1
        self.id = f"call_{Call._n}"
        self.function = types.SimpleNamespace(name=tool,
                                              arguments=raw if raw is not None
                                              else json.dumps(args))

    def model_dump(self) -> dict[str, Any]:
        return {"id": self.id, "type": "function",
                "function": {"name": self.function.name,
                             "arguments": self.function.arguments}}


def says(text: str) -> types.SimpleNamespace:
    return types.SimpleNamespace(content=text, tool_calls=None)


def calls(*cs: Call) -> types.SimpleNamespace:
    return types.SimpleNamespace(content="", tool_calls=list(cs))


class Model:
    """Returns scripted responses in order, and counts how often it was asked."""

    def __init__(self, *script: types.SimpleNamespace) -> None:
        self.script, self.asked = list(script), 0
        self.chat = types.SimpleNamespace(completions=types.SimpleNamespace(create=self.create))

    def create(self, **kw: Any) -> types.SimpleNamespace:
        self.asked += 1
        if not self.script:
            raise AssertionError("the agent asked the model more times than the script allows")
        msg = self.script.pop(0)
        return types.SimpleNamespace(choices=[types.SimpleNamespace(message=msg)])


class FakeMac:
    """Tool results without touching anything. Records what actually ran."""

    def __init__(self) -> None:
        self.ran: list[tuple[str, dict[str, Any]]] = []

    def run(self, name: str, args: tools.Args) -> str:
        self.ran.append((name, dict(args)))
        if name == "open_app":
            if args["name"].lower() == "zorblax":
                return tools.fail("app_not_found", "No application named 'Zorblax' is installed.")
            return f"opened {args['name']}"
        if name == "playback":
            return f"spotify {args['action']}"
        if name == "now_playing":
            return "Blinding Lights by The Weeknd"
        if name == "list_files":
            return f"3 items in {args['folder']}. Newest is notes.pdf"
        if name == "get_clipboard":
            return "meeting moved to 4pm"
        return tools.fail("unknown_tool", name)

    def preview(self, name: str, args: tools.Args) -> tools.Preview:
        move = f"that will move 2 {args['kind']} from {args['folder']} to the Trash"
        return tools.Preview(f"{move}, starting with Screenshot 1.png", move)

    @property
    def names(self) -> list[str]:
        return [n for n, _ in self.ran]


class Clock:
    """A clock that only moves when told to."""

    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now
