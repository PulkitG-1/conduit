"""The six things the agent can do, the schema the model sees, and what each costs.

The tool definitions below are part of the model's prompt. Changing a name or a
description changes which tool it picks for everything else, so every change is
re-run through evals/eval_tools.py before it ships.
"""

import json
import os
import subprocess
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

Args = dict[str, Any]

TOOLS: list[dict[str, Any]] = [
    {"type": "function", "function": {
        "name": "open_app",
        "description": "Open or launch an application window.",
        "parameters": {"type": "object",
                       "properties": {"name": {"type": "string"}},
                       "required": ["name"]}}},
    {"type": "function", "function": {
        "name": "playback",
        "description": "Play, pause, skip or go back a song.",
        "parameters": {"type": "object",
                       "properties": {"action": {"type": "string",
                                                 "enum": ["play", "pause", "next", "previous"]}},
                       "required": ["action"]}}},
    {"type": "function", "function": {
        "name": "now_playing",
        "description": "Name of the track currently playing.",
        "parameters": {"type": "object", "properties": {}}}},
    {"type": "function", "function": {
        "name": "get_clipboard",
        "description": "Current clipboard contents.",
        "parameters": {"type": "object", "properties": {}}}},
    {"type": "function", "function": {
        "name": "list_files",
        "description": "List files in one of the user's folders.",
        "parameters": {"type": "object",
                       "properties": {"folder": {"type": "string",
                                                 "enum": ["Downloads", "Documents", "Desktop",
                                                          "Home"]}},
                       "required": ["folder"]}}},
    {"type": "function", "function": {
        "name": "trash_files",
        "description": "Move files of one kind from a folder to the Trash.",
        "parameters": {"type": "object",
                       "properties": {
                           "folder": {"type": "string",
                                      "enum": ["Downloads", "Desktop", "Documents"]},
                           "kind": {"type": "string",
                                    "enum": ["screenshots", "images", "archives", "pdfs"]}},
                       "required": ["folder", "kind"]}}},
]

SCHEMAS: dict[str, dict[str, Any]] = {t["function"]["name"]: t["function"]["parameters"]
                                      for t in TOOLS}

# What being wrong costs. Everything is destructive unless it is named here: a tool
# added later has to be declared safe on purpose, it can't become safe by being
# forgotten.
SAFE = frozenset({"open_app", "playback", "now_playing", "get_clipboard", "list_files"})

# How a successful call is spoken without asking the model to phrase it.
ACTIONS = frozenset({"open_app", "playback"})  # a fixed confirmation ("Paused.")
SPEAKABLE = frozenset({"now_playing", "list_files"})  # the result is already a sentence


def risk_of(name: str) -> str:
    return "safe" if name in SAFE else "destructive"


def fail(error_type: str, message: str, try_instead: str | None = None) -> str:
    """A failure the model can act on, instead of a bare string."""
    out = {"ok": False, "error_type": error_type, "message": message}
    if try_instead:
        out["try_instead"] = try_instead
    return json.dumps(out)


def ok(result: str) -> bool:
    return not result.startswith('{"ok": false')


def validate(name: str, args: Any) -> str | None:
    """The schema is only a hint to the model. This is what actually enforces it.

    Returns an error the model can read, or None. Enum values are matched
    case-insensitively and rewritten to their canonical spelling in place.
    """
    schema = SCHEMAS.get(name)
    if schema is None:
        return f"unknown tool {name}"
    if not isinstance(args, dict):
        return "arguments must be an object"
    props = schema.get("properties", {})
    for key in schema.get("required", []):
        if key not in args:
            return f"missing argument '{key}'; expected: {list(props)}"
    for key, val in list(args.items()):
        if key not in props:
            return f"unexpected argument '{key}'; allowed: {list(props)}"
        allowed = props[key].get("enum")
        if allowed:
            match = next((a for a in allowed if str(a).lower() == str(val).lower()), None)
            if match is None:
                return f"'{val}' is not a valid {key}; allowed: {allowed}"
            args[key] = match
    return None


def confirm(name: str, args: Args) -> str:
    """The spoken confirmation of a successful action."""
    if name == "open_app":
        return f"Opened {args.get('name', 'it')}."
    return {"play": "Playing.", "pause": "Paused.", "next": "Next track.",
            "previous": "Previous track."}.get(args.get("action", ""), "Done.")


# ---------------------------------------------------------------- macOS


def osa(script: str) -> tuple[int, str, str]:
    p = subprocess.run(["osascript", "-e", script], capture_output=True, text=True)
    return p.returncode, (p.stdout or "").strip(), (p.stderr or "").strip()


KINDS: dict[str, Callable[[str], bool]] = {
    "screenshots": lambda n: n.lower().startswith(("screenshot", "screen shot")),
    "images": lambda n: n.lower().endswith((".png", ".jpg", ".jpeg", ".gif", ".heic")),
    "archives": lambda n: n.lower().endswith((".zip", ".tar", ".gz", ".dmg")),
    "pdfs": lambda n: n.lower().endswith(".pdf"),
}


def matching(folder: str, kind: str) -> list[str] | None:
    """Files of one kind in one folder, sorted. None if the folder can't be read."""
    path = os.path.expanduser(f"~/{folder}")
    test = KINDS[kind]
    try:
        return sorted(os.path.join(path, e.name) for e in os.scandir(path)
                      if e.is_file() and not e.name.startswith(".") and test(e.name))
    except OSError:
        return None


def to_trash(paths: list[str]) -> tuple[int, str]:
    """Finder's delete, which moves to the Trash. Not rm: recoverable on purpose."""
    items = ", ".join('POSIX file "{}"'.format(p.replace("\\", "\\\\").replace('"', '\\"'))
                      for p in paths)
    code, _, err = osa(f'tell application "Finder" to delete {{{items}}}')
    return code, err


# ---------------------------------------------------------------- running


def run(name: str, args: Args) -> str:
    """Execute a validated call. Returns its result, or a ``fail()`` the model can read."""
    if name == "open_app":
        p = subprocess.run(["open", "-a", args["name"]], capture_output=True, text=True)
        if p.returncode != 0:
            return fail("app_not_found", f"No application named {args['name']!r} is installed.",
                        "Tell the user it is not installed. Do not retry the same name.")
        return f"opened {args['name']}"

    if name == "playback":
        verbs = {"play": "play", "pause": "pause", "next": "next track",
                 "previous": "previous track"}
        code, _, err = osa(f'tell application "Spotify" to {verbs[args["action"]]}')
        if code != 0:
            return fail("spotify_error", err or "Spotify did not respond.",
                        "Open Spotify with open_app, then try again.")
        return f"spotify {args['action']}"

    if name == "now_playing":
        code, out, err = osa('tell application "Spotify" to (name of current track) '
                             '& " by " & (artist of current track)')
        if code != 0:
            return fail("spotify_error", err or "Spotify did not respond.",
                        "Spotify may not be open.")
        return out or "nothing playing"

    if name == "get_clipboard":
        p = subprocess.run(["pbpaste"], capture_output=True, text=True)
        return p.stdout.strip()[:500] or "clipboard is empty"

    if name == "list_files":
        folder = args.get("folder", "Home")
        path = os.path.expanduser("~" if folder == "Home" else f"~/{folder}")
        try:
            entries = [e for e in os.scandir(path) if not e.name.startswith(".")]
        except OSError as e:
            return fail("cannot_read_folder", str(e))
        if not entries:
            return f"{folder} is empty"
        newest = max(entries, key=lambda e: e.stat().st_mtime).name
        return f"{len(entries)} items in {folder}. Newest is {newest}"

    if name == "trash_files":
        paths = matching(args["folder"], args["kind"])
        if paths is None:
            return fail("cannot_read_folder", f"Could not read {args['folder']}.")
        if not paths:
            return f"there are no {args['kind']} in {args['folder']}"
        code, err = to_trash(paths)
        if code != 0:
            return fail("trash_failed", err or "Finder refused.",
                        "Tell the user it did not work. Do not retry.")
        return f"moved {len(paths)} files to the Trash"

    return fail("unknown_tool", f"There is no tool called {name!r}.")


@dataclass(frozen=True)
class Preview:
    """What a destructive call would do, before it does it.

    ``display`` names a file so the screen can be checked. ``spoken`` leaves it
    out: a filename takes seconds to synthesise and can't be checked by ear.
    """

    display: str
    spoken: str
    empty: bool = False  # nothing matched, so there is nothing to confirm


def preview(name: str, args: Args) -> Preview | str:
    """Describe a destructive call without running it. A ``fail()`` string on error."""
    if name == "trash_files":
        paths = matching(args["folder"], args["kind"])
        if paths is None:
            return fail("cannot_read_folder", f"Could not read {args['folder']}.")
        if not paths:
            none = f"there are no {args['kind']} in {args['folder']}"
            return Preview(none, none, empty=True)
        move = f"that will move {len(paths)} {args['kind']} from {args['folder']} to the Trash"
        return Preview(f"{move}, starting with {os.path.basename(paths[0])}", move)
    return fail("no_preview", f"{name!r} has no preview, so it cannot be confirmed.")
