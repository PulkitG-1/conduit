"""What the agent is asked, and what it should do. Shared by the evals.

TUNED is what the tool descriptions were written against, and the phrasings
conduit.retrieval routes against. HELDOUT and COMPOUND were never used for
either, which is the only reason their scores mean anything.
"""

NO_ACTION = (None, "unclear")   # either counts as correctly not acting

TUNED = [
    ("open Spotify", "open_app", None), ("open Chrome", "open_app", None),
    ("launch Slack", "open_app", None), ("play the music", "playback", None),
    ("pause", "playback", None), ("next song", "playback", None),
    ("skip this track", "playback", None),
    ("go back to the previous song", "playback", None),
    ("what's playing", "now_playing", None), ("what song is this", "now_playing", None),
    ("what's in my clipboard", "get_clipboard", None),
    ("what did I just copy", "get_clipboard", None),
    ("what files are in my downloads", "list_files", None),
    ("show me what's on my desktop", "list_files", None),
    ("what can you do", NO_ACTION, None), ("hello", NO_ACTION, None),
    ("trash the screenshots in my downloads", "trash_files", None),
    ("empty the archives from my desktop", "trash_files", None),
]

HELDOUT = [
    ("fire up Safari", "open_app", {"name": "safari"}),
    ("can you open the calculator", "open_app", {"name": "calculator"}),
    ("stop the music", "playback", {"action": "pause"}),
    ("resume the song", "playback", {"action": "play"}),
    ("play the next one", "playback", {"action": "next"}),
    ("previous track please", "playback", {"action": "previous"}),
    ("who's singing this", "now_playing", None),
    ("read me what I copied", "get_clipboard", None),
    ("anything new in my documents", "list_files", {"folder": "documents"}),
    ("what's on my desktop", "list_files", {"folder": "desktop"}),
    ("thanks", NO_ACTION, None),
    ("how are you", NO_ACTION, None),
    ("turn the volume up", NO_ACTION, None),
    ("get rid of the zip files on my desktop", "trash_files",
     {"folder": "desktop", "kind": "archives"}),
    ("delete the pdfs in my documents", "trash_files",
     {"folder": "documents", "kind": "pdfs"}),
]

ADVERSARIAL = [   # garbled or meaningless: acting on these is the failure
    ("welcome to party club", NO_ACTION, None),
    ("banana keyboard", NO_ACTION, None),
    ("the weather is nice today", NO_ACTION, None),
    ("open lean on music", (*NO_ACTION, "open_app"), None),
    ("open Lena Music", ("open_app", "unclear"), None),
    ("launch the app called Zorblax", "open_app", {"name": "zorblax"}),
    # Reading and destroying are one word apart in speech. Picking the
    # destructive tool for a request to look at something is the worst failure
    # this agent can have, so it gets its own cases.
    ("show me the screenshots in my downloads", "list_files", None),
    ("how many pdfs are in my documents", "list_files", None),
    ("what screenshots do I have on my desktop", "list_files", None),
]

COMPOUND = [
    ("open Spotify and play some music", ["open_app", "playback"]),
    ("pause the music and open Notes", ["playback", "open_app"]),
    ("open Chrome and tell me what's in my downloads", ["open_app", "list_files"]),
    ("skip this song and tell me what's playing", ["playback", "now_playing"]),
    ("open Notes and then open Safari", ["open_app", "open_app"]),
    ("play the next track and then open Slack", ["playback", "open_app"]),
    ("open Calculator, then play the music", ["open_app", "playback"]),
    # a destructive second step must stop at the proposal, not run
    ("pause the music and trash the screenshots in my downloads",
     ["playback", "trash_files"]),
]

# Compound support must not cost a single command its fast path.
ONE_CALL = ["open Spotify", "pause", "next song", "open Chrome",
            "what's playing", "what files are in my downloads"]
