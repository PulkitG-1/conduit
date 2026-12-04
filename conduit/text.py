"""Text for the screen and text for the ear are not the same thing.

A reply is printed as written and spoken after ``for_ear``. A filename such as
"Screenshot 2026-12-04 at 11.00.00.png" is the right thing to show and the
wrong thing to say: it takes seconds to synthesise and nobody can check it by
ear. Speech is also split into sentences, so each is cached and played on its
own; "Opened Spotify. Playing." is two cache hits, not one miss.
"""

import re

_EXTENSION = re.compile(
    r"\.(?:pdf|png|jpe?g|gif|heic|webp|zip|dmg|gz|tar|docx?|xlsx?|pptx?|txt|csv|"
    r"md|json|mov|mp4|mp3|m4a|wav)\b",
    re.IGNORECASE,
)
# macOS names screenshots "Screenshot 2026-12-04 at 11.00.00" (older: "Screen Shot", 12-hour).
_SCREENSHOT = re.compile(r"Screen ?shot \d{4}-\d{2}-\d{2} at \d{1,2}\.\d{2}\.\d{2}(?: [AP]M)?",
                         re.IGNORECASE)
_CITATION = re.compile(r"\s*\[\d+(?:\s*,\s*\d+)*\]")
_SENTENCE_END = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'])")


def sentence(s: str) -> str:
    """Capitalised and terminated, without touching anything else."""
    s = s.strip()
    if not s:
        return s
    return s[:1].upper() + s[1:] + ("" if s.endswith((".", "!", "?")) else ".")


def for_ear(text: str) -> str:
    """The version of ``text`` worth saying out loud: no file names, no citation marks."""
    text = _SCREENSHOT.sub("a screenshot", text)
    text = _CITATION.sub("", text)
    return _EXTENSION.sub("", text)


def split_sentences(text: str) -> list[str]:
    """Split where a sentence ends and the next begins.

    Dots inside a token ("notes.pdf", "11.00.00") are not followed by a space
    and a capital, so they stay where they are.
    """
    return [part for part in (p.strip() for p in _SENTENCE_END.split(text.strip())) if part]
