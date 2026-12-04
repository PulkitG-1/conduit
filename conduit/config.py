"""Models, paths and the few numbers that aren't measured elsewhere.

Nothing here opens a device or a connection, so anything may import it.
"""

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# Speech recognition
ASR_MODEL = "mlx-community/whisper-small-mlx"
# The prompt is part of the calibration. avg_logprob depends on what the decoder
# was primed with, so gate.json records this exact string and the agent refuses
# a gate fitted under a different one. Change it, then rerun evals/calibrate.py.
ASR_PROMPT = (
    "Voice commands for a Mac: open Spotify, open Notes, play the music, "
    "pause, next song, what's playing, what's on my calendar, "
    "what's in my clipboard, what files are in my downloads, open Chrome, "
    "trash the screenshots in my downloads, confirm, cancel."
)
RATE = 16_000  # Hz, what Whisper expects
MIN_SECONDS = 0.3  # shorter key presses are taps, not speech

# Decisions
LLM_MODEL = "qwen2.5:3b"
LLM_URL = "http://localhost:11434"
TEMP = 0  # at temperature 0 the same request gets the same answer; evals rely on it

# Speech output
TTS_MODEL = ROOT / "kokoro-v1.0.onnx"
TTS_VOICES = ROOT / "voices-v1.0.bin"
VOICE = "af_heart"

# Files the agent writes. All live beside the package, wherever it's run from.
RECORDINGS = ROOT / "recordings"  # every turn's audio, for labelling later
TTS_CACHE = ROOT / "tts_cache"  # one wav per sentence ever spoken
TURNS = ROOT / "turns.jsonl"  # one line of timings per turn
GATE_FILE = ROOT / "gate.json"  # the calibration, written by evals/calibrate.py

# Answering from documents

DOCS_DIR = Path(os.environ.get("CONDUIT_DOCS", ROOT / "docs"))  # what search_docs searches
EMBED_MODEL = "nomic-embed-text"  # local, via Ollama: `ollama pull nomic-embed-text`
EMBED_CACHE = ROOT / "embed_cache.json"  # document vectors by content hash
DOCS_GATE_FILE = ROOT / "docs_gate.json"  # abstention threshold, written by evals/rag_eval.py
