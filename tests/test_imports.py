"""Importing the package must not open a device or load a model."""

from __future__ import annotations

import subprocess
import sys

HEAVY = ("sounddevice", "soundfile", "mlx_whisper", "kokoro_onnx", "openai", "pynput")
MODULES = ("conduit", "conduit.config", "conduit.text", "conduit.tools", "conduit.gate",
           "conduit.agent", "conduit.audio", "conduit.speech", "conduit.__main__")


def test_no_module_loads_hardware_or_models_at_import() -> None:
    code = (f"import sys\nfor m in {MODULES!r}: __import__(m)\n"
            f"print(sorted(m for m in {HEAVY!r} if m in sys.modules))")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                         check=True).stdout.strip()
    assert out == "[]"
