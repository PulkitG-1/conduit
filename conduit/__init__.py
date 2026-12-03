"""Conduit: a voice agent for macOS that runs on-device and knows when not to act.

    python -m conduit          hold right Option to talk

Importing the package touches no hardware: the microphone, the speech models and
the hotkey are created in ``conduit.__main__.main`` and nowhere else.
"""
