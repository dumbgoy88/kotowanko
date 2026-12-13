"""Standalone worker scripts.

These files run inside *other* Python environments (the user's existing
faster-whisper / ReazonSpeech venvs), so they may import only the standard
library, numpy, ``_proto`` and the engine package they wrap — never kotowanko.
"""
