# GUI (PySide6)

`main_window.py` holds the pages (`TranscribePage` = the editor, `HomePage`, `TranslateTextPage`,
`ModelsPage`, `SettingsPage`) and the job objects; dialogs are separate files (`review_dialog.py`,
`lyric_video_dialog.py`, `video_dialog.py`, `names_dialog.py`); `segments_model.py` is the line list model,
`timeline.py` the waveform, `player.py` libmpv, `words_panel.py` the dictionary panel, `idle.py` idle shutdown,
`app.py` startup and the icon. Read only the page or dialog you are changing: `main_window.py` is large.

## Rules
- Inference, downloads and file work never run on the GUI thread: use the `*Job` QObjects / `FunctionJob` on a
  thread and signals back. Cancel via a `threading.Event` passed to the service.
- Behaviour lives in `services/`; the GUI only collects choices and shows results (the CLI must offer the same).
- Every edit goes through the project's undoable edit groups; never write segments directly.
- Anything sent to Claude/Codex needs an explicit choice and the consent tick each time.
- Shortcuts must stay IME-safe (Japanese input); Wayland is the target (mpv renders into the window there).

## Tests
`QT_QPA_PLATFORM=offscreen .venv/bin/python -m pytest tests/test_gui_smoke.py tests/test_idle.py`.
Manual scripts for real playback and pages are in `scratch/gui_*.py`. Screenshots:
`.venv/bin/python scripts/make_screenshots.py`.
