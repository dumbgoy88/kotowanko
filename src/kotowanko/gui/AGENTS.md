# GUI (PySide6)

One file per page: `editor_page.py` (`TranscribePage`, the Transcribe & Edit workspace: layout, line editing,
timeline, review keys) with its actions in mixins — `editor_recognition.py`, `editor_translation.py`,
`editor_files.py` (open, save, export, video, Anki) — then `home_page.py`, `translate_text_page.py`,
`models_page.py`, `settings_page.py`. `main_window.py` is only the window, page stack and menu; `jobs.py` has the
QThread jobs. Dialogs: `subtitles_dialog.py` (what **Make subtitles…** asks; its `options()` go to the queue),
`review_dialog.py`, `lyric_video_dialog.py` (from Home for any song, from the editor's Export for its lines: `edited`), `video_dialog.py`, `names_dialog.py`,
`cast_dialog.py` (characters from AniList; `ask_cast` once per series before its first recognition).
Also `segments_model.py` (line list model), `timeline.py` (waveform), `player.py` (libmpv), `words_panel.py`
(dictionary), `file_picker.py`, `idle.py` (idle shutdown), `app.py` (startup, icon). Read only the files you are changing.

## Rules
- Inference, downloads and file work never run on the GUI thread: use the `*Job` QObjects / `FunctionJob` on a
  thread and signals back. Cancel via a `threading.Event` passed to the service.
- File pickers only through `file_picker.py`: Qt's own `QFileDialog.get…` functions read the listed files on the GUI
  thread, which froze the window in a cloud folder.
- Behaviour lives in `services/`; the GUI only collects choices and shows results (the CLI must offer the same).
- Every edit goes through the project's undoable edit groups; never write segments directly.
- Editor mixins are plain classes: Qt `Signal`s stay on `TranscribePage` (a QObject); put a new editor action
  in the mixin for its area.
- Anything sent to Claude/Codex needs an explicit choice and the consent tick each time.
- Shortcuts must stay IME-safe (Japanese input); Wayland is the target (mpv renders into the window there).

- Keep the editor quiet: a new action goes into the menu it belongs to (`_menu_button`) or an option strip
  (`_panel`), not a new visible button. Text whose length varies goes below the two editors, so they never move.

## Tests
`QT_QPA_PLATFORM=offscreen .venv/bin/python -m pytest tests/test_gui_smoke.py tests/test_idle.py`.
Manual scripts for real playback and pages are in `scratch/gui_*.py`. Screenshots:
`.venv/bin/python scripts/make_screenshots.py`.
