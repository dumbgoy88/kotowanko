"""Run with .venv/bin/python scripts/make_screenshots.py after installing UniDic.

Only imported sample text is used. Playback stays blank because the offscreen
Qt platform cannot provide libmpv's OpenGL context.
"""
import os
from pathlib import Path
from tempfile import TemporaryDirectory

OUTPUT = Path(__file__).resolve().parents[1] / "docs/screenshots"
LINES = [
    ("ハル、起きて！", "Haru, wake up!"),
    ("まだ五時だよ。", "It's only five."),
    ("海に行こうよ。", "Let's go to the beach."),
    ("今から？", "Right now?"),
    ("ミナが駅で待ってるよ。", "Mina's waiting at the station."),
    ("電車は何時？", "When's the train?"),
    ("あと十分！", "In ten minutes!"),
    ("走ろう！", "Let's run!"),
]


def capture(root):
    data = Path(os.environ.get("XDG_DATA_HOME") or Path.home() / ".local/share")
    dictionary = data / "kotowanko/dicts/unidic-3.1.0"
    # MeCab creates a missing rc file. Require an existing one for read-only use.
    if not all((dictionary / name).is_file() for name in ("sys.dic", "mecabrc")):
        raise SystemExit("Install UniDic first with kotowanko models get-unidic --yes")
    os.environ.update(HOME=str(root), QT_QPA_PLATFORM="offscreen", QT_SCALE_FACTOR="1",
                      KOTOWANKO_NO_MPV="1", KOTOWANKO_UNIDIC_DIR=str(dictionary),
                      HF_HUB_OFFLINE="1")
    for kind in ("CONFIG", "DATA", "CACHE", "STATE"):
        os.environ[f"XDG_{kind}_HOME"] = str(root / kind.lower())

    from PySide6.QtWidgets import QApplication
    from kotowanko.gui.main_window import MainWindow
    from kotowanko.gui.names_dialog import NamesDialog
    from kotowanko.gui.subtitles_dialog import SubtitlesDialog
    from kotowanko.project.store import Project
    from kotowanko.services import glossary, importer, translate

    app = QApplication([])
    app.setStyle("Fusion")
    OUTPUT.mkdir(parents=True, exist_ok=True)

    def save(widget, name):
        app.processEvents()
        if not widget.grab().save(str(OUTPUT / f"{name}.png")):
            raise RuntimeError(name)

    win = MainWindow()
    win.resize(1280, 800)
    win.show()
    save(win, "home")
    ask = SubtitlesDialog([root / f"First Train - {n:02}.mkv" for n in range(1, 7)], win.settings, win)
    ask.show()
    save(ask, "make-subtitles")
    ask.close()
    source = root / "Sample - First Train.ja.srt"
    source.write_text("".join(
        f"{i+1}\n00:00:{3*i:02},000 --> 00:00:{3*i+2:02},800\n{ja}\n\n"
        for i, (ja, _) in enumerate(LINES)), encoding="utf-8")
    project = importer.import_file(source).project
    series = "First Train (sample)"
    with Project.open(project) as p:
        glossary.set_series(p, series)
        for seg, (_, en) in zip(p.segments(), LINES, strict=True):
            translate.set_manual_translation(p, seg.id, "en", en)
    glossary.build(series, [project])
    glossary.set_entry(series, "ハル", "Haru")
    glossary.set_entry(series, "ミナ", "Mina")
    win.resize(1520, 900)
    win.open_path(project)
    win.transcribe.table.selectRow(4)
    if "unavailable" in win.transcribe.romaji_label.text():
        raise RuntimeError(win.transcribe.romaji_label.text())
    save(win, "editor")
    dialog = NamesDialog(project, win)
    dialog.resize(900, 340)
    dialog.show()
    save(dialog, "names")
    dialog.close()
    win.nav.setCurrentRow(win.stack.indexOf(win.settings_page))
    win.settings_page.theme.setCurrentIndex(win.settings_page.theme.findData("dark"))
    win.resize(1280, 800)
    save(win, "settings")
    win.close()


if __name__ == "__main__":
    with TemporaryDirectory(prefix="kotowanko-sample-") as tmp:
        capture(Path(tmp))
