"""Themes: soft pink/lavender early-2000s freeware charm, kept legible."""

from __future__ import annotations

from PySide6.QtGui import QColor, QFont, QPalette
from PySide6.QtWidgets import QApplication

THEMES = {
    "light": {
        "window": "#fbf7fb", "base": "#ffffff", "alt": "#f6eef8", "text": "#2b2230", "muted": "#7a6b80",
        "accent": "#e46fa8", "accent2": "#9b87d6", "border": "#e3d3ea", "highlight": "#f5c6de",
        "hl_text": "#2b2230", "flag": "#fff1d6", "approved": "#e3f5e6", "edited": "#eef0ff", "button": "#fdf1f7",
    },
    "dark": {
        "window": "#221d27", "base": "#1a161e", "alt": "#2a2430", "text": "#f1e9f4", "muted": "#b3a3ba",
        "accent": "#f08cbd", "accent2": "#b6a4f0", "border": "#41364a", "highlight": "#6b3c5a",
        "hl_text": "#ffffff", "flag": "#4a3b22", "approved": "#23402a", "edited": "#2d2f52", "button": "#2f2735",
    },
    "retro": {  # beige-box freeware look
        "window": "#ece4d4", "base": "#fffdf6", "alt": "#f4eddc", "text": "#1f1a14", "muted": "#6e6352",
        "accent": "#d0508c", "accent2": "#6a5acd", "border": "#a89c86", "highlight": "#c9d7f2",
        "hl_text": "#1f1a14", "flag": "#fff0b8", "approved": "#d9f0d2", "edited": "#e2e6ff", "button": "#e6dcc8",
    },
}


def colors(name: str) -> dict:
    return dict(THEMES.get(name, THEMES["light"]))  # a copy: the window updates its colours in place


def apply_theme(app: QApplication, name: str = "light", font_scale: float = 1.0) -> dict:
    c = colors(name)
    app.setStyle("Fusion")
    pal = QPalette()
    pal.setColor(QPalette.Window, QColor(c["window"]))
    pal.setColor(QPalette.WindowText, QColor(c["text"]))
    pal.setColor(QPalette.Base, QColor(c["base"]))
    pal.setColor(QPalette.AlternateBase, QColor(c["alt"]))
    pal.setColor(QPalette.Text, QColor(c["text"]))
    pal.setColor(QPalette.Button, QColor(c["button"]))
    pal.setColor(QPalette.ButtonText, QColor(c["text"]))
    pal.setColor(QPalette.Highlight, QColor(c["highlight"]))
    pal.setColor(QPalette.HighlightedText, QColor(c["hl_text"]))
    pal.setColor(QPalette.ToolTipBase, QColor(c["base"]))
    pal.setColor(QPalette.ToolTipText, QColor(c["text"]))
    pal.setColor(QPalette.PlaceholderText, QColor(c["muted"]))
    pal.setColor(QPalette.Link, QColor(c["accent2"]))
    app.setPalette(pal)
    font = QFont()
    font.setFamilies(["Noto Sans CJK JP", "Noto Sans JP", "Source Han Sans JP", "IPAexGothic", "sans-serif"])
    font.setPointSizeF(10.0 * font_scale)
    app.setFont(font)
    radius = "2px" if name == "retro" else "6px"
    app.setStyleSheet(f"""
        QPushButton {{ padding: 4px 12px; border: 1px solid {c['border']}; border-radius: {radius};
                      background: {c['button']}; }}
        QPushButton:checked {{ background: {c['highlight']}; color: {c['hl_text']}; }}
        QPushButton#small {{ padding: 4px 8px; }}
        QPushButton#chip {{ padding: 2px 6px; background: {c['base']}; }}
        QPushButton#chip:flat {{ border-color: transparent; background: transparent; }}
        QPushButton:disabled {{ color: {c['muted']}; }}
        QPushButton:hover {{ border-color: {c['accent']}; }}
        QPushButton:focus {{ border: 2px solid {c['accent2']}; }}
        QPushButton#primary {{ background: {c['accent']}; color: white; border-color: {c['accent']};
                               font-weight: bold; }}
        QPushButton#primary:disabled {{ background: {c['border']}; color: {c['muted']}; }}
        QListView, QTableView, QTextBrowser {{ border: 1px solid {c['border']}; border-radius: {radius};
                                               outline: 0; }}
        QTextBrowser#quiet {{ border: none; background: transparent; }}
        QListWidget#nav {{ background: {c['alt']}; border: none; border-radius: 0; border-right: 1px solid {c['border']};
                           padding-top: 6px; }}
        QListWidget#nav::item {{ padding: 8px 12px; border-radius: {radius}; margin: 1px 6px; }}
        QListWidget#nav::item:selected {{ background: {c['highlight']}; color: {c['hl_text']}; }}
        QProgressBar {{ border: 1px solid {c['border']}; border-radius: {radius}; text-align: center;
                        background: {c['base']}; height: 14px; }}
        QProgressBar::chunk {{ background: {c['accent2']}; border-radius: {radius}; }}
        QLabel#title {{ font-size: {int(20 * font_scale)}px; font-weight: bold; color: {c['accent']}; }}
        QLabel#muted {{ color: {c['muted']}; }}
        QGroupBox {{ border: 1px solid {c['border']}; border-radius: {radius}; margin-top: 10px; padding-top: 6px; }}
        QGroupBox::title {{ subcontrol-origin: margin; left: 8px; color: {c['accent2']}; }}
        QTableView {{ gridline-color: {c['border']}; selection-background-color: {c['highlight']};
                      selection-color: {c['hl_text']}; }}
        QHeaderView::section {{ background: {c['alt']}; border: none; border-bottom: 1px solid {c['border']};
                                padding: 4px; }}
        QPlainTextEdit, QLineEdit {{ border: 1px solid {c['border']}; border-radius: {radius};
                                                padding: 3px; background: {c['base']}; }}
        QPlainTextEdit:focus, QLineEdit:focus {{ border: 2px solid {c['accent2']}; }}
    """)
    return c
