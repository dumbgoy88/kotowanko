"""Click a word in the current line → offline dictionary entry, kanji breakdown and name readings."""

from __future__ import annotations

import html

from PySide6.QtCore import Qt, QUrl
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import QHBoxLayout, QLabel, QPushButton, QScrollArea, QTextBrowser, QVBoxLayout, QWidget

_SKIP = ("補助記号", "記号", "空白")
_CONTENT = ("名詞", "動詞", "形容詞", "形状詞", "副詞", "代名詞", "連体詞", "感動詞", "接続詞")


class WordsPanel(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 4, 0, 0)
        head = QHBoxLayout()
        self.title = QLabel("Words")
        self.title.setObjectName("muted")
        head.addWidget(self.title, 1)
        self.jisho_btn = QPushButton("Jisho ↗")
        self.jisho_btn.setToolTip("Open this word on jisho.org in your browser (the only online part of this panel)")
        self.jisho_btn.clicked.connect(self._open_jisho)
        keep = self.jisho_btn.sizePolicy()
        keep.setRetainSizeWhenHidden(True)  # appearing with a word must not move the panel
        self.jisho_btn.setSizePolicy(keep)
        self.jisho_btn.hide()
        head.addWidget(self.jisho_btn)
        lay.addLayout(head)
        chips = QWidget()
        self.flow = QHBoxLayout(chips)
        self.flow.setContentsMargins(0, 0, 0, 0)
        self.flow.setSpacing(4)
        self.flow.addStretch(1)
        scroll = QScrollArea()
        scroll.setWidget(chips)
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QScrollArea.NoFrame)
        scroll.setVerticalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        scroll.setFixedHeight(chips.sizeHint().height() + 46)
        lay.addWidget(scroll)
        self.view = QTextBrowser()
        self.view.setOpenLinks(False)
        self.view.setObjectName("quiet")
        self.view.setPlaceholderText("Click a word above to look it up (offline).")
        lay.addWidget(self.view, 1)
        self._word = ""
        self._available = None

    def _dict_ok(self) -> bool:
        if self._available is None:
            try:
                from ..japanese import dictionary
                self._available = dictionary.available()[0]
            except Exception:
                self._available = False
        return self._available

    def set_line(self, text: str) -> None:
        while self.flow.count() > 1:
            item = self.flow.takeAt(0)
            if item.widget():
                item.widget().hide()  # gone at once, even before the deferred delete runs
                item.widget().deleteLater()
        self.view.clear()
        self.jisho_btn.hide()
        if not text.strip():
            return
        try:
            from ..japanese import morph
            tokens = morph.tokenize(text)
        except Exception as exc:  # UniDic missing
            self.view.setPlainText(f"Readings need the UniDic dictionary: {exc}")
            return
        if not self._dict_ok():
            self.view.setHtml("The offline dictionary is not installed. Install it on the <b>Models</b> page "
                              "or with <code>kotowanko dict install</code>.")
        for t in self._words(tokens):
            if t.pos1 in _SKIP or not t.surface.strip():
                continue
            b = QPushButton(t.surface)
            b.setObjectName("chip")
            b.ensurePolished()  # the theme's font and padding must be applied before measuring
            b.setMinimumWidth(max(b.sizeHint().width(), b.fontMetrics().horizontalAdvance(t.surface) + 18))
            b.setFlat(t.pos1 not in _CONTENT)
            b.setToolTip(f"{t.reading or ''} · {t.pos1}")
            b.clicked.connect(lambda _=False, tok=t: self.show_token(tok))
            self.flow.insertWidget(self.flow.count() - 1, b)

    def _words(self, tokens):
        """Join adjacent pieces that form one dictionary word (計算 + 高い → 計算高い)."""
        if not self._dict_ok():
            return tokens
        from ..japanese import dictionary as D
        from ..japanese.romaji import Token
        out, i = [], 0
        while i < len(tokens):
            joined = None
            for n in (3, 2):
                part = tokens[i:i + n]
                if len(part) < n or any(t.pos1 in _SKIP or t.pos1 in ("助詞", "助動詞") for t in part):
                    continue
                last = part[-1]
                head = "".join(t.surface for t in part[:-1])
                base = head + (last.lemma.split("-")[0] if last.lemma and last.pos1 in ("動詞", "形容詞") else last.surface)
                hits = [e for e in D.lookup(base, limit=5) if base in e.kanji or base in e.readings]
                if hits:
                    joined = Token("".join(t.surface for t in part), "".join(t.reading or "" for t in part),
                                   pos1=last.pos1 if last.pos1 in ("形容詞", "動詞") else part[0].pos1,
                                   pos2=part[0].pos2, lemma=base, offset=part[0].offset)
                    i += n
                    break
            if joined is None:
                joined = tokens[i]
                i += 1
            out.append(joined)
        return out

    def show_token(self, token) -> None:
        from ..japanese.romaji import to_hiragana
        self._word = token.lemma.split("-")[0] if token.lemma else token.surface
        self.jisho_btn.show()
        if not self._dict_ok():
            return
        from ..japanese import dictionary as D
        e = html.escape
        out = [f"<h3>{e(token.surface)} <small>{e(to_hiragana(token.reading or ''))} · {e(token.pos1)}</small></h3>"]
        entries = D.lookup_token(token)
        written = token.lemma.split("-")[0] if token.lemma else token.surface
        exact = [x for x in entries if written in x.kanji or token.surface in x.kanji]
        entries = (exact or entries)[:4]  # a written-form match hides words that only sound the same
        for ent in entries:
            head = "、".join(ent.kanji) or "、".join(ent.readings)
            reads = "、".join(ent.readings) if ent.kanji else ""
            out.append(f"<p><b>{e(head)}</b> {e(reads)}{' · common' if ent.common else ''}</p><ol>")
            for s in ent.senses[:5]:
                tags = ", ".join(s.pos[:2] + s.misc[:1])
                out.append(f"<li>{e('; '.join(s.glosses))} <small><i>{e(tags)}</i></small></li>")
            out.append("</ol>")
        if not entries:
            out.append("<p><i>No dictionary entry.</i></p>")
        kanji = [c for c in dict.fromkeys(token.surface) if "一" <= c <= "鿿" or c == "々"]
        for c in kanji:
            k = D.kanji(c)
            if k:
                on = "、".join(getattr(k, "on", []) or [])
                kun = "、".join(getattr(k, "kun", []) or [])
                meanings = ", ".join(getattr(k, "meanings", []) or [])
                out.append(f"<p><b style='font-size:150%'>{e(c)}</b> {e(meanings)}<br>"
                           f"<small>on: {e(on)} · kun: {e(kun)}</small></p>")
        if token.pos2 == "固有名詞" or token.unk:
            names = D.names(token.surface)[:5]
            if names:
                out.append("<p><b>As a name</b></p><ul>")
                for n in names:
                    out.append(f"<li>{e('、'.join(n.readings))} — {e(', '.join(n.translations[:3]))}</li>")
                out.append("</ul>")
        out.append("<p><small>JMdict/KANJIDIC2/JMnedict © EDRDG, CC BY-SA 4.0</small></p>")
        self.view.setHtml("".join(out))

    def _open_jisho(self) -> None:
        if self._word:
            from ..japanese.dictionary import jisho_url
            QDesktopServices.openUrl(QUrl(jisho_url(self._word)))
