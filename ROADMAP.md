# Roadmap

| # | Milestone | State |
|---|---|---|
| 1 | Discovery and the first working workflow (open, recognize, review, correct, save, reopen, export SRT/TXT) | **done** (see PROGRESS.md) |
| 2 | Local translation (llama.cpp server / OpenAI-compatible), pasted text and legacy encodings, subtitle import, readings/romaji, glossary, translation memory | **mostly done**: translation, encodings, SRT/TXT import, readings and romaji, and a series name glossary (automatic; optional online cast lookup; names also used as recognition hotwords) are done. ASS import and a general term/translation memory beyond names remain |
| 3 | Waveform and timeline editing, drag timing, split/merge in the UI, keyboard review queue, protected fields | split/merge/locks exist in the store |
| 4 | Offline JMdict/KANJIDIC2 dictionary, optional Jisho, furigana, Anki TSV | — |
| 5 | Enhancement variants, alignment, multi-model candidates and reconciliation, diarization, uncertainty review, 5 s passage escalation | started: a second recogniser's alternative hearings appear in the editor; cross-check fusion is experimental and opt-in |
| 6 | ASS/SSA/VTT/LRC, styles and libass preview, muxing, burn-in, FFprobe verification | — |
| 7 | Lyrics mode, phonetic guesses, repeated passages, karaoke | — |
| 8 | Persistent batch queue, benchmarks, packaging, visual polish | started: one-step `subtitle`/`batch` and the Home panel, benchmarks (BENCHMARKS.md), idle shutdown; AppImage/Flatpak packaging in progress. No persistent/resumable queue yet |

## Acceptance cases (tracked individually)

| Case | State |
|---|---|
| Japanese and English SRT plus bilingual ASS from one anime episode | Japanese and English SRT work; bilingual ASS pending (M6) |
| Investigate an obscure song, leaving uncertain lyrics unresolved | pending (M7) |
| Translate pasted Japanese and a CP932 TXT locally, with optional romaji | **works** (CLI and GUI): translation and optional romaji/kana export |
| Translate styled ASS dialogue, preserving timing, tags and non-dialogue events | pending (M2, M6) |
| Click a kanji, inspect readings offline, replay the line, optionally open Jisho | replay works; dictionary pending (M4) |
| Compare a degraded TV capture with enhanced audio and approve corrections | approve works; enhancement pending (M5) |
| Resume an interrupted season queue with shared terms and no duplicate output | partly: re-running a batch reuses finished projects and the series name glossary is shared; no persistent queue yet (M8) |
| Mux three selectable language tracks and verify copied video and audio | pending (M6) |
| Investigate a five-second phonetic guess, preserving the rest of the project | range runs preserve edited lines; guesses pending (M5, M7) |
| Offline: transcribe, edit, dictionary, local translation, export | transcription, editing, local translation and export run offline; the dictionary is pending (M4) |
