# Roadmap

| # | Milestone | State |
|---|---|---|
| 1 | Discovery and the first working workflow (open, recognize, review, correct, save, reopen, export SRT/TXT) | **done** (see docs/history/PROGRESS-LOG.md) |
| 2 | Local translation (llama.cpp server / OpenAI-compatible), pasted text and legacy encodings, subtitle import, readings/romaji, glossary, translation memory | **done** (including styled ASS/SSA import and export, terms and series memory) |
| 3 | Waveform and timeline editing, drag timing, split/merge in the UI, keyboard review queue, protected fields | **done**: waveform timeline under the player (drag edges to retime, click to seek, zoom), S split / M merge, N/P review queue, right-click locks; all undoable |
| 4 | Offline JMdict/KANJIDIC2 dictionary, optional Jisho, furigana, Anki TSV | **done**: Words panel (JMdict/KANJIDIC2/JMnedict, compounds, part-of-speech matching), explicit Jisho button, furigana export, Anki TSV |
| 5 | Enhancement variants, alignment, multi-model candidates and reconciliation, diarization, uncertainty review, 5 s passage escalation | **done**: audio variants (voice band, GTCRN/DPDFNet denoise, Spleeter vocals), "Try harder" passage escalation with both recognisers, speaker diarization (heuristic, measured), review queue. Alignment uses the recognisers' token times (no separate forced aligner) |
| 6 | ASS/SSA/VTT/LRC, styles and libass preview, muxing, burn-in, FFprobe verification | **done**: ASS (bilingual, study, karaoke), VTT, LRC with read-back; Preview in the player; mux (stream copy) and burn-in (VAAPI/x264), both verified with FFprobe |
| 7 | Lyrics mode, phonetic guesses, repeated passages, karaoke | **done**: Lyrics preset (vocals first), second hearing, uncertain lines left unresolved with alternatives and kana guesses, linked repeats, karaoke ASS |
| 8 | Persistent batch queue, benchmarks, packaging, visual polish | **done except a built Flatpak**: persistent resumable queue (CLI and Make subtitles), benchmarks, AppImage build; the Flatpak manifest is written but unbuilt (SDK not installed). Visual polish is ongoing |

## Acceptance cases (tracked individually)

| Case | State |
|---|---|
| Japanese and English SRT plus bilingual ASS from one anime episode | **works** (verified on Trillion Game ep01; libass render checked) |
| Investigate an obscure song, leaving uncertain lyrics unresolved | **works** on the ep01 opening: agreed lines kept, artefacts and disagreements flagged with alternatives, nothing forced |
| Translate pasted Japanese and a CP932 TXT locally, with optional romaji | **works** (CLI and GUI): translation and optional romaji/kana export |
| Translate styled ASS dialogue, preserving timing, tags and non-dialogue events | **works** (CLI, verified with synthetic ASS and SSA fixtures) |
| Click a kanji, inspect readings offline, replay the line, optionally open Jisho | **works** (Words panel; Jisho only on click) |
| Compare a degraded TV capture with enhanced audio and approve corrections | **works** (Try harder: hearings from enhanced variants as alternatives, keys 1–9, approve with A); not yet tried on a real degraded TV capture |
| Resume an interrupted season queue with shared terms and no duplicate output | **works**. Real test on ep05–07: Ctrl+C after two recognitions, then resume. Only ep07 was recognised, three verified SRTs were written, one recognition run per episode, and a re-run did nothing |
| Mux three selectable language tracks and verify copied video and audio | **works** (`kotowanko mux --languages en+ja,en,ja`; packet counts verified) |
| Investigate a five-second phonetic guess, preserving the rest of the project | **works** (escalation runs are candidate-only; kana guesses in lyrics mode) |
| Offline: transcribe, edit, dictionary, local translation, export | **works** fully offline once installed (cast lookup and Jisho are optional, user-started) |
