# Changelog

## Unreleased (songs, romaji, icon)
- **YouTube links for karaoke videos.** Paste a link as the song, as the background, or both (`kotowanko lyric-video
  https://youtu.be/…`). The video is saved in `Videos/Kotowanko`, with the karaoke video beside it. A linked song plays
  behind its own lyrics unless you choose another background. Needs `yt-dlp`.
- **The uploader's subtitles become the lyrics** of a YouTube song when they are what is sung. Kotowanko compares them with
  the singing first, leaves credits out, and says whether it used them.
- **Fixed: pasted sheets in the order Japanese, romaji, English gave each translation to the line after its own.** Every
  order works now.
- **A video behind the karaoke lyrics.** The background of a lyrics or karaoke video can be a video now. If the song can be
  heard in it (a music video, a whole episode with the opening), they run together; one that is too short repeats, and its
  own sound is not used. A music video opened as the song plays behind its own lyrics without choosing anything.
- **Fixed: the shade behind the lyrics showed as stripes on bright pictures, and players showed the colours of picture
  videos slightly off.**
- **Export → Karaoke video…** in the editor: a video of the lines as they are there, corrections and translation included.
  No picture needed when the song has a cover, in the file or beside it.
- **The romaji fills in too**, sound by sound with the Japanese above it, in karaoke videos and in karaoke subtitles saved
  with romaji. Saved karaoke subtitles now go from white to yellow like the video (they started out red).
  In the videos it is half as large again and bold, to sing from.
- **Romaji reads words the way they are said**, everywhere: 母さん is "kā-san" (it was "haha-san"), お兄ちゃん "onii-chan", 私
  "watashi", 明日 "ashita", 木の下 "ki no shita". Readings you set yourself stay.
- **Take the singer out**: karaoke videos with only the music, to sing along to (`--no-singer` on the command line).
- **Best quality in the lyrics video**: several translators vote on the English of a song in one go (`--model`).
- **Japanese songs are heard and timed far better** (with the high-quality vocal separation and the karaoke timing pack):
  on 20 anime openings and endings with syllables timed by hand, 15% of the sounds are wrong instead of 49%, and 89% of
  the syllables light up within 0.3 s of being sung instead of 34%. Whisper hears the separated voice, Haas is the second
  opinion and adds lines Whisper missed, and the karaoke aligner now times heard and corrected lines too, not only pasted
  ones. Songs heard before keep their lines; tick *Listen to the song again* to hear them the new way.
- **Pasted Japanese lyrics are placed by the aligner over the whole song**: with a verse missing from the sheet the other
  lines stay where they are sung, and the missing part is reported.
- **English karaoke videos.** Lyrics video… asks what the song is sung in (pasted lyrics choose it for you). For an
  English song the words light up syllable by syllable, and the next line already waits in a second row to read ahead.
  Lyrics can be pasted, corrected in the editor, or left as heard; singing that is missing from a pasted sheet is
  reported with its time. In the editor it is the **Lyrics (English)** preset; on the command line
  `kotowanko lyric-video song.flac cover.jpg --language en` and `kotowanko lyrics song.flac --language en`. On 20 songs
  with hand-timed words, 94% of the words light up within 0.3 s of being sung. Needs the new pack **Precise karaoke
  timing, English songs**; without it Whisper's coarser word times are used (62%).
  Left as heard, about one word in five is wrong on those songs: paste the lyrics when you have them.
- **The high-quality vocal separation runs on the graphics card**: a 4½-minute song in 50 s, about 9 minutes before.
  English songs use it whenever it is installed. The GPU part comes with the English karaoke timing pack.
- **Fixed: after "Try harder" on a line of a song, timing pasted lyrics listened only to those few seconds.**
- **Make subtitles… asks what to make** after you choose the episodes: languages, translator (now also **Best quality**),
  polishing, the characters, and what to do with episodes done before and files that already exist. The Home page only
  has the button now. Sending lines to Claude or Codex needs a tick every time.
- `kotowanko subtitle`, `batch` and `queue add` have `--retranslate`: translate machine lines again, e.g. with `--model`.
- **Fixed: choosing an episode again after it failed did nothing**, and one whose subtitle files were deleted counted as
  done.
- **Fixed: the window froze in the file picker when you opened a cloud folder.** Qt's picker read the start of every file
  there to label it, also of files it does not show, and waited for each download. It goes by the file names now.
- **Kotowanko asks once per series whether to look up its characters** on AniList before listening for the first time
  (editor and one-step subtitles). Only the title you confirm is sent; a no is remembered. `kotowanko` prints a tip
  instead (`names lookup --never` stops it).
- **Fixed: Recognise in the editor ignored the series' names.** Only one-step subtitles gave them to the recogniser. The
  editor and `kotowanko transcribe` do now too (`--names off` leaves them out).
- **Haas can use weights trained further on anime** (`kotowanko models haas-weights FOLDER`, `--original` to go back). Ours,
  trained on 110 hours with Japanese captions, miss a fifth fewer lines than the original and make the English better again.
- **Fixed: `kotowanko doctor` could not check Haas.**
- **Fewer lines left out.** Haas dropped three times as many sounds as it misheard. It now needs a clearer reason to
  decide that nobody is speaking: fewer missing lines at no extra time, and better English on seven of eight test
  episodes that were not used to set it.
- **Haas makes far better use of known names.** It listens a second time with the names in mind, and a name is written only
  where something that sounds like it was heard. A misheard name confirmed twice is fixed all through the episode. On
  eight episodes with Japanese captions, names heard right rose from 123 to 133 of 185, spelled right from 119 to 137.
- **Fixed: foreign names from the lookup were turned round** ("Hartmann Roy" for ロイ・ハートマン), and their first and last
  names were not recognised on their own.
- **Best quality…** (Translate menu, `kotowanko translate --model ID`): several local translators translate the lines one
  after the other and the version they agree on is kept. On eight test episodes it scored higher than the default
  translator on every one, and won a blind reading 15 to 7. Six to eight minutes an episode on a 16 GB card. Set it up with
  `kotowanko models add-translator ID --vote A,B,C`. A model that would leave too little free memory sits out.
- **Translators can have a trained add-on** (`--lora`) and extra server options (`--server-arg`).
- **Fixed: the translator could take over 8 GB of memory** during an episode, because llama-server keeps old prompts by
  default. PLaMo now stays around 0.5 GB of RAM, a little faster, with the same English.
- Local and hosted chat models see line numbers instead of long ids: shorter, faster replies.
- **Haas-ja recognition** (`kotowanko models install haas-ja`, 0.6 GiB), the default once installed. On eight anime
  episodes against Japanese captions it misheard 13.7% of the sounds and missed 320 lines, against 18.4% and 375 for
  the old recognition with every extra pass, in one to two minutes instead of 5 to 25. The English scored higher on
  all sixteen test episodes. It listens to the whole audio three times in pieces of different lengths, writes
  punctuation (so lines end where sentences do), and uses the series' names as hints, only where they sound alike.
  Second listen and the recheck still follow ReazonSpeech, which is used without the pack.
- **Try harder** asks Haas too, first, when it is installed. **Why no line here?** explains what Haas heard, pass by
  pass. **Recheck all** is not offered for lines recognised with Haas: it made them worse.
- **Fixed**: after Try harder, its last trial counted as the project's recognition, so second listen could start again
  and explanations looked at the wrong run.
- **Subtitles stay 0.8 s after the voice** instead of 0.3 s: less dialogue time with nothing on screen (5.4 → 3.4% on
  eight test episodes) and a better on-screen score on both test sets.
- **Finished sentences are translated by themselves**: lines from one recognised piece were translated as one unit even
  when each was a complete sentence.
- **Overlong lines are cut**: lines that second listen or the recheck wrote could hold several sentences in one
  subtitle, up to 18 s long. They are now cut where a sentence ends or the voice pauses, by itself after recognition
  (editor and one-step subtitles) or with `kotowanko cut-lines PROJECT` for older projects. Words never change, and
  lines you edited, approved or locked are left alone. Two to twelve lines an episode on three checked episodes.
- **Calmer editor**: two rows of buttons became four menus at the top (**Recognise**, **Translate**, **Export**,
  **More**), a **File** menu, and **Replay / Loop / Approve / Line** beside the line being edited. Recognition and
  export options open only when asked for (recognition opens by itself for media without lines); progress and
  Cancel appear only while something runs. The words of the line moved under the video, the timeline runs the full
  width, only the Review mark is coloured instead of whole rows, and the puppy lies still when idle. Every action and
  key is still there. Extra time around a replayed line is now in Settings. The window fits smaller screens:
  the button rows used to force it to about 1,900 pixels wide.
- **Fixed**: switching the theme to dark or beige and back to light kept the old colours until a restart; a text
  project's timeline said "loading waveform…" for ever; Settings said only the cast lookup uses the network.
  Opening a file while a job ran could put its result into the newly opened project (opening now waits for the job
  or Cancel). **T** with no line selected retranslated the whole project. Using an alternative left the old notes
  beside the line. An edit still being typed was lost when another file was opened.
- **TEN VAD add-on** (`kotowanko models install ten-vad`, 324 KiB; Models page → Data packs): a voice detector
  that, used by second listen in place of Silero, found more missed speech and wrote less junk beside existing
  lines. On eight anime episodes against Japanese captions: missed lines 458 → 423, misheard sounds lower on
  seven of eight (pooled 22.6% → 21.1%). Its license adds Agora's conditions to Apache-2.0, so Kotowanko does not
  ship it; the pack shows them before downloading.
  With the automatic recheck as well: missed lines 458 → 375, misheard sounds 22.6% → 18.4%.
- **The editor recognises with ReazonSpeech, voices first**, like one-step subtitles: on an anime episode the
  old default (Whisper on the full mix, "Accurate") left 146 of 399 caption lines without a subtitle against
  68. Second listen and the recheck flag doubtful lines in place of Whisper's word confidence; Accurate is still
  in the list. Hints typed in the editor become ReazonSpeech hotwords.
- **Fewer missed lines in anime**: second listen now also listens to audio no voice detector found (shouts and
  exclamations under music), on the separated voices and on the full audio, and adds a line only where both
  hearings agree. Against Japanese captions on eight anime episodes, lines left without a subtitle fell
  580 → 458 with no more lines where nobody speaks; under a minute an episode. Lines it adds are flagged for
  review like the rest of second listen.
- **5.1 audio**: recognition listens to the centre channel, where the dialogue is (less music and effects).
  On two 5.1 anime episodes, missed lines fell 71 → 56 of 435 and misheard characters 23% → 19%.
  `--channel mix` keeps the old downmix.
- **Recheck all lines** (editor button, `kotowanko consensus PROJECT`; optional `anime-whisper` pack, 1.4 GB,
  MIT): every line is heard by two more recognisers and the version they agree on is kept, flagged for
  review. On eight anime episodes against Japanese captions, misheard sounds fell on every one (e.g. 28% → 24%)
  and missed lines 458 → 410; on eight fansub-referenced episodes the translated subtitles scored higher on
  four and the same on four. It rechecks the slower half of the lines (fewest sounds for their length), which
  measured better than rechecking all of them. It now runs on its own after recognition, in the editor and in
  one-step subtitles, whenever the pack is installed (accuracy first: about a quarter of an hour an episode on
  the CPU); `--no-consensus` skips it.
- **Misheard names** (Names window, `kotowanko names suggest`): names recognition wrote differently from the
  looked-up cast (クロカネ for 黒鉄) are suggested for you to accept; accepted ones are translated as the
  cast name.
- **Wordplay notes**: a pun someone calls out (ダジャレ…) and a twisted idiom or proverb are marked on the line
  (`wordplay` flag, also `kotowanko notes PROJECT`) and handed to the review pass, which is asked to keep a pun
  a pun. Dictionary heuristics: they find few (two in eight anime episodes), the ones found were right.
- **`kotowanko diagnose PROJECT --at 4:12`**: why is a sentence missing? Shows the lines there, what the first
  recognition heard, where its voice detector found speech, and what second listen decided for that stretch.
- **Series names**: the automatic name list no longer counts a name once per copy of an episode, never turns
  numbers, laughs or cut-off syllables into names, and lists doubtful kinds (unknown words, two-kana names,
  ordinary words used with an honorific once) switched off: 31% → 43% of switched-on entries were right on
  eight anime episodes. A possessive is not part of a name ("Hinata's").
- **Names as recognition hints never delete speech**: with series names, each piece is also heard without
  them, and the name-biased text is used only where it changed nothing but a name. A sentence that biasing
  deleted is back, and names keep their gain (one main character heard right 30 times instead of 5).
  Automatic names bias recognition only once seen in two episodes; your names and the looked-up cast always.
- **Cast lookup** no longer drops main characters whose names end in kana (ヒナカ, かよ), no longer splits a
  family name wrongly (帝 | 野太郎), imports 田中先生 as 田中, keeps a heroine called わたし switched off, and
  brings in nicknames (Hoshiken → ホシケン). Names take their readings from the cast list's romanisation instead
  of a dictionary guess, and family names come in katakana too, as recognition often writes them. Character
  gender goes to the review pass for he/she.
- Fixed: second listen could put a recovered phrase on the wrong gap; Whisper text in Spanish ("Tiempo en el
  Beta Hall.") could replace a correct line as "English"; the local translator repeated an identical request
  when a line failed its check; the end of a sentence could show the English of a line recovered later;
  second listen on a partly recognised file treated the rest of the file as missed speech.
- Fixed: separating the voices of a long film ran the machine out of memory (~18 GB); it now works in
  2-minute pieces (1.3 GB for a 1 h 45 min film).
- **Second listen finds missed sentences in anime**: it now listens to the separated vocals when recognition did,
  and checks every stretch of speech no line covers, including a sentence right after a line. On eight anime
  episodes, dialogue left without a subtitle fell by a quarter (616 → 470 s in total); 92% of the recovered
  lines fall where the reference subtitles show dialogue. A beep heard as 「ピッ」 is no longer a line.
- **Opening and ending songs** are found by comparing the episode's audio with its sibling episodes (same
  series, same folder) and are no longer "translated" from misheard lyrics: they show ♪ in the English and keep
  the Japanese as heard. Needs 2 other episodes next to it; on eight anime episodes it never caught dialogue.
- **Kana-written words**: the local translator now sees はんにん as 犯人 (common nouns only, from the offline
  dictionary); "killed Han" became "the culprit". The subtitles keep the Japanese as heard.
- Names in the series glossary match however the recogniser spells them (ねこたろう for a name set as ネコ太郎,
  ごろう for ゴロー). Disc and volume numbers ("DVD05", "Vol.2") and episode titles ("Show 03 - Title") no
  longer split one series into several glossaries.
- The export summary no longer counts the second half of a sentence as an untranslated line.
- **Anime subtitles miss far less dialogue**: one-step subtitles (ReazonSpeech) now separate the voices from the
  music first when the vocal separation pack is installed (35 MB, Models page → Data packs). On eight anime
  episodes, dialogue left without a subtitle fell from up to 39% to 21% (typically half), and the on-screen
  score rose on 7 of 8. Adds ~1 minute an episode.
- **Lyrics video**: a song and a picture → a video with karaoke Japanese, romaji and English. Home page:
  **Lyrics video…**; CLI: `kotowanko lyric-video song.flac cover.jpg`. Lyrics fixed in the editor are reused.
- **Paste the real lyrics**: they are timed to the song (kana alignment against what was heard) and used as
  written; a translation in the sheet becomes the English. On a 5-minute song, 18 of 22 Japanese line starts
  landed within 0.5 s of where the recogniser heard them. Lone fillers heard over music are removed.
- Lyrics mode: Whisper (second hearing) now writes the words, ReazonSpeech keeps the timing: 19.8% → 12.8%
  kana error on a test song. Optional Mel-Band RoFormer separator pack (measured no better, 9× slower).
- **Precise karaoke timing** (optional pack, `kotowanko models install karaoke-timing`): pasted lyrics get
  each syllable timed by the karaoke aligner behind yohane, on top of our line placement. On a test song,
  syllables landed 40 ms from the sung onsets (median) instead of 85, line starts 30 ms instead of 140.
  ~2.3 GB (model + CPU PyTorch), non-commercial model license, ~40 s and ~8 GB of memory per song.
- Pasted lyrics from lyrics sites: section labels (`[Verse 1]`, `【サビ】`), the "You might also like" list and
  site watermarks are no longer timed as sung lines. Singing that the sheet leaves out is reported with its time
  and what was heard ("sung but not in your lyrics: 1:51–2:27"), and lines no longer stretch over it.
- Readings: numbers written in digits are read (20世紀 → nijū seiki, 3つ → mittsu) for timing; a space now
  separates phrases (ホラ 蓋を → "hora futa o", was "horagai o" in romaji too).
- Precise karaoke timing fixes line starts the lyric alignment had put in silence (up to 10 s off on a test song).
- `kotowanko models install [pack]` lists and installs the data packs (shows source, size, license first).
- **Romaji at a button**: Translate Text has **→ Romaji** / **→ Hiragana**; the editor's line list can show
  the Japanese column in romaji or hiragana.
- Recognising again no longer swaps your lines for a run that heard far fewer (a speech preset on a song kept
  4 of 46 lines): the lines stay and the editor asks. Choosing a speech preset for a song asks first.
- App icon in the taskbar and Alt+Tab: it is installed next to the desktop entry and set on the window.

## Unreleased (translation quality)
- **Polish** (second pass): a stronger model reads whole scenes and fixes the translation's mistakes:
  wrong meaning, idioms translated word for word, wrong subject or addressee. Choose your installed Claude
  Code or Codex CLI (sends the lines to Anthropic/OpenAI, only after you confirm) or a local model.
  The first draft is kept on every changed line; suspected mishearings are flagged.
  Editor: **Polish…**. Make subtitles: "Polish English with". CLI: `kotowanko review`, `subtitle --polish`.
  Claude Opus raised chrF from 43.1 to 47.1 and from 41.0 to 44.9 on two test episodes.
- **Translate with Claude or Codex**: the whole episode or the selected lines (the list now takes
  Shift/Ctrl+click), translated from the Japanese by your installed CLI after you confirm. Editor:
  **Claude/Codex…**. CLI: `kotowanko translate --provider claude|codex [--model opus] [--segments …]`.
  Claude Opus alone scored chrF 46.7 on a test episode (PLaMo 43.1, PLaMo then Opus polish 47.1).
- A change of speaker inside one line (" / ") is now where a translation is split across subtitles.
- Idiom, proverb and slang finder from the offline dictionary; its meanings are notes for the reviewer.
- The cast lookup also saves the show's synopsis, as context for the reviewer.

## Unreleased (milestone 2, part 2)
- Import ASS/SSA and export translated or bilingual dialogue with source
  formatting, attachments and non-dialogue events preserved. Karaoke is opt-in.
- Reuse approved and manual translations across a series with source tracking.
- Add user terms to the series glossary with `names set --kind term`.

## Unreleased (milestone 8, persistent queue)
- Added `kotowanko queue` to schedule, inspect, resume and retry subtitle jobs.
  Interrupted `batch` runs can resume with `queue run`. Episodes share series
  names across the recognition pass. Completed exports are skipped by default.

## Unreleased (milestone 4, dictionary backend)
- Added optional offline word, kanji and name lookup with `kotowanko dict`,
  JMnedict reading hints for the series glossary, and Anki TSV export.

## Unreleased (milestones 2–8)
- Second listen (automatic after recognition, audio only):
  - It recovers speech the voice detector missed, and English the Japanese recogniser wrote as 「ワン」/「はい」.
  - Whisper's hallucinations are filtered out, and English must be a confident sentence of common English words.
  - Recovered lines are flagged, and English passes through translation unchanged.
  - Measured on a one-hour OVA: 18 lines added, 12 English lines restored, 13 noise stretches ignored.
- **Save project** button and Ctrl+S: saves the current line and writes everything to disk.
- Milestone 3: a waveform timeline (drag to retime, zoom, seek), S split / M merge, N/P review queue, locks.
- Milestone 5:
  - Speaker diarization (sherpa-onnx pyannote + CAM++; threshold measured against official speaker names).
  - Audio variants: voice band, GTCRN/DPDFNet denoising, Spleeter vocals.
  - **Try harder** passage escalation. Hearings are mapped to the line by alignment and become alternatives.
- Milestone 7: lyrics mode with vocal separation, a second hearing, uncertain-lyric flags, phonetic guesses,
  linked repeats and karaoke ASS.
- Milestone 8: Make subtitles runs through the persistent, resumable queue.
- Furigana export and a styled (libass) preview in the player.
- Data packs for the sherpa-onnx models, downloaded on request with size and checksum verification.
- Milestone 6 output:
  - ASS export (styled, bilingual en+ja, study layout with romaji), WebVTT and LRC, all read back after writing.
  - `kotowanko mux` adds subtitle tracks into a new MKV by stream copy. Verified by streams, packet counts,
    duration and per-track read-back.
  - `kotowanko burn` burns subtitles in with VAAPI HEVC (else x264). Verified by duration, codec, audio, and
    frame differences.
  - Editor: format menu, bilingual languages, **Video…** dialog.
- Milestone 4 GUI: a **Words** panel with offline lookups. Dictionary compounds are joined, homophones hidden on
  exact matches, and the word is matched to its part of speech. Also **Jisho ↗**, **Anki…** export, and data
  pack installers on the Models page.
- Series name glossary, built automatically from all episodes:
  - Candidates come from dictionary tags, honorifics and repetition, with heuristic confidence.
  - Spellings come from the translator's own usage or katakana romanisation.
  - Your entries are never overwritten.
  - Available through `kotowanko names …` and the editor's **Names…** dialog.
  - Batches recognise every episode before translating.
- Optional online cast lookup (AniList, anime only). It runs only when you start it, and sends only the
  title you confirm.
  - Imports official names, katakana given names and nicknames, in subtitle spelling and Japanese order.
  - Names that are also ordinary words start switched off.
  - On ep01 its hotwords recovered a dropped line ("Shut up, Kirihime.") without false insertions.
- Per-series switch to romanise kanji names from their dictionary reading. It is off by default; a guess
  the translator contradicted stays off.
- Fixed names romanised as "Inoe" (now Inoue) and missing long-vowel folding at the end of a name (Kokuryu).
- Series names as ReazonSpeech hotwords (sherpa-onnx contextual biasing, score 1.5).
  - It fixed misheard names on ep01–02 (岳 → ガク, 天王寺陽 → 天王寺ハル, a dropped ガク recovered) and left
    words containing 学 untouched.
  - An unedited episode is re-recognised automatically once new names qualify.
  - Glossary rebuilds keep projects from custom locations, and keep names from deleted projects.
- PLaMo now gets its native PFML3 prompt, with a per-line glossary and an optional `--scene` context.
  Control tokens in subtitle text are stripped. It falls back to the chat API when a server has no completions endpoint.
- Idle shutdown: after 3 h unused (`idle_hours`, Settings → Resources), the translation model unloads and
  the GUI closes. Running jobs and playback count as use.
- The translation model now stays loaded between GUI translations. Before this, it restarted for every
  job (~3 s), because the parent-death signal fired when the job thread ended. It is still killed if Kotowanko dies.
- One-step subtitles (`subtitle`, `batch`, Home page) now default to ReazonSpeech, which measured better
  text and timing and runs 6× faster. The editor's default stays Accurate (Whisper) for its confidence flags.
- Exported machine-timed subtitles appear 0.2 s before speech, never overlapping the previous line.
- Translation context is now 20 lines. Unfinished sentences continue across recognition segments.
- Local translation through a managed loopback llama-server (PLaMo-3-translate default) or any local
  OpenAI-compatible endpoint. ID-keyed JSON batches with validation and smaller-batch retries for instruct
  models. Formatting-tag protection. Approved, manual and locked translations are never overwritten,
  and stale tracking is kept.
- Japanese encoding detection (UTF-8/BOM, UTF-16, CP932, EUC-JP, ISO-2022-JP) with manual override and preview.
- SRT/TXT/pasted-text import into projects without media. Paragraph breaks are preserved.
- CLI: `translate`, `models import-runtime`, `models add-translator`, `models translators`.
- GUI: English column and editor, translate/retranslate/approve/unload controls, T shortcut,
  export language choice, Translate Text page.
- Readings and romaji from UniDic 3.1 (fugashi). Modified/traditional Hepburn, Kunrei, Nihon-shiki;
  macron, circumflex, expanded or ASCII long vowels. Per-word reading overrides. Project romaji with
  locks and stale tracking. Romaji/hiragana/katakana exports, `kotowanko romanize`,
  `models get-unidic`, and a live romaji line in the editor.

## 0.1.0 — 2026-12-13 (milestone 1)
- Exact integer timebase model; rounding only at export.
- FFprobe probing and audio extraction with exact presentation-timeline mapping, including
  nonzero stream offsets in MPEG-TS (fixed with `-copyts`) and an extraction cache.
- SQLite project format (`.koto`): immutable raw recognition, stable segment IDs,
  undo/redo stored in the database, split/merge with parent IDs, stale-marking, relinking moved media.
- Recognition workers that reuse the existing faster-whisper and ReazonSpeech venvs.
  Presets: Zoomies, Balanced, Accurate and ReazonSpeech. Heuristic review flags.
- SRT/TXT export with automatic read-back verification. SRT bodies that contain timing
  arrows are neutralized.
- CLI: doctor (real inference), models list, presets, probe, transcribe, export, segments, edit.
- GUI: Home, Transcribe/Edit workspace with libmpv playback (Wayland), Models, Settings;
  light, dark and retro themes; わんこ the puppy (respects reduced motion).
