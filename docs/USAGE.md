# Working with subtitles

## Review an episode

At the top of the editor: **File**, **Recognise** (track, range, preset, hints), **Translate**, **Export** and
**More**. What concerns the line you are on is beside it: **Replay**, **Loop**, **Approve** and the **Line** menu.

Click a line to seek or double-click to play. Use loop and speed for difficult passages; Settings has the extra
time played around a line. **Ctrl+Enter** saves and advances in the
Japanese editor. Editing Japanese marks existing readings and translations
stale. Check manual and approved lines yourself when you see ⟳. A ⚑ on a
translation means validation found a possible problem.

```fish
kotowanko transcribe clip.mkv --language ja --preset accurate --start 3:00 --end 5:00 --export srt --export txt --output-dir ~/Subtitles
kotowanko translate clip.ja.srt --target en --export srt
kotowanko romanize --text '昨日、学校に行かなかった。' --system hepburn
```

**More → List shows** switches the Japanese column of the line list to romaji or hiragana; the
lines themselves don't change, and hovering a line shows the original. In **Translate Text**, paste Japanese
and press **→ Romaji** or **→ Hiragana** to get it converted below, with **Copy**. Readings come from the
offline dictionary, so names and rare words can be read wrong.

Recognising again replaces the lines you haven't edited. If the new run hears far fewer lines (under 40% of
the ones it would replace, from 6 lines up), your lines are kept and the editor asks whether to replace them
anyway. That usually means the preset doesn't suit the audio: a speech preset on a song hears a line or two.
On the command line, `transcribe --replace-anyway` replaces them. Choosing a speech preset for a file
recognised as a song asks first, too.

Text input supports UTF-8, UTF-16, CP932/Shift-JIS, EUC-JP and ISO-2022-JP.
Romaji options include modified and traditional Hepburn, Kunrei and Nihon-shiki,
with macrons, circumflexes, kana-faithful or ASCII long vowels.

### Keys in the line list

| Key | Action |
|---|---|
| Space / J / K | play, previous, next line |
| L, `,` / `.` | loop, frame back / forward |
| A / D | approve / defer and move on |
| N / P | next / previous line that still needs a look: flagged, or with differing alternatives |
| 1–9 | use alternative *n* (Ctrl+Z undoes it) |
| H | **Try harder** on this line |
| S / M | split the line at the playhead (at the nearest word) / merge it with the next |
| T | translate this line |

### Timeline

The waveform along the bottom shows the audio with each line as a block. Drag a block's edge to retime it.
Click to seek, use the wheel to zoom, and Shift+wheel to scroll. Right-click a block to lock its timing or text
against automation, or to split or merge it. Every change is a normal edit, so Ctrl+Z undoes it.

### Recognition with Haas

With the **Haas-ja** pack installed (Models page, or `kotowanko models install haas-ja`), recognition uses it by
default. It listens to the whole episode three times, cut into pieces of different lengths, and a later pass only adds
lines where the earlier ones heard nothing; those are flagged (press **N**). It writes punctuation, uses the series'
names as hints, is made to leave out less than it would by itself, and takes one to two minutes an episode. Second listen and the recheck below belong to ReazonSpeech
and do not run after Haas.

Weights of the same model trained further can take the place of the original ones: `kotowanko models haas-weights FOLDER`
(the files of the pack without its `ondevice` folder), `kotowanko models haas-weights` to see which are used, and
`--original` to go back. The pack stays installed: its code runs both.

### Second listen (automatic, after ReazonSpeech)

After recognition, Kotowanko listens again to two kinds of place, using the audio only:

- **Missed stretches.** A more sensitive voice detector finds speech that has no line, such as short shouts
  over engine noise or a sentence right after another line. When recognition separated the voices from the
  music (anime), this pass listens to the voices too.
- **Thin lines.** Lines with far too little text for their length, or written mostly in katakana. The
  Japanese recogniser writes English this way: a 5.6 s English sentence came out as 「ワン」.

ReazonSpeech hears the missed stretches again; Whisper (with per-segment language detection) hears the thin
lines and the stretches ReazonSpeech heard no words in. The rules:

- Whisper's stock hallucinations ("Thanks for watching", 「ご視聴ありがとうございました」), other languages and
  unsure output are ignored.
- A missed stretch becomes a line when ReazonSpeech heard a real word (not just うん or a beep), unless it only
  repeats a line next to it.
- English is accepted only as a confident sentence of common English words.
- Recovered lines are flagged for review (press **N**). The original text stays available as alternative 1.
- Lines you edited are never touched, and English lines pass through translation unchanged.

On a one-hour 1988 OVA it added 18 missed lines, restored 12 English lines and ignored 13 noise stretches, in
about 6 minutes on the CPU. Run it on an older project with `kotowanko second-listen Show.koto`.

After it (and the recheck), lines too long for one subtitle are cut where a sentence ends or the voice pauses. For
an older project: `kotowanko cut-lines Show.koto`.

### Try harder, speakers

**Try harder** (H, or the Line menu) re-recognises a hard line from cleaned-up audio, using each recogniser (Haas first, when installed) on each version:

- the original audio;
- voice band only;
- denoised with GTCRN, and denoised with DPDFNet;
- isolated vocals.

The passage it uses spans whole neighbouring lines. Each distinct hearing becomes an alternative, shown with
who heard it. Nothing is replaced, and the evidence is kept as candidate-only runs. It takes about a minute per
line on the CPU.

**More → Label speakers** labels every line "Speaker 1, 2…" by voice. This is a heuristic. On our test episode, about 4 in
5 lines in a group belonged to that group's main speaker, measured against the official speaker names.
Speakers you type yourself are never replaced.

```fish
kotowanko escalate Show.koto SEGMENT_ID
kotowanko diarize Show.koto
```

Both need the **Speech enhancement**, **Vocal separation** and **Speaker diarization** data packs from the
Models page. Each pack is about 10–35 MB.

### Songs (lyrics mode)

Choose the **Lyrics** preset, or run `kotowanko lyrics song.flac`. The vocals are separated from the music, two
recognisers listen to them, and every syllable is timed:

- Whisper writes the lines. Haas (or ReazonSpeech, when Haas isn't installed) listens to the same vocals as a second
  opinion.
- Lines the two heard differently are flagged as uncertain and left as they are. The other hearing and a kana-only
  phonetic guess are offered as alternatives.
- Singing only the second recogniser heard is added as a line, flagged too.
- Repeated passages (choruses) are linked, so you can make them consistent.
- "Thanks for watching" and the like, which Whisper writes over music, are left out.

This needs the **Vocal separation, high quality** pack (Mel-Band RoFormer, 464 MB, MIT). With a karaoke timing pack it
runs on the graphics card (under a minute a song, ~4 GB of its memory), otherwise on the CPU in about twice the length
of the song. Without the pack, or with `"lyrics": {"separator": "spleeter"}` in `~/.config/kotowanko/config.json`, songs
are heard the older way: Spleeter's vocals, ReazonSpeech first and Whisper second. On 20 anime
openings and endings the new way misheard or missed far less (15% of the sounds wrong instead of 49%; BENCHMARKS.md).

**Export → Karaoke video…** makes a video of the lines as they are in the editor (see below); **Karaoke** in the
subtitle list saves them as ASS with per-syllable timing.

**Precise karaoke timing** (optional pack, ~2.3 GB): with it installed, every syllable is timed by a karaoke-tuned
forced aligner, NextFire/mms-300m-ForcedAligner-karaoke-ja-Latn (the model behind yohane): of the lines as heard, of
lines you corrected, and of pasted lyrics. It builds its own
CPU PyTorch environment, runs about 40 s per song and needs ~8 GB of free memory while it runs. The model is
licensed **CC BY-NC-SA 4.0: non-commercial use only**. Install it on the Models page or with
`kotowanko models install karaoke-timing --yes`; turn it off with `"lyrics": {"fine_timing": false}` in
`config.json`. Lines timed by estimate (flagged, e.g. a shouted chant nobody recognised) keep their estimate.

#### English songs

Choose the **Lyrics (English)** preset in the editor, or run `kotowanko lyrics song.flac --language en`. The vocals
are separated, Whisper hears the words, and the karaoke aligner times every syllable. Lines whose words fit the
singing poorly are flagged as likely misheard; repeated passages are linked. Correct them like any other line.

Two packs make the difference (Models page → Data packs):

- **Precise karaoke timing, English songs** (~1.2 GB, plus the PyTorch environment if the Japanese pack isn't there):
  syllable by syllable. Without it the words light up at Whisper's own word times, which are coarser. Personal,
  non-commercial use only.
- **Vocal separation, high quality**: cleaner vocals, used for English songs whenever it is installed. With the timing
  pack above it runs on the graphics card (under a minute a song, ~4 GB of its memory), otherwise on the CPU in about
  twice the length of the song.

### Lyrics video

**Lyrics video…** on the Home page takes a song and a background and makes a video. Choose what is **sung in** the song;
pasting lyrics chooses it for you.

The **background** is a picture or a video. Leave it empty to use the song's own: a music video plays behind its own
lyrics, otherwise the cover is shown (a `cover.jpg`, `folder.jpg` or picture named like the song beside it, or the one
inside the file). A video you choose plays without its own sound:
- if the song can be heard in it, they run together. Pick the music video, or a whole episode with the opening, and
  Kotowanko finds the place by comparing the sound. It must be the same recording, for at least 20 seconds;
- any other video starts at its beginning;
- one that is too short repeats.

**YouTube links** work for the song and for the background: paste one instead of choosing a file. The video is fetched
when you press **Make video**, up to 1080p, and kept in `Videos/Kotowanko` under its title. The karaoke video goes beside
it unless you choose a place. The same link isn't fetched twice. This needs [yt-dlp](https://github.com/yt-dlp/yt-dlp)
([install](INSTALL.md)). It must be a link to one video: no playlists or live streams, and nothing that needs you to be
signed in.

Many music videos come with subtitles written by the uploader, and those are often the real lyrics. Kotowanko uses them
when they match what it hears, and tells you so; credits at the start are left out. A translation, or subtitles that cover
only a part of the song, are not used. Untick *Use the uploader's subtitles* (`--no-subtitles`) to do without them. Lyrics
you paste always come first. Subtitles YouTube made automatically are never used.

Some lyric videos have the words in the picture already, and the karaoke lines would land on top of them:
choose another background for those.

**From the editor:** open the song, let it be recognised with the **Lyrics** preset, correct and translate it as you
like (**Best quality…** too), then **Export → Karaoke video…**. It uses the lines exactly as they are there.

**English by** decides who translates a Japanese song: *Normal* fills in lines that have no English yet, *Best quality*
has several translators vote on every line. Lines you wrote or approved always stay.

**Take the singer out** leaves the music to sing along to. The voices are separated and subtracted, so the rest of the
music stays as it is; backing vocals go too. It uses the high quality separation when installed, else Spleeter, which
leaves traces of the voice. The video is then named `(sing along)` instead of `(lyrics)`.

**An English song** gets two rows of text. The line being sung lights up syllable by syllable, and the next one already
waits in the other row, so you can read ahead; untick *The next line* for one row. Long lines are shown in two parts.
Paste the real lyrics if you have them: they are used as written, `[Chorus]` labels are dropped and a line marked
`(x2)` is sung twice. Kotowanko tells you about singing that isn't in your sheet.

**A Japanese song** shows the background fitted over a
blurred copy of itself (any size or shape), with the Japanese and the romaji under it lighting up as they are sung, and
English at the bottom. Choose which of the three to show. The song is recognised in lyrics mode and the English
comes from your local translator. The song and the background are only read.

Sung lyrics are often misheard, so **paste the real lyrics** if you have them: they are used exactly as written
and only their timing comes from the song. Kotowanko turns both the lyrics and what it heard into kana by
pronunciation, lines them up, and gives every character the moment it is sung (English words are read the way
Japanese singers say them: KNOCK → ノック). Sheets that interleave each line with romaji and a translation are
understood: the romaji is dropped and the translation becomes that line's English. Lines it couldn't find in
the song are flagged and timed between their neighbours. Write repeats out in full.

Without pasted lyrics, **Fix lyrics in the editor** opens the song with what was heard: correct the lines, then
make the video again; your corrections are used (tick *Listen to the song again* only to start over). Lone
はい/うん lines that only one recogniser heard over the music are removed (Ctrl+Z restores them).
The video is checked before it's saved: same length as the song, and the lyrics visible when sung.

```fish
kotowanko lyric-video song.flac cover.jpg -o "song (lyrics).mp4"
kotowanko lyric-video song.flac cover.jpg --lines karaoke,romaji --size 1280x720
kotowanko lyric-video song.flac cover.jpg --lyrics lyrics.txt     # the real lyrics, timed to the song
kotowanko lyric-video song.flac cover.jpg --language en           # an English song (or paste its lyrics)
kotowanko lyric-video song.flac "music video.mkv"                 # a video behind the lyrics, in step with the song
kotowanko lyric-video "music video.mkv"                           # a music video with its own picture and sound
kotowanko lyric-video "https://youtu.be/…"                        # a song on YouTube (quotes: links hold ? and &)
kotowanko lyric-video song.flac "https://youtu.be/…"              # its music video behind it, in step
kotowanko lyric-video song.flac --no-singer                       # to sing along to, with the song's own cover
kotowanko lyric-video song.flac cover.jpg --model best            # several translators vote on the English
```

A 96-second song rendered in 16 s at 1080p once recognised (over a video about the same).

## Translate styled ASS or SSA

```fish
kotowanko translate file.ass --project Show.koto --export ass --output-dir ~/Subtitles
kotowanko export Show.koto --format ass --languages en+ja --output-dir ~/Subtitles
```

The first command creates `file.en.ass`. Use an existing output directory.
The project stores a copy of the source, so later exports work after you
move it. For a single ASS/SSA source, `--languages ja` (the export default)
reproduces the original, and `--languages en` replaces only translated Text
fields. Original event order, times, styles, speaker names, margins, effects,
attachments and line endings stay intact. Export uses the source encoding
and reports an error if it cannot represent the translation.

For `en+ja`, the English and original Japanese share one event, separated
by an ASS line break and style reset. This preserves the original styles
and event count. The generated ASS layout options apply to newly styled
tracks, including exports with readings.

Comments, positioned signs and drawings stay hidden and unchanged. Karaoke
stays in Japanese unless you translate with `--include-karaoke`. Keep inline
tags and line breaks when editing translations. If they are missing or out
of order, export keeps the original event and reports the line number.
Check export details for these fallbacks even when verification succeeds.

## Best quality: several translators vote

**Translate → Best quality…** translates every line (or the lines you selected) with several translators on this
computer, one after the other, and keeps the version they agree on. It is slow (six to eight minutes an episode) and
everything stays here. Approved and hand-edited lines are not touched, and Ctrl+Z undoes the whole pass. The entry
appears once a vote is set up, with at least three different translators:

```fish
kotowanko models add-translator index --gguf Index-Translate-35B-A3B-preview.IQ4_XS.gguf --fit-memory \
    --server-arg=--chat-template-kwargs --server-arg='{"enable_thinking":false}' \
    --server-arg=--reasoning-budget --server-arg=0
kotowanko models add-translator best --vote plamo-3-translate,index,gemma4 --label "Best quality"
kotowanko translate episode.koto --model best --force
```

Different models are what helps; copies of one model agree with each other. A model that would leave less than 3 GB of
memory free sits out, and the result says so.

## Polish the translation (second pass)

PLaMo translates a few lines at a time and can't follow instructions, so it sometimes translates idioms word
for word, loses who is talking to whom, or misreads a line. **Translate → Polish…** gives the
whole episode to a stronger model that reads scenes in context and fixes only what is wrong.

- **Claude** or **Codex** use your own installed `claude` / `codex` CLI and its login. The episode's Japanese
  lines, their English, the series names and the show description are sent to Anthropic or OpenAI, so the
  dialog asks you to confirm every time. The CLI runs with no tools in an empty folder.
- **Local** uses an instruction model on this computer (register one with `models add-translator
  --format json-batch`). Nothing leaves the machine.

Lines you wrote, approved or that were spoken in English are never changed. Each changed line shows
"polished by … · first draft: …" under the English box, so you can compare and undo (Ctrl+Z undoes the whole
pass). Lines where the reviewer thinks the Japanese was misheard are flagged; press **N** to step through
them. Running it again only sends lines that changed since.

```fish
kotowanko review episode.koto --with claude            # or --with codex, --with local:<model id>
kotowanko review episode.koto --with claude --model opus
```

The reviewer also gets the dictionary meaning of idioms, proverbs and slang found in each line (offline
JMdict). PLaMo doesn't: it copies such notes word for word.

## Translate with Claude or Codex

**Translate → Translate with Claude/Codex…** has your installed `claude` or `codex` CLI translate the Japanese itself,
instead of PLaMo. Choose **Whole episode**, or select lines in the list first (Shift+click for a range,
Ctrl+click for single lines) and choose **Selected lines**. The dialog says what will be sent and asks you to
confirm every time: the Japanese lines, about 20 lines around them as context (with the English you are
keeping), the series names and the show description go to Anthropic or OpenAI under your login.

Lines you wrote or approved are never changed, and Ctrl+Z undoes the whole run. The model sees a scene of up to
60 lines per request, three requests at a time: a 24-minute episode takes about a minute with Claude Opus.

```fish
kotowanko translate episode.koto --provider claude --model opus --force   # the whole episode, replacing drafts
kotowanko translate episode.koto --provider codex --segments ID1,ID2      # only these lines (see `segments`)
```

Without `--force`, only lines with no current translation are sent.

## Series translation memory and terms

```fish
kotowanko names series Show.koto "Show"
kotowanko names set ドラゴンバンク "Dragon Bank" --kind term --series "Show"
kotowanko names set 人材派遣 "staffing agency" --kind term --series "Show"
kotowanko translate Show.koto --target en
```

Translation checks the current project and same-series projects in the
projects folder for the requested language. Matching ignores whitespace,
width and punctuation. Only current, nonempty manual or approved translations
supply memory. Approved entries win ties with manual entries. A match can
replace machine output and records its source project and segment under
state `memory`. An incompatible inline tag structure requires translation.
A complete memory match needs no model. Locked, manual and approved lines
stay protected even with `--force`.

Enabled terms match literal Japanese phrases and travel with names in the
PLaMo PFML3 glossary or JSON batch prompt. Use `--names off` to disable
both for one run. Translation memory remains active.

## Queue

Add individual files or whole folders. Folders are searched recursively.
Use a separate output directory to keep subtitles apart from your media.

```fish
kotowanko queue add "Season 1" --translate en --languages ja,en --names auto --output-dir Subtitles
kotowanko queue list
kotowanko queue run
```

The queue recognises all pending episodes before translating any of them.
This lets automatic series names draw on the whole season. Press **Ctrl+C**
once to stop after the current step. Run `kotowanko queue run` again to
resume, including after a crash or an interrupted `kotowanko batch`.
Saved recognition and current translations are reused by default. Only
one runner can work at a time. Jobs added during a run wait for the next run.

**Make subtitles…** on the Home page uses the same queue. After you choose the episodes it asks:

- **Subtitles**: English, Japanese, romaji.
- **English**: the normal translator, or **Best quality** once a vote is set up (see above).
- **Polish with**: nobody, a local model, or Claude/Codex. Those two need a tick every time, because the lines are sent.
- **Characters**: whether the series' characters were looked up, and a button to do it.
- **Done before** (only when some were): keep the lines and do what is missing, translate again, or listen and translate
  again. Lines you edited or approved are always kept. In the terminal: `--retranslate` and `--redo-recognition`.
- **Existing files** (only when there are some): those episodes are left out unless you tick **Replace them**.

![The Make subtitles window](screenshots/make-subtitles.png)

If it is interrupted, pick the same files again (or run `kotowanko queue run`): finished episodes are left out and the
rest continue.

`batch` adds and runs just the requested folder. `subtitle` remains a
standalone command. Queue jobs accept the same options as `batch`, including
`--preset`, `--stream`, `--model`, `--redo-recognition` and `--overwrite`.
The default is Japanese SRT beside each media file.

Adding the same file and options again reports a skip. To replace finished
subtitles, explicitly add the files with `--overwrite`. Otherwise a file
that already exists is reported as a failure and left alone. Publication
uses temporary files and hard links in the output directory, so choose a
filesystem that supports hard links when you can; on others (exFAT, some network shares) it falls back to an exclusive create or a copy plus atomic rename.

```fish
kotowanko queue list --json
kotowanko queue retry
kotowanko queue run --json
kotowanko queue remove 12
kotowanko queue clear-done
```

After fixing a problem, `retry` requeues failed jobs from their last saved
step. Use the ID from `list` to remove a job. Clearing completed jobs removes
their queue records and leaves projects and exported files in place.
The queue lives in `$XDG_DATA_HOME/kotowanko/queue.sqlite`. The JSON list
includes states, errors, attempts and file verification details. A normal
JSON run reports `done` and `failed` arrays.

## Series names

The series normally comes from the filename. For example, `[Group] Show - 01
(1080p).mkv` becomes “Show”. Use **Translate → Names… → Change series…** to correct it.
In automatic mode a translated batch recognises episodes before translation,
so names found later can help earlier dialogue.

Dictionary tags, honorifics, titles and repetition provide heuristic evidence.
Spellings can come from existing translations or kana romanisation. ReazonSpeech
uses stronger evidence for recognition hints, including user entries, high
confidence or appearances in multiple episodes. New hints can cause another
recognition pass on untouched projects. Projects with user edits are protected
from that automatic pass.

```fish
kotowanko names series Show.koto "Show"
kotowanko names build Show.koto --romanize-kanji on
kotowanko names off 桐 --input Show.koto
kotowanko translate Show.koto --force
```

Guessed kanji readings are off by default because names have multiple readings.
A guess contradicted by previous translations can stay disabled. Correct a
misheard name in Japanese first. For a spelling change, fix the glossary and
use `--force` to refresh machine translations.

The translator sometimes writes a name's romanised reading although the glossary
gives other English. After translation, the reading is replaced by the glossary
English. A localised name, where the English is not the reading, also loses an
attached Japanese honorific. To drop honorifics after every glossary name, for
example to match a release that never uses them, set it per series:

```fish
kotowanko names honorifics drop --series "Show"
kotowanko translate Show.koto --force
```

**Optional anime cast search** uses AniList. Before a series is recognised for the first time (editor or
one-step subtitles), the app asks once whether to look up its characters: knowing the names helps it hear and
spell them right. Only the title you confirm is sent. Your answer is remembered per series; **Translate → Names… →
Look up cast online…** can do it later. The CLI prints a tip instead (`--never` stops it, and the app's question,
for that series) and sends `--title` or the inferred series immediately. Replace `ID` below with a search
result to fetch that cast.

```fish
kotowanko names lookup --series "Show" --title "Show"
kotowanko names lookup --series "Show" --anilist-id ID
kotowanko names lookup --series "Show" --never
```

Review imported Japanese names, readings and nicknames. Common words can be
disabled until you enable them. Main and supporting characters guide
recognition with Haas or ReazonSpeech, in the editor, in one-step subtitles and in `kotowanko transcribe`
(`--names off` leaves them out). Your own entries survive imports.

## Dictionary

In the editor, the **Words** panel under the video shows each word as a chip. Click one to see its
dictionary entry, the meanings of its kanji and, for names, their readings. Compounds the dictionary
knows (計算高い) are joined into one chip. **Jisho ↗** opens the word on jisho.org in your browser. That is
the panel's only online action, and it happens only when you click it. **Export → Anki…** exports the project's
vocabulary.

Install the dictionary from the **Models** page (**Data packs**), or run `kotowanko dict install` once to download JMdict (English), KANJIDIC2 and
JMnedict from EDRDG over HTTP (about 25 MB, CC BY-SA 4.0). Rerun after an
interruption to resume. The offline SQLite index takes about 244 MB in
`$XDG_DATA_HOME/kotowanko/dicts/jmdict`. Set `KOTOWANKO_DICT_DIR` to move the
installation location. Lookups and exports run locally.

```fish
kotowanko dict info
kotowanko dict lookup 計算高い --json
kotowanko dict kanji 学
kotowanko dict names 祁答院
kotowanko dict export-anki Show.koto --output words.tsv
```

Anki export requires UniDic. Import the UTF-8 file with tabs and HTML enabled.
Map the seven fields in order to word, hiragana, short meaning, part of speech,
highlighted Japanese example, current English translation, and source with time.
Each content word uses its first example. Review ambiguous readings and senses.
Use `--include-names` for proper names, `--min-len 2` to skip one-character
words, `--source-id ID` for one source, and `--overwrite` to replace a TSV.

With kanji name romanisation enabled, the glossary prefers a JMnedict reading
when at least 75% of readings for that spelling agree. This is a heuristic.
A guess contradicted by the translation stays disabled.

## Subtitle formats and video

**Export → Preview** shows the selected export language in the built-in player as styled ASS, exactly as libass
will render it. **Furigana** exports kanji with their readings in parentheses: 計算(けいさん)高(たか)い.

**Export → Save subtitles…** in the editor writes SRT, ASS, WebVTT, LRC or text. Each file is read back and compared with
the project. Choose **English + Japanese** in the language list for a bilingual ASS: English at the bottom
and Japanese at the top, or `--layout stacked` for Japanese just above the English. **English + Japanese +
romaji** adds small romaji. Text from a model or a file can never turn into ASS styling tags or WebVTT
markup.

**Export → Video…** makes a copy of the video with subtitles:

- **Add subtitle tracks** writes a new MKV in seconds. The picture and sound are copied unchanged, and
  players let you switch tracks. The result is checked: every original stream is present, packet counts
  match, the duration agrees, and each new track reads back with its language tag.
- **Burn into the picture** re-encodes for TVs and devices without subtitle support. It uses the GPU
  (VAAPI HEVC on the discrete card) when that works, otherwise x264. The result is checked: duration,
  codec, copied audio, and frames compared at subtitle times against frames between lines.

The original file is never changed. Output is saved only after it passes its check.

```fish
kotowanko export Show.koto --format ass --languages en+ja
kotowanko mux "Episode 01.mkv" --languages en+ja,en,ja                 # → Episode 01.kotowanko.mkv
kotowanko burn "Episode 01.mkv" --language en --encoder auto           # → Episode 01.burned-en.mkv
```

## Export and storage

SRT export joins translation continuations. For machine timing it aims for a
0.2 s lead-in, 0.3 s lead-out, 1 s minimum duration and 0.04 s gap where space
permits. It never shortens a line below its spoken end. To skip this padding,
use `kotowanko export Show.koto --format srt --languages en --raw-timing`.
Untimed text projects export to TXT. Use separate output directories for
episodes with the same filename.

Projects, glossaries, dictionaries and imported runtimes live under
`$XDG_DATA_HOME/kotowanko` (normally `~/.local/share/kotowanko`). Back up
`projects/` and `glossaries/` with the app closed. The extracted audio cache
at `~/.cache/kotowanko/audio` can be deleted when idle. Settings use
`~/.config/kotowanko`. Recognition workers exit after their jobs. External
players opened with **Play** remain under your control.

Use `--help` for command options and `--json` on subcommands for scripts.
Exit codes are 0 success, 1 error, 2 usage, 3 missing resource, 4 verification
failure and 130 cancellation.
