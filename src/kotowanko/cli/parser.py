"""The argument parser: every command and its options (the commands live in the modules beside this)."""

from __future__ import annotations

import argparse

from .. import __version__
from ..asr import presets
from ..services import export as export_svc
from .batch import cmd_batch, cmd_queue, cmd_subtitle
from .data import cmd_dict, cmd_get_unidic, cmd_install_pack
from .output import cmd_burn, cmd_export, cmd_mux, cmd_romanize
from .recognition import (
    cmd_consensus,
    cmd_cut_lines,
    cmd_crosscheck,
    cmd_diagnose,
    cmd_diarize,
    cmd_doctor,
    cmd_edit,
    cmd_escalate,
    cmd_haas_weights,
    cmd_models_list,
    cmd_presets,
    cmd_probe,
    cmd_resegment,
    cmd_second_listen,
    cmd_segments,
    cmd_transcribe,
)
from .songs import cmd_lyric_video, cmd_lyrics
from .translation import (
    cmd_add_translator,
    cmd_evaluate,
    cmd_import_runtime,
    cmd_names,
    cmd_notes,
    cmd_review,
    cmd_translate,
    cmd_translators,
)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="kotowanko", description="ことわんこ！ Japanese transcription workstation")
    p.add_argument("--version", action="version", version=f"kotowanko {__version__}")
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--json", action="store_true", help="machine-readable output")
    sub = p.add_subparsers(dest="cmd", required=True)

    dictionary = sub.add_parser("dict", help="offline Japanese dictionaries and study cards")
    operations = dictionary.add_subparsers(dest="operation", required=True)
    for op in ("install", "info", "lookup", "kanji", "names", "export-anki"):
        command = operations.add_parser(op, parents=[common])
        command.set_defaults(func=cmd_dict)
        if op in ("lookup", "kanji", "names"):
            command.add_argument("text")
        elif op == "export-anki":
            command.add_argument("project")
            command.add_argument("--output", required=True)
            command.add_argument("--overwrite", action="store_true")
            command.add_argument("--include-names", action="store_true")
            command.add_argument("--min-len", type=int, default=1)
            command.add_argument("--source-id")

    d = sub.add_parser("doctor", parents=[common], help="check tools, GPU, engines; run a small real inference")
    d.add_argument("--no-inference", action="store_true", help="skip the inference check")
    d.add_argument("--model", action="append", help="model id to test (repeatable; default all)")
    d.add_argument("--sample", help="media file whose first 10 s are used instead of a synthetic tone")
    d.set_defaults(func=cmd_doctor)

    m = sub.add_parser("models", help="model management")
    msub = m.add_subparsers(dest="mcmd", required=True)
    ml = msub.add_parser("list", parents=[common], help="list installed engines and weights")
    ml.set_defaults(func=cmd_models_list)
    mh = msub.add_parser("haas-weights", parents=[common],
                         help="recognise with further trained Haas weights (no folder: say which are used)")
    mh.add_argument("folder", nargs="?", help="folder with the weights, in the haas-ja pack's format")
    mh.add_argument("--original", action="store_true", help="back to the weights of the haas-ja pack")
    mh.set_defaults(func=cmd_haas_weights)
    mr = msub.add_parser("import-runtime", parents=[common],
                         help="copy an existing llama.cpp build into Kotowanko's runtime dir")
    mr.add_argument("source", help="directory containing llama-server")
    mr.add_argument("--name", default="llama.cpp-plamo")
    mr.set_defaults(func=cmd_import_runtime)
    ma = msub.add_parser("add-translator", parents=[common], help="register a local translation model")
    ma.add_argument("id")
    ma.add_argument("--gguf", help="GGUF weights (Kotowanko starts llama-server on loopback)")
    ma.add_argument("--url", help="existing OpenAI-compatible server, e.g. http://127.0.0.1:11434")
    ma.add_argument("--remote-model", help="model name on that server")
    ma.add_argument("--format", choices=["plamo", "json-batch"], default="json-batch")
    ma.add_argument("--runtime", default="llama.cpp-plamo")
    ma.add_argument("--context", type=int, default=8192)
    ma.add_argument("--n-cpu-moe", type=int, default=0,
                    help="MoE models larger than VRAM: keep the expert weights of the first N layers in RAM")
    ma.add_argument("--fit-memory", action="store_true",
                    help="model larger than free VRAM: put what fits on the GPU and the rest in RAM (automatic)")
    ma.add_argument("--lora", help="trained add-on for --gguf (a GGUF LoRA)")
    ma.add_argument("--server-arg", action="append", default=[], metavar="OPTION",
                    help="one more llama-server option for --gguf; repeat for each word (--server-arg=--reasoning-budget "
                         "--server-arg=0)")
    ma.add_argument("--vote", metavar="ID,ID,ID", help="instead of --gguf/--url: these translators, one after the other, "
                                                       "vote on every line (slow, best quality)")
    ma.add_argument("--license")
    ma.add_argument("--label")
    ma.add_argument("--default", action="store_true")
    ma.set_defaults(func=cmd_add_translator)
    mu = msub.add_parser("get-unidic", parents=[common],
                         help="download UniDic 3.1 for readings/romaji (shows size and license first)")
    mu.add_argument("--yes", action="store_true", help="confirm the download")
    mu.set_defaults(func=cmd_get_unidic)
    mi = msub.add_parser("install", parents=[common],
                         help="install an optional data pack (shows source, size and license first; no pack: list)")
    mi.add_argument("pack", nargs="?")
    mi.add_argument("--yes", action="store_true", help="confirm the download")
    mi.set_defaults(func=cmd_install_pack)
    mt = msub.add_parser("translators", parents=[common], help="list configured translation models")
    mt.set_defaults(func=cmd_translators)

    pr = sub.add_parser("presets", parents=[common], help="list recognition presets")
    pr.set_defaults(func=cmd_presets)

    pb = sub.add_parser("probe", parents=[common], help="show streams of a media file")
    pb.add_argument("media")
    pb.set_defaults(func=cmd_probe)

    t = sub.add_parser("transcribe", parents=[common], help="recognise Japanese speech into a project")
    t.add_argument("media")
    t.add_argument("--replace-anyway", action="store_true",
                   help="replace the current lines even when this run hears far fewer (normally they are kept)")
    t.add_argument("--language", help="default: the preset's (Japanese, or English for lyrics-en)")
    t.add_argument("--preset", default=presets.default_preset(), help=", ".join(presets.PRESETS))
    t.add_argument("--mode", choices=["speech", "lyrics"], default="speech")
    t.add_argument("--model", help="override model id (see `models list`)")
    t.add_argument("--stream", type=int, help="absolute audio stream index (see `probe`)")
    t.add_argument("--start", help="range start, e.g. 1:30 or 90.5")
    t.add_argument("--end", help="range end")
    t.add_argument("--channel", default="auto", choices=["auto", "mix", "left", "right", "center", "mid", "side"],
                   help="auto: the centre channel of 5.1 audio (where the dialogue is), else the downmix")
    t.add_argument("--project", help="project file (.koto); default ~/.local/share/kotowanko/projects/")
    t.add_argument("--prompt", help="initial prompt/context hint (names, terms)")
    t.add_argument("--hotwords", help="hotwords hint")
    t.add_argument("--names", choices=["use", "off"], default="use",
                   help="use (default): also give the series' known names as hints (Haas and ReazonSpeech); off: only yours")
    t.add_argument("--threads", type=int)
    t.add_argument("--no-split", action="store_true", help="keep the recogniser's long segments")
    t.add_argument("--no-vad-clip", action="store_true", help="do not snap line timing to detected speech")
    t.add_argument("--export", action="append", choices=list(export_svc.FORMATS), help="also export (repeatable)")
    t.add_argument("--output-dir", help="export directory (default: next to the media)")
    t.add_argument("--overwrite", action="store_true")
    t.set_defaults(func=cmd_transcribe)

    e = sub.add_parser("export", parents=[common], help="export a project")
    e.add_argument("project")
    e.add_argument("--format", required=True, choices=list(export_svc.FORMATS))
    e.add_argument("--languages", default="ja")
    e.add_argument("--output", help="explicit output file (single language)")
    e.add_argument("--output-dir")
    e.add_argument("--timestamps", action="store_true", help="TXT: prefix timestamps")
    e.add_argument("--raw-timing", action="store_true",
                   help="SRT: exact recognised times (no 0.3 s lead-out / 1 s minimum display)")
    e.add_argument("--layout", default="top", choices=list(export_svc.ASS_LAYOUTS),
                   help="ASS with two languages (en+ja): second language at the top, or stacked above")
    e.add_argument("--overwrite", action="store_true")
    e.set_defaults(func=cmd_export)

    lv = sub.add_parser("lyric-video", parents=[common],
                        help="a song and a picture or video → a karaoke video (Japanese with romaji and English, or English)")
    lv.add_argument("song", help="audio (or video) file with the song (only read), or a YouTube link")
    lv.add_argument("background", nargs="?",
                    help="picture, video or YouTube link behind the lyrics (any size: fitted over a blurred fill; default: "
                         "the song's own video or cover). A video plays without its sound, in step with the song when the song "
                         "is in it, and repeats when it is too short")
    lv.add_argument("-o", "--output", help="video to write (.mp4 or .mkv; default: '<song> (lyrics).mp4', or "
                                           "'(sing along)' with --no-singer; for a link in Videos/Kotowanko)")
    lv.add_argument("--no-singer", action="store_true",
                    help="take the singer out of the sound, to sing along (needs a vocal separation pack)")
    lv.add_argument("--language", choices=["ja", "en"],
                    help="what is sung (default: English when --lyrics is plainly English, else Japanese)")
    lv.add_argument("--lines",
                    help="what to show. Japanese: karaoke (lighting up as sung) or ja, romaji, en (default all three). "
                         "English: karaoke, next (the next line, to read ahead; default both)")
    lv.add_argument("--lyrics", help="text file with the real lyrics: used as the text, only the timing comes from "
                                     "the song (sheets with romaji and translation lines are understood)")
    lv.add_argument("--no-subtitles", action="store_true",
                    help="YouTube: do not take the lyrics from the subtitles the uploader wrote (they are used when they "
                         "are what is sung)")
    lv.add_argument("--project", help="lyrics project to use or create (default: the song's project)")
    lv.add_argument("--again", action="store_true", help="recognise again even if the project has lyrics")
    lv.add_argument("--no-second", action="store_true", help="skip the second hearing (faster, fewer flags)")
    lv.add_argument("--model", help="translator for the English that is missing (default: the default translator). One "
                                    "where several vote also does again what a single translator wrote")
    lv.add_argument("--size", default="1920x1080")
    lv.add_argument("--fps", type=int, help="frames per second (default: the background video's own, else 30)")
    lv.add_argument("--overwrite", action="store_true")
    lv.set_defaults(func=cmd_lyric_video)

    ly = sub.add_parser("lyrics", parents=[common],
                        help="songs: separate vocals, recognise, mark uncertain lines/repeats (no guessing)")
    ly.add_argument("target", help="media file (recognises in lyrics mode first) or a project")
    ly.add_argument("--project")
    ly.add_argument("--start")
    ly.add_argument("--end")
    ly.add_argument("--stream", type=int)
    ly.add_argument("--language", choices=["ja", "en"], default="ja", help="what is sung (default ja)")
    ly.add_argument("--no-second", action="store_true", help="skip the second recogniser (faster, fewer checks)")
    ly.set_defaults(func=cmd_lyrics)

    sl = sub.add_parser("second-listen", parents=[common],
                        help="catch missed speech and English the first recognition dropped (audio only)")
    sl.add_argument("project")
    sl.set_defaults(func=cmd_second_listen)

    cs = sub.add_parser("consensus", parents=[common],
                        help="slow, opt-in: hear every line with two more recognisers and keep the agreed version")
    cs.add_argument("project")
    cs.add_argument("--all", action="store_true",
                    help="every line, not only the slower half (measured no better, twice as slow)")
    cs.add_argument("--fast", action="store_true",
                    help="Whisper large-v3 hears several lines at once: ~3x faster, keeps ~85%% of the gain")
    cs.set_defaults(func=cmd_consensus)

    lc = sub.add_parser("cut-lines", parents=[common],
                        help="cut overlong lines where a sentence ends or the voice pauses (runs by itself after "
                             "recognition; for older projects)")
    lc.add_argument("project")
    lc.set_defaults(func=cmd_cut_lines)

    dg = sub.add_parser("diagnose", parents=[common],
                        help="why is a sentence missing? what recognition and second listen did at a time")
    dg.add_argument("project")
    dg.add_argument("--at", required=True, help="time in the episode: 252, 4:12 or 0:04:12.5")
    dg.add_argument("--window", type=float, default=3.0, help="seconds around it to show (default 3)")
    dg.set_defaults(func=cmd_diagnose)

    rv = sub.add_parser("review", parents=[common],
                        help="second pass: a stronger model fixes mistranslations and literal idioms "
                             "(claude/codex send lines to Anthropic/OpenAI through your installed CLI)")
    rv.add_argument("project")
    rv.add_argument("--with", dest="reviewer", required=True,
                    help="claude | codex | local:<model id> (see `models translators`)")
    rv.add_argument("--model", help="model for the CLI, e.g. opus or sonnet (default: the CLI's own setting)")
    rv.add_argument("--force", action="store_true", help="review lines this reviewer already reviewed")
    rv.add_argument("--series", help="series for names and show description (default: from the file name)")
    rv.add_argument("--parallel", type=int, default=3, help="requests at once for claude/codex (default 3)")
    rv.set_defaults(func=cmd_review)

    dz = sub.add_parser("diarize", parents=[common], help="label lines by speaker (who speaks when; heuristic)")
    dz.add_argument("project")
    dz.add_argument("--speakers", type=int, help="number of speakers if you know it")
    dz.add_argument("--threshold", type=float, default=0.9, help="clustering threshold (higher = fewer speakers)")
    dz.set_defaults(func=cmd_diarize)

    es = sub.add_parser("escalate", parents=[common],
                        help="try harder on one line: re-recognise it from cleaned-up audio with each recogniser")
    es.add_argument("project")
    es.add_argument("segment", help="segment id (see `kotowanko segments P --json`)")
    es.add_argument("--variants", help="comma list: voice-band,denoise-gtcrn,denoise-dpdfnet,vocals (default: all installed)")
    es.add_argument("--presets", help="comma list (default: haas if installed, reazon, accurate)")
    es.add_argument("--window", type=float, default=5.0, help="minimum passage length in seconds")
    es.set_defaults(func=cmd_escalate)

    mx = sub.add_parser("mux", parents=[common],
                        help="new MKV with subtitle tracks added (video/audio copied unchanged, verified)")
    mx.add_argument("media")
    mx.add_argument("--project", help="project (default: the media's project)")
    mx.add_argument("--languages", default="en",
                    help="comma list of tracks; join with + for one bilingual ASS track, e.g. en+ja,en,ja")
    mx.add_argument("--format", default="auto", choices=["auto", "srt", "ass"],
                    help="auto: ASS for bilingual tracks, SRT otherwise")
    mx.add_argument("--subs", action="append", default=[], metavar="FILE[:LANG[:TITLE]]",
                    help="add an existing subtitle file as well (LANG is a 3-letter code, e.g. eng)")
    mx.add_argument("--default", type=int, default=1, help="which added track is the default (1-based, 0 = none)")
    mx.add_argument("--replace-subs", action="store_true", help="drop the source's own subtitle tracks")
    mx.add_argument("--quick", action="store_true", help="skip the packet-count check")
    mx.add_argument("--output", help="output .mkv (default: <media>.kotowanko.mkv next to the media)")
    mx.add_argument("--overwrite", action="store_true")
    mx.set_defaults(func=cmd_mux)

    bn = sub.add_parser("burn", parents=[common], help="re-encode with subtitles drawn into the picture (verified)")
    bn.add_argument("media")
    bn.add_argument("--project", help="project (default: the media's project)")
    bn.add_argument("--language", default="en", help="e.g. en, or en+ja for bilingual")
    bn.add_argument("--subs", help="burn this subtitle file instead of exporting from the project")
    bn.add_argument("--layout", default="top", choices=list(export_svc.ASS_LAYOUTS))
    from ..services.video import ENCODERS
    bn.add_argument("--encoder", default="auto", choices=list(ENCODERS),
                    help="auto: GPU (VAAPI HEVC) when it works, else libx264")
    bn.add_argument("--quality", type=int, help="CRF (x264/x265) or QP (VAAPI); lower is better, default 18-20")
    bn.add_argument("--audio", default="all", help="all, none, or an audio track number (0-based)")
    bn.add_argument("--output", help="output .mkv/.mp4 (default: <media>.burned-<lang>.mkv next to the media)")
    bn.add_argument("--overwrite", action="store_true")
    bn.set_defaults(func=cmd_burn)

    tr = sub.add_parser("translate", parents=[common],
                        help="translate a project, ASS/SSA, SRT, TXT or stdin (-): locally, or with your claude/codex CLI")
    tr.add_argument("input", help="project.koto, subtitles.ass/.ssa/.srt, text.txt or - for stdin")
    tr.add_argument("--target", default="en")
    tr.add_argument("--provider", default="local", choices=["local", "claude", "codex"],
                    help="local (default; nothing leaves the machine), or claude / codex: your installed CLI "
                         "translates and the lines are sent to Anthropic / OpenAI")
    tr.add_argument("--model", help="local: translation model id (see `models translators`); "
                                    "claude/codex: the CLI's model (e.g. opus, sonnet)")
    tr.add_argument("--segments", help="only these segment ids, comma-separated (see `segments`)")
    from ..translate.providers import STYLES
    tr.add_argument("--style", default="natural", choices=list(STYLES))
    tr.add_argument("--encoding", help="override detected text encoding (e.g. cp932, euc_jp)")
    tr.add_argument("--project", help="project file to create/use for subtitle or text input")
    tr.add_argument("--include-karaoke", action="store_true", help="also translate ASS karaoke events")
    tr.add_argument("--force", action="store_true", help="re-translate current machine lines (never approved/manual)")
    tr.add_argument("--context", type=int, default=20, help="previous lines given to the translator as context")
    tr.add_argument("--no-sentence-units", action="store_true",
                    help="translate each subtitle piece alone instead of whole recognised sentences")
    tr.add_argument("--names", default="auto", choices=["auto", "use", "off"],
                    help="series name glossary: auto = refresh from all episodes and use (default)")
    tr.add_argument("--series", help="series this project belongs to (default: from the media file name)")
    tr.add_argument("--scene", help="optional note for the translator about the setting (PLaMo context), "
                                    "e.g. 'TV drama about two friends founding a startup'")
    tr.add_argument("--no-idioms", action="store_true",
                    help="do not give the translator the dictionary meaning of idioms and set phrases in a line")
    tr.add_argument("--export", action="append", choices=list(export_svc.FORMATS))
    tr.add_argument("--output", help="explicit output file (single export)")
    tr.add_argument("--output-dir")
    tr.add_argument("--overwrite", action="store_true")
    tr.set_defaults(func=cmd_translate)

    nt = sub.add_parser("notes", parents=[common],
                        help="mark puns and twisted idioms (offline dictionary; heuristic, finds few)")
    nt.add_argument("project")
    nt.set_defaults(func=cmd_notes)

    nm = sub.add_parser("names", parents=[common], help="series name glossary (built automatically; edit here)")
    nsub = nm.add_subparsers(dest="names_cmd", required=True)
    nb = nsub.add_parser("build", parents=[common], help="find names in all episodes of a series")
    nb.add_argument("inputs", nargs="*", help="projects (.koto) or media files of the series")
    nb.add_argument("--series", help="series name (default: from the file name); also assigns the inputs to it")
    nb.add_argument("--romanize-kanji", choices=["on", "off"],
                    help="give kanji names without English their romanised reading (a guess; saved per series)")
    nk = nsub.add_parser("lookup", parents=[common],
                         help="ONLINE, only when you run it: look up the official cast on AniList (sends the title)")
    nk.add_argument("input", nargs="?", help="a project or media file of the series")
    nk.add_argument("--series")
    nk.add_argument("--title", help="search with this title instead of the series name")
    nk.add_argument("--anilist-id", type=int, help="import the cast of this AniList show (from the search list)")
    nk.add_argument("--never", action="store_true",
                    help="send nothing; the app and the tips stop asking about this series")
    nl = nsub.add_parser("list", parents=[common], help="show a series glossary")
    nl.add_argument("input", nargs="?", help="a project or media file of the series")
    nl.add_argument("--series")
    ns = nsub.add_parser("set", parents=[common], help="set the English for a name or term (yours is never overwritten)")
    ns.add_argument("source", help="Japanese as written, e.g. ガク")
    ns.add_argument("english")
    ns.add_argument("--kind", default="person", choices=["person", "place", "other", "term"])
    ns.add_argument("--input", help="a project or media file of the series")
    ns.add_argument("--series")
    for name, helptext in (("on", "use an entry"), ("off", "stop using an entry"), ("remove", "delete an entry")):
        x = nsub.add_parser(name, parents=[common], help=helptext)
        x.add_argument("source")
        x.add_argument("--input", help="a project or media file of the series")
        x.add_argument("--series")
    nsg = nsub.add_parser("suggest", parents=[common],
                          help="names recognition misheard: sound-alikes of the looked-up cast (suggestions)")
    nsg.add_argument("input", nargs="?", help="a project or media file of the series")
    nsg.add_argument("--series")
    nsg.add_argument("--accept", nargs="*", metavar="SOURCE",
                     help="make these suggestions your entries (no SOURCE: all of them)")
    nh = nsub.add_parser("honorifics", parents=[common],
                         help="keep or drop Japanese honorifics after glossary names in English (saved per series)")
    nh.add_argument("mode", nargs="?", choices=["keep", "drop"], help="omit to show the current setting")
    nh.add_argument("--input", help="a project or media file of the series")
    nh.add_argument("--series")
    nse = nsub.add_parser("series", parents=[common], help="show or set which series a project belongs to")
    nse.add_argument("project")
    nse.add_argument("name", nargs="?")
    nm.set_defaults(func=cmd_names)

    from ..japanese.romaji import LONG_STYLES, SYSTEMS
    rz = sub.add_parser("romanize", parents=[common], help="romaji or kana for a project, SRT, TXT, text or stdin")
    rz.add_argument("input", nargs="?", default="-", help="project.koto, subtitles.srt, text.txt or - (stdin)")
    rz.add_argument("--text", help="romanize this string directly")
    rz.add_argument("--system", default="hepburn", choices=list(SYSTEMS))
    rz.add_argument("--long-vowels", default="macron", choices=list(LONG_STYLES))
    rz.add_argument("--kana", choices=["hiragana", "katakana"], help="output kana instead of romaji")
    rz.add_argument("--no-capitalize", action="store_true")
    rz.add_argument("--no-hyphen", action="store_true", help="attach honorifics without a hyphen")
    rz.add_argument("--encoding")
    rz.add_argument("--project")
    rz.add_argument("--force", action="store_true", help="recompute current romaji (locked lines are kept)")
    rz.add_argument("--format", choices=list(export_svc.FORMATS))
    rz.add_argument("--output")
    rz.add_argument("--output-dir")
    rz.add_argument("--overwrite", action="store_true")
    rz.set_defaults(func=cmd_romanize)

    ev = sub.add_parser("evaluate", parents=[common],
                        help="score a project's subtitles against a reference track (chrF per time window)")
    ev.add_argument("project")
    ev.add_argument("--reference", required=True, help="media with a subtitle stream, or .ass/.srt")
    ev.add_argument("--ref-stream", type=int, help="subtitle stream index (default: first English)")
    ev.add_argument("--language", default="en")
    ev.add_argument("--start")
    ev.add_argument("--end")
    ev.add_argument("--window", type=float, default=30.0)
    ev.add_argument("--windows", action="store_true", help="include per-window texts (JSON)")
    ev.add_argument("--exclude-flags", nargs="*", help="drop lines carrying these flag codes (e.g. no_speech)")
    ev.set_defaults(func=cmd_evaluate)

    rs = sub.add_parser("resegment", parents=[common],
                        help="rebuild subtitle lines from stored raw recognition (no re-recognition)")
    rs.add_argument("project")
    rs.add_argument("--run", help="run id (default: latest finished)")
    rs.add_argument("--no-split", action="store_true")
    rs.add_argument("--no-vad-clip", action="store_true")
    rs.add_argument("--max-dur", type=float)
    rs.add_argument("--max-chars", type=int)
    rs.set_defaults(func=cmd_resegment)

    def _job_args(a):
        a.add_argument("--preset", default=presets.default_preset())
        a.add_argument("--model", help="translation model id")
        a.add_argument("--stream", type=int, help="audio stream index (default: Japanese/default track)")
        a.add_argument("--output-dir", help="where to write subtitles (default: next to each media file)")
        a.add_argument("--overwrite", action="store_true", help="replace existing subtitle files")
        a.add_argument("--redo-recognition", action="store_true",
                       help="recognise again even if a project exists (edited lines are still kept)")
        a.add_argument("--retranslate", action="store_true",
                       help="translate again lines that already have a machine translation, e.g. with another --model "
                            "(approved and hand-edited lines are kept)")
        a.add_argument("--no-consensus", action="store_true",
                       help="skip the automatic recheck of the slower half of the lines (anime-whisper + Whisper "
                            "large-v3; about 15 min an episode on the CPU, runs only when that pack is installed)")
        a.add_argument("--names", default="auto", choices=["auto", "use", "off"],
                       help="series name glossary: auto = build from all episodes and use (default)")
        a.add_argument("--polish", metavar="REVIEWER",
                       help="after translating, polish with claude | codex | local:<model id> (claude/codex send "
                            "each episode's lines to Anthropic/OpenAI through your installed CLI)")
        a.add_argument("--polish-model", help="model for the polishing CLI, e.g. opus")

    su = sub.add_parser("subtitle", parents=[common],
                        help="media → recognised, translated, verified subtitle files in one step")
    su.add_argument("media", nargs="+")
    su.add_argument("--target", default="en")
    su.add_argument("--languages", default="en", help="comma list to export: en, ja, romaji, hiragana")
    _job_args(su)
    su.set_defaults(func=cmd_subtitle)

    ba = sub.add_parser("batch", parents=[common], help="subtitle every media file under a folder (recursive)")
    ba.add_argument("folder")
    ba.set_defaults(func=cmd_batch)

    queue = sub.add_parser("queue", help="manage persistent subtitle jobs")
    actions = queue.add_subparsers(dest="queue_action", required=True)
    add = actions.add_parser("add", parents=[common], help="queue files and recursive folders")
    add.add_argument("inputs", nargs="+")
    add.set_defaults(func=cmd_queue)
    for parser in (ba, add):
        parser.add_argument("--translate", help="target language, e.g. en")
        parser.add_argument("--languages", help="comma list to export (default: the target, or ja)")
        _job_args(parser)
    for action in ("list", "run", "retry", "remove", "clear-done"):
        command = actions.add_parser(action, parents=[common])
        if action == "remove":
            command.add_argument("id", type=int)
        command.set_defaults(func=cmd_queue)

    cc = sub.add_parser("crosscheck", parents=[common],
                        help="second recogniser fixes words the first was unsure about (evidence kept)")
    cc.add_argument("project")
    cc.add_argument("--preset", default="reazon")
    cc.add_argument("--threshold", type=float, default=0.5, help="replace only below this word probability")
    cc.set_defaults(func=cmd_crosscheck)

    s = sub.add_parser("segments", parents=[common], help="list a project's segments")
    s.add_argument("project")
    s.set_defaults(func=cmd_segments)

    ed = sub.add_parser("edit", parents=[common], help="correct a segment's Japanese text or undo")
    ed.add_argument("project")
    ed.add_argument("--segment")
    ed.add_argument("--text")
    ed.add_argument("--undo", action="store_true")
    ed.set_defaults(func=cmd_edit)
    return p
