"""Commands: models get-unidic, models install, dict."""

from __future__ import annotations

import sys

from .common import EXIT_OK, EXIT_USAGE, _print, _progress_printer


def cmd_get_unidic(args) -> int:
    from ..japanese import morph
    ok, where = morph.available()
    if ok:
        _print(args, {"installed": where}, f"UniDic already installed at {where}")
        return EXIT_OK
    info = morph.UNIDIC_INFO
    desc = (f"Source:  {info['source']}\nURL:     {info['url']}\nVersion: {info['version']}\n"
            f"Size:    {info['download_bytes'] / 2**20:.0f} MiB download, ~{info['disk_mib']} MiB on disk\n"
            f"License: {info['license']}\nDest:    {morph.unidic_dir()}")
    if not args.yes:
        _print(args, {"would_download": info, "dest": str(morph.unidic_dir())},
               desc + "\n\nRe-run with --yes to download.")
        return EXIT_USAGE
    print(desc, file=sys.stderr)
    dest = morph.install_unidic(morph.unidic_dir(), _progress_printer(args))
    _print(args, {"installed": str(dest)}, f"installed UniDic to {dest}")
    return EXIT_OK


def cmd_install_pack(args) -> int:
    from ..services import installers
    if not args.pack:
        rows = [{"id": p.id, "title": p.title, "installed": p.installed(), "download_mib": round(p.download_mib),
                 "disk_mib": round(p.disk_mib), "license": p.license} for p in installers.packs()]
        _print(args, rows, "\n".join(f"{'✓' if r['installed'] else ' '} {r['id']:16} {r['title']} "
                                     f"(~{r['disk_mib']} MiB; {r['license']})" for r in rows))
        return EXIT_OK
    try:
        p = installers.get(args.pack)
    except KeyError as e:
        print(e.args[0], file=sys.stderr)
        return EXIT_USAGE
    if p.installed():
        _print(args, {"installed": p.id}, f"{p.title} is already installed")
        return EXIT_OK
    if not args.yes:
        _print(args, {"would_install": p.id, "source": p.source, "download_mib": round(p.download_mib),
                      "disk_mib": round(p.disk_mib), "license": p.license},
               p.describe() + "\n\nRe-run with --yes to download and install.")
        return EXIT_USAGE
    print(p.describe(), file=sys.stderr)
    p.install(_progress_printer(args), None)
    _print(args, {"installed": p.id}, f"installed {p.title}")
    return EXIT_OK


def cmd_dict(args) -> int:
    import sqlite3
    from dataclasses import asdict

    from ..japanese import dictionary as d

    op = args.operation
    try:
        if op == "install":
            print(d.LICENSE, file=sys.stderr)
            for filename, size in d.SOURCES.values():
                print(f"{d.BASE}{filename} (~{size:,} bytes)", file=sys.stderr, flush=True)
            d.install(progress=_progress_printer(args))
        if op in ("install", "info"):
            data = d.info()
            lines = [data["license"], f"{data['path']} ({data['index_bytes']:,} bytes)",
                     f"Built {data['built']} (schema {data['schema']})"]
            for key, source in data["sources"].items():
                lines.append(f"{key}  {data['counts'][key]:,} entries  {source['bytes']:,} bytes  "
                             f"{source['date']}  {source['source']}")
            human = "\n".join(lines)
        elif op == "kanji":
            item = d.kanji(args.text)
            data = asdict(item) if item else None
            human = "\n".join(f"{k}: {', '.join(v) if isinstance(v, list) else v}"
                              for k, v in data.items() if v) if data else "No matches"
        elif op == "export-anki":
            from ..services.study import export_anki
            count = export_anki(args.project, args.output, source_id=args.source_id, min_len=args.min_len,
                                include_names=args.include_names, overwrite=args.overwrite)
            data = dict(notes=count, path=args.output)
            human = f"{count} notes written to {args.output}"
        else:
            entries = d.names(args.text) if op == "names" else d.lookup_text(args.text)
            data = [asdict(e) for e in entries]
            lines = []
            for e in entries:
                meaning = ", ".join(e.translations) if op == "names" else "; ".join(
                    ", ".join(s.glosses) for s in e.senses)
                lines.append(f"{'、'.join(e.kanji)} 【{'、'.join(e.readings)}】 {meaning}")
            human = "\n".join(lines) or "No matches"
        _print(args, data, human)
        return EXIT_OK
    except (FileNotFoundError, FileExistsError):
        raise
    except (sqlite3.Error, OSError) as exc:
        raise RuntimeError(str(exc)) from exc
