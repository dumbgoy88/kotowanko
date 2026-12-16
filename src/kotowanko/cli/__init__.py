"""Command-line interface.  Uses the same services as the GUI; one module per area (recognition, output,
songs, translation, batch, data), the argument parser in parser.py.

Exit codes: 0 ok · 1 error · 2 usage · 3 missing resource · 4 verification
failed · 130 cancelled.
"""

from __future__ import annotations

from ..asr import engines  # noqa: F401  (tests patch cli.engines)
from ..media.probe import MediaError
from ..project.store import ProjectError
from .common import EXIT_CANCEL, EXIT_ERR, EXIT_MISSING, EXIT_OK, EXIT_USAGE, EXIT_VERIFY, _err  # noqa: F401
from .parser import build_parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if not hasattr(args, "json"):
        args.json = False
    try:
        return args.func(args)
    except (FileNotFoundError, KeyError) as exc:
        _err(args, exc, EXIT_MISSING)
        return EXIT_MISSING
    except FileExistsError as exc:
        _err(args, exc, EXIT_ERR)
        return EXIT_ERR
    except (MediaError, ProjectError, RuntimeError, ValueError) as exc:
        _err(args, exc, EXIT_ERR)
        return EXIT_ERR
    except KeyboardInterrupt:
        return EXIT_CANCEL
