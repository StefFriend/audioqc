"""AudioQC command line interface."""

import argparse
import logging
import os
import sys

from .version import __full_name__

log = logging.getLogger("audioqc")

EPILOG = """
Measurements: SNR, speech-weighted SNR, LUFS (BS.1770-4), LNR, STI
(IEC 60268-16), true peak, spectral statistics, SHA-256 file hash.

Examples:
  audioqc recording.wav
  audioqc /path/to/folder -r -o reports/
  audioqc interview.m4a --dpi 150 --json
  audioqc --gui
"""


def _setup_console_logging(verbose=False):
    # Never crash on characters the console code page cannot show (Windows)
    for stream in (sys.stdout, sys.stderr):
        if stream is not None and hasattr(stream, "reconfigure"):
            try:
                stream.reconfigure(errors="replace")
            except Exception:
                pass
    if sys.stdout is None:
        return
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(logging.Formatter("%(message)s"))
    log.handlers[:] = [handler]
    log.setLevel(logging.DEBUG if verbose else logging.INFO)
    log.propagate = False


def build_parser():
    parser = argparse.ArgumentParser(
        prog="audioqc",
        description=f"{__full_name__} - forensic audio quality assessment",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=EPILOG,
    )
    parser.add_argument("input", nargs="?", help="audio file or folder to analyse")
    parser.add_argument("-o", "--output", default="audioqc_reports",
                        help="output folder (default: audioqc_reports)")
    parser.add_argument("--dpi", type=int, default=100,
                        help="resolution of the PDF figures (default: 100)")
    parser.add_argument("-r", "--recursive", action="store_true",
                        help="include sub-folders when the input is a folder")
    parser.add_argument("--json", action="store_true",
                        help="also write the scalar results as <name>_analysis.json")
    parser.add_argument("-v", "--verbose", action="store_true",
                        help="show loader details and tracebacks")
    parser.add_argument("--gui", action="store_true", help="open the graphical interface")
    parser.add_argument("--version", action="version", version=__full_name__)
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)

    if args.gui:
        try:
            from .gui import main as gui_main
        except ImportError as exc:
            print(f"Error launching GUI: {exc}")
            print("Install the GUI extra: pip install 'audioqc[gui]'  (or: pip install PyQt5)")
            return 1
        return gui_main()

    if not args.input:
        build_parser().print_help()
        return 1

    _setup_console_logging(args.verbose)

    from .analyzer import process_input_path
    from .ffmpeg import ffmpeg_available

    log.info("=" * 60)
    log.info(__full_name__)
    log.info("=" * 60)
    if not ffmpeg_available():
        log.info("Note: ffmpeg not found - M4A/AAC/WMA/AMR files cannot be read.")

    try:
        results = process_input_path(args.input, args.output, dpi=args.dpi,
                                     recursive=args.recursive, write_json=args.json)
    except Exception as exc:
        log.error("Error: %s", exc)
        log.debug("Traceback", exc_info=True)
        return 1

    if not results:
        log.error("\nNo files processed")
        return 1

    done = sum(1 for r in results.values() if r["status"] == "completed")
    failed = len(results) - done
    log.info("\n%s", "=" * 60)
    log.info("Completed: %d file(s)%s", done, f", failed: {failed}" if failed else "")
    log.info("Reports saved to: %s", os.path.abspath(args.output))
    return 0 if failed == 0 else 2


if __name__ == "__main__":
    sys.exit(main())
