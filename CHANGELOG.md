# Changelog

## [0.6.1] - 2026-12-15

### Added
- "i" button in the desktop app showing version, author, repository link, licence and the FFmpeg in use.

### Changed
- The Windows executables (`AudioQC.exe`, `audioqc-cli.exe`) are signed with the author's code signing
  certificate, with an RFC 3161 timestamp.
- Releases can also be published from *Actions → Release → Run workflow* with *Publish* ticked.
- Minimum Python version is 3.10.

## [0.6.0] - 2026-12-11

### Added
- Standalone builds for **Windows** (x64) and **macOS** (Apple Silicon and Intel), with FFmpeg bundled,
  produced by GitHub Actions on every `v*` tag.
- `--json` option: scalar results (incl. SHA-256, codec and decoder used) saved as `<name>_analysis.json`.
- `-r/--recursive` to include sub-folders; `--version`; `-v/--verbose`.
- GUI: drag & drop, determinate progress bar, "Open Reports Folder", sub-folder and JSON options,
  reports saved next to the input by default, safe stop between files.
- Report header now shows the codec and real bit depth of the source file.
- pytest test suite (loader, metrics incl. BS.1770 reference level, batch/CLI) and CI on Linux, Windows and macOS.
- Support for `.opus`, `.oga`, `.aif/.aiff`, `.amr`, `.3gp`, `.caf` in folder mode.

### Changed
- Code organised as an installable Python package (`pip install .`, `audioqc` / `audioqc-gui` commands,
  `python -m audioqc`). Modules: `loader`, `ffmpeg`, `metrics/` (snr, lufs, sti, spectral), `report`,
  `analyzer`, `cli`, `gui`.
- Compressed formats are decoded by calling FFmpeg directly instead of pydub; the built-in WAV reader
  replaces `wave`/`audioop`. AudioQC now runs on Python 3.13+ (where `audioop` no longer exists).
  Decoding is bit-exact with v0.5, so all measurements are unchanged.
- Messages go through Python `logging` (shown in the GUI log panel as well).
- CLI returns exit code 2 when some files in a folder failed.

### Fixed
- Folder mode processed every file twice on Windows/macOS (case-insensitive `*.wav` + `*.WAV` globbing).
- Reports overwritten when two inputs share a name (e.g. `a.wav` and `a.mp3`).
- GUI batch runs kept every result array in memory; "Stop" could kill the thread mid-write.
- A-law/mu-law fallback reader (the `wave` module cannot open G.711 WAV files).
- Importing `audioqc` as a package failed (`from version import ...`).
- Windows consoles that cannot print "✓" no longer crash the CLI.

## [0.5] - 2025-10-16
- Lower memory use in batch processing; time axes in HH:MM:SS.mmm; improved graphs.

## [0.4]
- PyQt5 GUI, folder processing, centralised version management.

## [0.3]
- Dedicated STI page, 7-page PDF, modular architecture.

## [0.2]
- LNR metric, improved SNR calculation.

## [0.1]
- Initial release with basic SNR and LUFS.
