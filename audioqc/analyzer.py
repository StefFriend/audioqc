"""
AudioQC analysis coordinator.

``AudioAnalyzer`` loads one file, runs every measurement and writes the PDF
(and optionally JSON) report. ``process_input_path`` handles single files and
folders and is shared by the command line and the GUI.
"""

import gc
import json
import logging
import os
from datetime import datetime

import numpy as np
import matplotlib

matplotlib.use("Agg")  # non-interactive backend: safe in worker threads and frozen apps
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.backends.backend_pdf import PdfPages  # noqa: E402

from .version import __version__, __full_name__  # noqa: E402
from .loader import AudioLoader  # noqa: E402
from .metrics import SNRAnalyzer, LUFSAnalyzer, STIAnalyzer, SpectralAnalyzer  # noqa: E402
from .report import ReportGenerator  # noqa: E402

log = logging.getLogger("audioqc")

#: File extensions picked up when a folder is analysed (lower case).
AUDIO_EXTENSIONS = (
    ".wav", ".mp3", ".m4a", ".flac", ".aac", ".ogg", ".oga", ".opus", ".wma",
    ".aif", ".aiff", ".amr", ".3gp", ".caf",
)

A4_PORTRAIT = (8.27, 11.69)


class AudioAnalyzer:
    """
    Objective audio measurements on a single file (or a NumPy signal):
    SNR, speech-weighted SNR, LUFS/LRA/true peak, LNR, STI and spectral stats.
    """

    def __init__(self, audio_file, sr=None):
        self.loader = AudioLoader()

        if isinstance(audio_file, (str, os.PathLike)):
            audio_file = os.fspath(audio_file)
            self.filename = os.path.basename(audio_file)
            self.filepath = audio_file
            log.info("  Loading: %s", self.filename)

            audio_data = self.loader.load_audio_universal(audio_file, sr)
            self.audio = audio_data["audio"]
            self.sr = audio_data["sr"]
            self.metadata = audio_data["metadata"]
            self.file_hash = audio_data["file_hash"]
            self.original_channels = audio_data["original_channels"]
            self.file_size = audio_data["file_size"]

            log.info("  SHA256: %s", self.file_hash)
            if self.original_channels > 1:
                log.info("  Mixed %d channels to mono", self.original_channels)
        else:
            self.filename = "Audio Stream"
            self.filepath = None
            self.file_hash = "N/A"
            audio = np.asarray(audio_file)
            if audio.ndim > 1:
                audio = audio.mean(axis=1) if audio.shape[0] > audio.shape[1] else audio.mean(axis=0)
            self.audio = audio
            self.sr = sr if sr else 44100
            self.original_channels = 1
            self.metadata = {}
            self.file_size = 0

        # Analysis works on float32 in [-1, 1]
        if self.audio.dtype != np.float32:
            self.audio = self.audio.astype(np.float32)
        max_val = np.max(np.abs(self.audio)) if self.audio.size else 0.0
        if max_val > 1.0:
            self.audio = self.audio / max_val

        self.duration = len(self.audio) / self.sr
        log.info("  Duration: %.2fs, Sample rate: %dHz", self.duration, self.sr)

        # Analysis parameters
        self.frame_length = 2048
        self.hop_length = 512
        self.results = {}

        self.snr_analyzer = SNRAnalyzer(self.audio, self.sr, self.frame_length, self.hop_length)
        self.lufs_analyzer = LUFSAnalyzer(self.audio, self.sr, self.hop_length)
        self.sti_analyzer = STIAnalyzer(self.audio, self.sr)
        self.spectral_analyzer = SpectralAnalyzer(self.audio, self.sr, self.frame_length)

        self.report_generator = None
        self.dpi = 100
        self.analysis_date = None

    # ------------------------------------------------------------------
    # Analysis
    # ------------------------------------------------------------------
    def analyze(self):
        """Run all analyses and return the results dict."""
        log.info("  Running analysis...")
        self.analysis_date = datetime.now()

        self.results["snr"] = self.snr_analyzer.calculate_snr()
        self.results["lufs"] = self.lufs_analyzer.calculate_lufs_and_lnr(
            self.results["snr"]["silence_mask"]
        )
        self.results["sti"] = self.sti_analyzer.compute_sti()

        bands_results = self.spectral_analyzer.analyze_frequency_bands()
        self.results["bands"] = bands_results["bands"]
        self.results["spectral"] = bands_results
        self.results["stats"] = self.spectral_analyzer.calculate_statistics(
            self.results["snr"]["crest_factor"]
        )

        self.results["metadata"] = self.metadata
        self.results["file_hash"] = self.file_hash
        return self.results

    def summary(self):
        """Scalar results only (JSON-serialisable), e.g. for batch statistics."""
        if not self.results:
            self.analyze()
        r = self.results
        snr, lufs, sti, stats = r["snr"], r["lufs"], r["sti"], r["stats"]
        return {
            "file": self.filename,
            "path": os.path.abspath(self.filepath) if self.filepath else None,
            "sha256": self.file_hash,
            "audioqc_version": __version__,
            "analysis_date": self.analysis_date.isoformat(timespec="seconds") if self.analysis_date else None,
            "duration_s": float(self.duration),
            "sample_rate_hz": int(self.sr),
            "format": self.metadata.get("format"),
            "codec": self.metadata.get("codec"),
            "decoder": self.metadata.get("loader"),
            "channels": self.metadata.get("channels"),
            "bit_depth": self.metadata.get("bit_depth"),
            "file_size_mb": float(self.file_size),
            "snr_db": snr["global_snr"],
            "speech_weighted_snr_db": snr["speech_weighted_snr"],
            "noise_floor_dbfs": snr["noise_floor"],
            "signal_level_dbfs": snr["signal_level"],
            "crest_factor_db": snr["crest_factor"],
            "silence_percent": snr["silence_percentage"],
            "lufs_integrated": lufs["integrated"],
            "lufs_max_momentary": lufs["max_momentary"],
            "lufs_max_short_term": lufs["max_short_term"],
            "lra_lu": lufs["lra"],
            "true_peak_dbtp": lufs["true_peak_db"],
            "noise_floor_lufs": lufs["noise_floor_lufs"],
            "lnr_lu": lufs["lnr"],
            "sti": sti["overall_sti"],
            "sti_min": sti["sti_min"],
            "sti_max": sti["sti_max"],
            "sti_std": sti["sti_std"],
            "sti_bands": {str(k): v for k, v in sti["band_sti"].items()},
            "dynamic_range_db": stats["dynamic_range"],
            "spectral_centroid_hz": stats["spectral_centroid"],
            "spectral_rolloff_hz": stats["spectral_rolloff"],
            "zero_crossing_rate": stats["zcr"],
            "band_snr_db": {b["name"]: b["snr"] for b in r["bands"]},
        }

    # ------------------------------------------------------------------
    # Reports
    # ------------------------------------------------------------------
    def create_report(self):
        """Build the report pages and return the list of figures."""
        log.info("  Generating analysis report...")
        if not self.results:
            self.analyze()

        report_data = {
            "filename": self.filename,
            "filepath": self.filepath,
            "file_hash": self.file_hash,
            "file_size": self.file_size,
            "duration": self.duration,
            "sr": self.sr,
            "audio": self.audio,
            "frame_length": self.frame_length,
            "hop_length": self.hop_length,
            "results": self.results,
            "metadata": self.metadata,
            "dpi": self.dpi,
            "analysis_date": self.analysis_date,
        }
        self.report_generator = ReportGenerator(report_data)
        return self.report_generator.create_all_pages()

    def save_report(self, output_path):
        """Save the PDF report (fixed A4 pages, no auto-cropping)."""
        figures = self.create_report()

        with matplotlib.rc_context({"savefig.bbox": "standard",
                                    "figure.constrained_layout.use": False}):
            with PdfPages(output_path) as pdf:
                for fig in figures:
                    fig.set_size_inches(*A4_PORTRAIT)
                    pdf.savefig(fig, dpi=self.dpi, bbox_inches=None, facecolor="white")
                    plt.close(fig)

                info = pdf.infodict()
                info["Title"] = f"Audio Analysis - {self.filename}"
                info["Author"] = __full_name__
                info["Subject"] = "AudioQC Analysis Report"
                info["Keywords"] = f"Audio, Analysis, SNR, LUFS, LNR, STI, SHA256 {self.file_hash}"
                info["CreationDate"] = datetime.now()

        size_mb = os.path.getsize(output_path) / (1024 * 1024)
        log.info("  Report saved: %s (%.2f MB)", output_path, size_mb)
        return self.results

    def save_json(self, output_path):
        """Save the scalar results as JSON."""
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(self.summary(), f, indent=2, ensure_ascii=False, default=_json_default)
        log.info("  JSON saved: %s", output_path)

    def cleanup(self):
        """Drop references to large arrays so batch runs keep memory flat."""
        for attr in ("snr_analyzer", "lufs_analyzer", "sti_analyzer",
                     "spectral_analyzer", "report_generator"):
            setattr(self, attr, None)
        if isinstance(getattr(self, "results", None), dict):
            for value in self.results.values():
                if isinstance(value, dict):
                    value.clear()
            self.results.clear()
        self.audio = None


def _json_default(obj):
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    return str(obj)


# ----------------------------------------------------------------------
# Batch helpers (shared by CLI and GUI)
# ----------------------------------------------------------------------
def find_audio_files(folder, recursive=False):
    """Sorted list of audio files in ``folder`` (case-insensitive extensions).

    Each file is listed once, also on case-insensitive file systems
    (Windows/macOS), where globbing ``*.wav`` and ``*.WAV`` returned duplicates.
    """
    found = []
    if recursive:
        for root, dirs, files in os.walk(folder):
            dirs[:] = sorted(d for d in dirs if not d.startswith("."))
            for name in files:
                if not name.startswith(".") and os.path.splitext(name)[1].lower() in AUDIO_EXTENSIONS:
                    found.append(os.path.join(root, name))
    else:
        with os.scandir(folder) as it:
            for entry in it:
                if (entry.is_file() and not entry.name.startswith(".")
                        and os.path.splitext(entry.name)[1].lower() in AUDIO_EXTENSIONS):
                    found.append(entry.path)
    return sorted(found, key=lambda p: p.lower())


def report_paths(files, output_dir, base_dir=None):
    """Map each input file to its ``<name>_analysis`` output path (no extension).

    When two inputs share a name (``a.wav``/``a.mp3``, or the same name in
    different sub-folders) the extension and/or sub-folder is added so that no
    report overwrites another.
    """
    def stem(path):
        return os.path.splitext(os.path.basename(path))[0]

    def rel_prefix(path):
        if not base_dir:
            return ""
        rel = os.path.relpath(os.path.dirname(path), base_dir)
        return "" if rel == "." else rel.replace(os.sep, "_") + "_"

    names = {}
    for path in files:
        names.setdefault((rel_prefix(path) + stem(path)).lower(), []).append(path)

    out = {}
    for _, group in names.items():
        for path in group:
            name = rel_prefix(path) + stem(path)
            if len(group) > 1:
                name += "_" + os.path.splitext(path)[1][1:].lower()
            out[path] = os.path.join(output_dir, f"{name}_analysis")
    return out


def process_input_path(input_path, output_dir, dpi=100, recursive=False,
                       write_json=False, progress=None, should_stop=None):
    """Analyse a file or every audio file in a folder.

    ``progress(index, total, path)`` is called before each file and
    ``should_stop()`` is checked between files. Returns
    ``{path: {"status": "completed"|"failed", "output_path", "error"}}``.
    Only paths and status are kept, never the analysis arrays, so memory
    stays flat on large folders.
    """
    if os.path.isfile(input_path):
        files = [input_path]
        base_dir = None
    elif os.path.isdir(input_path):
        files = find_audio_files(input_path, recursive=recursive)
        base_dir = input_path if recursive else None
        if not files:
            log.warning("No audio files found in: %s", input_path)
            return {}
        log.info("Found %d audio files", len(files))
    else:
        raise FileNotFoundError(f"Input path does not exist: {input_path}")

    os.makedirs(output_dir, exist_ok=True)
    outputs = report_paths(files, output_dir, base_dir)
    results = {}

    for i, path in enumerate(files):
        if should_stop and should_stop():
            log.info("Stopped by user.")
            break
        if progress:
            progress(i, len(files), path)
        log.info("\n[%d/%d] Processing: %s", i + 1, len(files), os.path.basename(path))

        base = outputs[path]
        analyzer = None
        try:
            analyzer = AudioAnalyzer(path)
            analyzer.dpi = dpi
            analyzer.save_report(base + ".pdf")
            if write_json:
                analyzer.save_json(base + ".json")
            results[path] = {"status": "completed", "output_path": base + ".pdf", "error": None}
        except Exception as exc:
            log.error("  Error processing %s: %s", os.path.basename(path), exc)
            log.debug("Traceback", exc_info=True)
            results[path] = {"status": "failed", "output_path": None, "error": str(exc)}
        finally:
            if analyzer is not None:
                analyzer.cleanup()
            del analyzer
            plt.close("all")
            gc.collect()

    if progress:
        progress(len(files), len(files), None)
    return results
