"""
AudioQC - Forensic audio quality assessment.

Objective measurements (SNR, speech-weighted SNR, LUFS, LNR, STI, true peak,
spectral statistics) with multi-page PDF reports and SHA-256 file hashing.

Typical use::

    from audioqc import AudioAnalyzer

    analyzer = AudioAnalyzer("recording.wav")
    results = analyzer.analyze()
    analyzer.save_report("recording_analysis.pdf")
"""

from .version import __version__, __app_name__, __full_name__
from .analyzer import AudioAnalyzer, find_audio_files, process_input_path
from .loader import AudioLoader
from .metrics import SNRAnalyzer, LUFSAnalyzer, STIAnalyzer, SpectralAnalyzer
from .report import ReportGenerator

__all__ = [
    "__version__",
    "__app_name__",
    "__full_name__",
    "AudioAnalyzer",
    "AudioLoader",
    "SNRAnalyzer",
    "LUFSAnalyzer",
    "STIAnalyzer",
    "SpectralAnalyzer",
    "ReportGenerator",
    "find_audio_files",
    "process_input_path",
]
