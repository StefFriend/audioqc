import numpy as np

from audioqc import AudioAnalyzer
from audioqc.metrics import LUFSAnalyzer

from .signals import speech_like


def test_lufs_reference_sine():
    """BS.1770: a 997 Hz sine at -20 dBFS peak reads -23.0 LUFS."""
    sr = 48000
    t = np.arange(10 * sr) / sr
    x = (10 ** (-20 / 20)) * np.sin(2 * np.pi * 997 * t)
    res = LUFSAnalyzer(x.astype(np.float32), sr, 512).calculate_lufs_and_lnr()
    assert abs(res["integrated"] - (-23.0)) < 0.1
    assert abs(res["true_peak_db"] - (-20.0)) < 0.1


def test_results_structure_and_ranges(audio_dir):
    analyzer = AudioAnalyzer(str(audio_dir / "speech16k.wav"))
    r = analyzer.analyze()
    assert 0.0 <= r["sti"]["overall_sti"] <= 1.0
    assert r["snr"]["global_snr"] > 10
    assert r["lufs"]["integrated"] < 0
    assert 0 <= r["snr"]["silence_percentage"] <= 100
    s = analyzer.summary()
    assert s["sha256"] == r["file_hash"] and s["sample_rate_hz"] == 16000
    assert set(s["sti_bands"]) and isinstance(s["band_snr_db"], dict)


def test_more_noise_lowers_snr_lnr_sti():
    sr = 16000
    clean = AudioAnalyzer(speech_like(sr, 8, noise=0.002), sr).analyze()
    noisy = AudioAnalyzer(speech_like(sr, 8, noise=0.05), sr).analyze()
    assert clean["snr"]["global_snr"] > noisy["snr"]["global_snr"]
    assert clean["lufs"]["lnr"] > noisy["lufs"]["lnr"]
    assert clean["sti"]["overall_sti"] > noisy["sti"]["overall_sti"]


def test_very_short_file_does_not_crash(audio_dir):
    r = AudioAnalyzer(str(audio_dir / "short.wav")).analyze()
    assert r["sti"]["overall_sti"] == 0.0


def test_hot_float_input_is_normalised():
    a = AudioAnalyzer(1.8 * speech_like(16000, 3), 16000)
    assert np.max(np.abs(a.audio)) <= 1.0 + 1e-6
