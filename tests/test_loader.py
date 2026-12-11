import subprocess

import numpy as np
import pytest

from audioqc.ffmpeg import find_ffmpeg
from audioqc.loader import ALAW_TO_INT16, ULAW_TO_INT16, AudioLoader

# Reference values produced by CPython's audioop.alaw2lin / ulaw2lin
G711_REFERENCE = {
    0x00: (-5504, -32124), 0x55: (-8, -716), 0xD5: (8, 716), 0x2A: (-32256, -5372),
    0xAA: (32256, 5372), 0x80: (5504, 32124), 0x7F: (-848, 0), 0xFF: (848, 0),
}


def test_g711_tables_match_audioop():
    for code, (alaw, ulaw) in G711_REFERENCE.items():
        assert ALAW_TO_INT16[code] == alaw
        assert ULAW_TO_INT16[code] == ulaw


@pytest.mark.parametrize("name", ["speech16k.wav", "stereo24.wav", "alaw.wav", "ulaw.wav"])
def test_wave_fallback_matches_soundfile(audio_dir, name, monkeypatch):
    path = str(audio_dir / name)
    ref = AudioLoader().load_audio_universal(path)
    loader = AudioLoader()
    monkeypatch.setattr(loader, "sf_available", False)
    monkeypatch.setattr(loader, "ffmpeg_available", False)
    alt = loader.load_audio_universal(path)
    assert alt["metadata"]["loader"] == "wav"
    assert alt["sr"] == ref["sr"]
    np.testing.assert_allclose(alt["audio"], ref["audio"], atol=1e-7)


def test_metadata_and_hash(audio_dir):
    res = AudioLoader().load_audio_universal(str(audio_dir / "stereo24.wav"))
    meta = res["metadata"]
    assert meta["channels"] == 2 and meta["bit_depth"] == 24 and meta["original_sr"] == 48000
    assert res["audio"].ndim == 1
    assert len(res["file_hash"]) == 64


def test_missing_file_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        AudioLoader().load_audio_universal(str(tmp_path / "nope.wav"))


@pytest.mark.skipif(find_ffmpeg() is None, reason="ffmpeg not available")
def test_ffmpeg_decodes_aac(audio_dir, tmp_path):
    src = audio_dir / "stereo24.wav"
    m4a = tmp_path / "clip.m4a"
    subprocess.run([find_ffmpeg(), "-y", "-loglevel", "error", "-i", str(src),
                    "-c:a", "aac", "-b:a", "96k", str(m4a)], check=True)
    res = AudioLoader().load_audio_universal(str(m4a))
    meta = res["metadata"]
    assert meta["loader"] == "ffmpeg"
    assert meta["codec"].startswith("aac")
    assert meta["channels"] == 2 and res["sr"] == 48000
    assert res["audio"].ndim == 1 and np.max(np.abs(res["audio"])) <= 1.0
