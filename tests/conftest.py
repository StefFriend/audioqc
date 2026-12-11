import numpy as np
import pytest
import soundfile as sf

from .signals import speech_like


@pytest.fixture(scope="session")
def audio_dir(tmp_path_factory):
    d = tmp_path_factory.mktemp("audio")
    sf.write(d / "speech16k.wav", speech_like(16000, 8), 16000, subtype="PCM_16")
    st = speech_like(48000, 5, seed=1)
    sf.write(d / "stereo24.wav", np.stack([st, 0.8 * st], axis=1), 48000, subtype="PCM_24")
    sf.write(d / "alaw.wav", speech_like(8000, 4, seed=2), 8000, subtype="ALAW")
    sf.write(d / "ulaw.wav", speech_like(8000, 4, seed=3), 8000, subtype="ULAW")
    sf.write(d / "short.wav", speech_like(8000, 0.3, seed=4), 8000, subtype="PCM_16")
    return d
