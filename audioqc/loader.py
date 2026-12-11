"""
Audio loading for AudioQC.

Every file is reduced to a mono float64 signal in [-1, 1] plus metadata.
Loading strategies, tried in order:

1. ``soundfile`` (libsndfile): WAV/AIFF/FLAC/OGG/Opus/MP3, A-law/mu-law WAV;
2. ``ffmpeg``: everything else (M4A/AAC, WMA, AMR, 3GP, video containers...);
3. built-in WAV reader: PCM, float and G.711 (A-law/mu-law);
4. ``scipy.io.wavfile``: last-resort WAV reader.
"""

import hashlib
import logging
import os
from math import gcd

import numpy as np
from scipy.io import wavfile
from scipy.signal import resample_poly

from . import ffmpeg as _ffmpeg

try:
    import soundfile as sf

    SF_AVAILABLE = True
except Exception:  # ImportError or missing libsndfile
    sf = None
    SF_AVAILABLE = False

log = logging.getLogger("audioqc")

# Bit depth of libsndfile subtypes (None = not a fixed-point PCM depth)
_SF_BIT_DEPTH = {
    "PCM_S8": 8, "PCM_U8": 8, "PCM_16": 16, "PCM_24": 24, "PCM_32": 32,
    "FLOAT": 32, "DOUBLE": 64, "ALAW": 8, "ULAW": 8,
}


# ---------------------------------------------------------------------------
# G.711 decoding (replaces audioop.alaw2lin / audioop.ulaw2lin)
# ---------------------------------------------------------------------------
def _build_alaw_table():
    table = np.zeros(256, dtype=np.int16)
    for i in range(256):
        a = i ^ 0x55
        t = (a & 0x0F) << 4
        seg = (a & 0x70) >> 4
        if seg == 0:
            t += 8
        elif seg == 1:
            t += 0x108
        else:
            t += 0x108
            t <<= seg - 1
        table[i] = t if (a & 0x80) else -t
    return table


def _build_ulaw_table():
    table = np.zeros(256, dtype=np.int16)
    bias = 0x84
    for i in range(256):
        u = ~i & 0xFF
        t = ((u & 0x0F) << 3) + bias
        t <<= (u & 0x70) >> 4
        table[i] = (bias - t) if (u & 0x80) else (t - bias)
    return table


ALAW_TO_INT16 = _build_alaw_table()
ULAW_TO_INT16 = _build_ulaw_table()


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _to_float64_mono(x):
    """Ensure mono float64 in [-1, 1]."""
    x = np.asarray(x)
    if x.ndim > 1:
        # assume (samples, channels) or (channels, samples); make it (samples, channels)
        if x.shape[0] < x.shape[-1] and x.ndim == 2:
            x = x.T
        x = x.mean(axis=1)
    return x.astype(np.float64, copy=False)


def _resample_if_needed(x, sr, target_sr):
    """Polyphase resampling if target_sr set and != sr."""
    if target_sr is None or target_sr == sr or x.size == 0:
        return x, sr
    g = gcd(int(target_sr), int(sr))
    y = resample_poly(x, int(target_sr // g), int(sr // g))
    return y, int(target_sr)


def calculate_file_hash(filepath, chunk_size=1 << 20):
    """SHA-256 of the file contents, as a hex string."""
    sha256 = hashlib.sha256()
    with open(filepath, "rb") as f:
        for block in iter(lambda: f.read(chunk_size), b""):
            sha256.update(block)
    return sha256.hexdigest()


class AudioLoader:
    """Universal audio loader with metadata extraction."""

    def __init__(self):
        self.sf_available = SF_AVAILABLE
        self.ffmpeg_available = _ffmpeg.ffmpeg_available()

    @staticmethod
    def calculate_file_hash(filepath):
        return calculate_file_hash(filepath)

    def load_audio_universal(self, filepath, target_sr=None):
        """
        Load ``filepath`` and return a dict with:

        - ``audio``: mono float64 signal in [-1, 1]
        - ``sr``: sample rate of ``audio``
        - ``metadata``: {format, original_sr, bit_depth, channels, codec, loader}
        - ``file_hash``: SHA-256 of the original file
        - ``original_channels``
        - ``file_size``: size in MB
        """
        if not os.path.isfile(filepath):
            raise FileNotFoundError(f"File not found: {filepath}")

        result = {
            "audio": None,
            "sr": None,
            "metadata": {
                "format": os.path.splitext(filepath)[1][1:].upper(),
                "original_sr": None,
                "bit_depth": None,
                "channels": None,
                "codec": None,
                "loader": None,
            },
            "file_hash": calculate_file_hash(filepath),
            "original_channels": 1,
            "file_size": os.path.getsize(filepath) / (1024 * 1024),
        }

        errors = []
        for name, method in (
            ("soundfile", self._load_soundfile),
            ("ffmpeg", self._load_ffmpeg),
            ("wav", self._load_wave),
            ("scipy", self._load_scipy),
        ):
            try:
                if method(filepath, target_sr, result):
                    result["metadata"]["loader"] = name
                    return result
            except Exception as exc:  # try the next strategy
                errors.append(f"{name}: {exc}")
                log.debug("  %s loader failed: %s", name, exc)

        detail = "; ".join(errors) if errors else "no suitable decoder"
        if not self.ffmpeg_available:
            detail += " (ffmpeg not found: install it to read compressed formats)"
        raise RuntimeError(f"Could not load audio file: {detail}")

    # -- strategies ---------------------------------------------------------
    def _load_soundfile(self, filepath, target_sr, result):
        if not self.sf_available:
            return False
        info = sf.info(filepath)
        data, fs = sf.read(filepath, always_2d=False)
        orig_channels = data.shape[1] if data.ndim == 2 else 1
        meta = result["metadata"]
        meta["original_sr"] = fs
        meta["channels"] = orig_channels
        meta["bit_depth"] = _SF_BIT_DEPTH.get(info.subtype)
        meta["codec"] = info.subtype_info or info.subtype
        result["original_channels"] = orig_channels

        audio = _to_float64_mono(data)
        result["audio"], result["sr"] = _resample_if_needed(audio, fs, target_sr)
        return True

    def _load_ffmpeg(self, filepath, target_sr, result):
        if not self.ffmpeg_available:
            return False
        log.info("  Decoding with ffmpeg...")
        dec = _ffmpeg.decode_pcm(filepath)
        meta = result["metadata"]
        meta["original_sr"] = dec["sr"]
        meta["channels"] = dec["channels"]
        meta["bit_depth"] = dec["bit_depth"]
        meta["codec"] = dec["codec"]
        result["original_channels"] = dec["channels"]

        mono = _ffmpeg.to_mono_int16(dec["samples"], dec["sample_width"]).astype(np.float64) / 32768.0
        result["audio"], result["sr"] = _resample_if_needed(mono, dec["sr"], target_sr)
        return True

    def _load_wave(self, filepath, target_sr, result):
        """Built-in RIFF/WAVE reader: PCM 8/16/24/32-bit, float, A-law, mu-law."""
        with open(filepath, "rb") as f:
            header = f.read(12)
            if len(header) < 12 or header[:4] != b"RIFF" or header[8:12] != b"WAVE":
                return False
            fmt = None
            data = None
            while True:
                chunk = f.read(8)
                if len(chunk) < 8:
                    break
                cid, size = chunk[:4], int.from_bytes(chunk[4:8], "little")
                if cid == b"fmt ":
                    fmt = f.read(size)
                elif cid == b"data":
                    data = f.read(size)
                    break
                else:
                    f.seek(size, 1)
                if size & 1:
                    f.seek(1, 1)
        if fmt is None or data is None:
            raise RuntimeError("missing fmt or data chunk")

        tag = int.from_bytes(fmt[0:2], "little")
        n_channels = int.from_bytes(fmt[2:4], "little")
        sr = int.from_bytes(fmt[4:8], "little")
        bits = int.from_bytes(fmt[14:16], "little")
        if tag == 0xFFFE and len(fmt) >= 26:  # WAVE_FORMAT_EXTENSIBLE: sub-format GUID
            tag = int.from_bytes(fmt[24:26], "little")
        width = max(1, bits // 8)
        data = data[:len(data) - len(data) % (width * n_channels)]

        if tag == 1:  # PCM
            codec = f"PCM {bits}-bit"
            if width == 1:
                x = (np.frombuffer(data, dtype=np.uint8).astype(np.float64) - 128.0) / 128.0
            elif width == 2:
                x = np.frombuffer(data, dtype="<i2").astype(np.float64) / 32768.0
            elif width == 3:
                b = np.frombuffer(data, dtype=np.uint8).reshape(-1, 3).astype(np.int32)
                v = b[:, 0] | (b[:, 1] << 8) | (b[:, 2] << 16)
                v = np.where(v & 0x800000, v - 0x1000000, v)
                x = v.astype(np.float64) / 8388608.0
            elif width == 4:
                x = np.frombuffer(data, dtype="<i4").astype(np.float64) / 2147483648.0
            else:
                raise RuntimeError(f"unsupported PCM width: {bits} bit")
        elif tag == 3:  # IEEE float
            codec = f"{bits}-bit float"
            x = np.frombuffer(data, dtype="<f4" if width == 4 else "<f8").astype(np.float64)
        elif tag == 6:
            codec = "A-Law"
            x = ALAW_TO_INT16[np.frombuffer(data, dtype=np.uint8)].astype(np.float64) / 32768.0
        elif tag == 7:
            codec = "U-Law"
            x = ULAW_TO_INT16[np.frombuffer(data, dtype=np.uint8)].astype(np.float64) / 32768.0
        else:
            raise RuntimeError(f"unsupported WAV format tag: {tag}")

        meta = result["metadata"]
        meta["original_sr"] = sr
        meta["bit_depth"] = bits
        meta["channels"] = n_channels
        meta["codec"] = codec
        result["original_channels"] = n_channels

        if n_channels > 1:
            x = x.reshape(-1, n_channels)
        audio = _to_float64_mono(x)
        result["audio"], result["sr"] = _resample_if_needed(audio, sr, target_sr)
        return True

    def _load_scipy(self, filepath, target_sr, result):
        sr, x = wavfile.read(filepath)
        meta = result["metadata"]
        meta["original_sr"] = sr
        if x.dtype == np.uint8:
            x = (x.astype(np.float64) - 128.0) / 128.0
            meta["bit_depth"] = 8
        elif x.dtype == np.int16:
            x = x.astype(np.float64) / 32768.0
            meta["bit_depth"] = 16
        elif x.dtype == np.int32:
            x = x.astype(np.float64) / 2147483648.0
            meta["bit_depth"] = 32
        elif x.dtype in (np.float32, np.float64):
            meta["bit_depth"] = 32 if x.dtype == np.float32 else 64
            x = x.astype(np.float64, copy=False)
        else:
            x = x.astype(np.float64)
            maxv = np.max(np.abs(x)) or 1.0
            x = x / maxv

        channels = x.shape[1] if x.ndim > 1 else 1
        meta["channels"] = channels
        meta["codec"] = "PCM (scipy)"
        result["original_channels"] = channels

        audio = _to_float64_mono(x)
        result["audio"], result["sr"] = _resample_if_needed(audio, sr, target_sr)
        return True
