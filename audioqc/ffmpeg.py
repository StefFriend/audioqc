"""
FFmpeg helpers for AudioQC.

Decodes any format FFmpeg understands (M4A/AAC, WMA, AMR, 3GP, ...) without
depending on pydub/audioop, which are no longer importable on Python 3.13+.

FFmpeg is looked up in this order:

1. the ``AUDIOQC_FFMPEG`` environment variable (full path to the executable);
2. the copy bundled with the standalone Windows/macOS builds;
3. the binary shipped by the optional ``imageio-ffmpeg`` package;
4. ``ffmpeg`` on the system ``PATH``.
"""

import os
import re
import shutil
import subprocess
import sys

import numpy as np

_EXE = "ffmpeg.exe" if os.name == "nt" else "ffmpeg"
_cached_path = None


def find_ffmpeg():
    """Return the path of a usable ffmpeg executable, or ``None``."""
    global _cached_path
    if _cached_path and os.path.isfile(_cached_path):
        return _cached_path

    candidates = []
    env = os.environ.get("AUDIOQC_FFMPEG")
    if env:
        candidates.append(env)

    bundle_dir = getattr(sys, "_MEIPASS", None)
    if bundle_dir:
        candidates.append(os.path.join(bundle_dir, "ffmpeg", _EXE))

    try:
        import imageio_ffmpeg  # optional dependency

        candidates.append(imageio_ffmpeg.get_ffmpeg_exe())
    except Exception:
        pass

    found = shutil.which("ffmpeg")
    if found:
        candidates.append(found)

    for path in candidates:
        if path and os.path.isfile(path):
            if os.name != "nt" and not os.access(path, os.X_OK):
                try:
                    os.chmod(path, 0o755)
                except OSError:
                    continue
            _cached_path = path
            return path
    return None


def ffmpeg_available():
    return find_ffmpeg() is not None


def ffmpeg_version():
    """First line of ``ffmpeg -version`` (e.g. "ffmpeg version 7.1"), or ``None``."""
    exe = find_ffmpeg()
    if exe is None:
        return None
    try:
        proc = subprocess.run([exe, "-hide_banner", "-version"], stdout=subprocess.PIPE,
                              stderr=subprocess.PIPE, check=False, timeout=10,
                              **_subprocess_kwargs())
        line = proc.stdout.decode("utf-8", errors="replace").splitlines()[0]
        return " ".join(line.split()[:3])
    except Exception:
        return None


def _subprocess_kwargs():
    """Hide the console window that would flash up on Windows GUI builds."""
    if os.name == "nt":
        return {"creationflags": getattr(subprocess, "CREATE_NO_WINDOW", 0)}
    return {}


_AUDIO_STREAM_RE = re.compile(r"Stream #\d+:\d+[^:]*: Audio: (.+)")


def _parse_input_stream(stderr_text):
    """Extract codec description and bit depth of the first input audio stream."""
    input_part = stderr_text.split("Output #0", 1)[0]
    match = _AUDIO_STREAM_RE.search(input_part)
    if not match:
        return None, None, None
    desc = match.group(1).strip()
    fields = [f.strip() for f in desc.split(",")]
    # drop the container tag, e.g. "aac (LC) (mp4a / 0x6134706D)" -> "aac (LC)"
    codec_name = re.sub(r"\s*\([^()]*/\s*0x[0-9A-Fa-f]+\)", "", fields[0])
    sample_fmt = None
    bit_depth = None
    for f in fields[1:]:
        m = re.match(r"^([us]\d{1,2}|flt|dbl)p?(?:\s*\((\d+) bit\))?$", f)
        if m:
            sample_fmt = f
            if m.group(2):
                bit_depth = int(m.group(2))
            elif m.group(1)[0] in "us":
                bit_depth = int(m.group(1)[1:])
            break
    codec = f"{codec_name}, {sample_fmt}" if sample_fmt else codec_name
    return codec, bit_depth, sample_fmt


def _parse_wav_header(buf):
    """Parse a (possibly streamed, size-less) WAV header produced by ffmpeg.

    Returns (channels, sample_rate, bits_per_sample, data_offset).
    """
    if len(buf) < 12 or buf[:4] not in (b"RIFF", b"RF64") or buf[8:12] != b"WAVE":
        raise RuntimeError("ffmpeg did not return WAV data")
    pos = 12
    channels = sr = bits = None
    while pos + 8 <= len(buf):
        chunk_id = buf[pos:pos + 4]
        size = int.from_bytes(buf[pos + 4:pos + 8], "little")
        body = pos + 8
        if chunk_id == b"fmt ":
            channels = int.from_bytes(buf[body + 2:body + 4], "little")
            sr = int.from_bytes(buf[body + 4:body + 8], "little")
            bits = int.from_bytes(buf[body + 14:body + 16], "little")
        elif chunk_id == b"data":
            if channels is None:
                raise RuntimeError("WAV data chunk before fmt chunk")
            return channels, sr, bits, body
        pos = body + size + (size & 1)
    raise RuntimeError("Incomplete WAV header from ffmpeg")


def probe(filepath):
    """Return the ffmpeg description of the first input audio stream.

    Returns ``(codec, bit_depth, sample_fmt)`` (any of them may be ``None``).
    """
    exe = find_ffmpeg()
    if exe is None:
        raise RuntimeError("ffmpeg not found")
    proc = subprocess.run([exe, "-nostdin", "-hide_banner", "-i", filepath],
                          stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                          check=False, **_subprocess_kwargs())
    return _parse_input_stream(proc.stderr.decode("utf-8", errors="replace"))


def _needs_s32_route(codec, sample_fmt):
    """Replicates pydub (AudioQC <= 0.5): floating-point codecs other than
    MP3/AAC were decoded to 32-bit PCM and then truncated to 16 bit."""
    if not sample_fmt or not sample_fmt.startswith(("flt", "dbl")):
        return False
    base = (codec or "").split(" ")[0].split(",")[0].lower()
    return base not in ("mp3", "mp4", "aac", "webm", "ogg")


def decode_pcm(filepath):
    """Decode the first audio stream of ``filepath`` to integer PCM.

    Returns a dict with ``samples`` (int16 or int32 array, shape
    (n, channels)), ``sample_width`` (bytes),
    ``sr``, ``channels``, ``codec`` and ``bit_depth`` (of the source stream,
    ``None`` for floating-point codecs).
    """
    exe = find_ffmpeg()
    if exe is None:
        raise RuntimeError("ffmpeg not found")

    codec, bit_depth, sample_fmt = probe(filepath)
    s32 = _needs_s32_route(codec, sample_fmt)

    cmd = [
        exe, "-nostdin", "-hide_banner", "-i", filepath,
        "-vn", "-map", "0:a:0", "-acodec", "pcm_s32le" if s32 else "pcm_s16le",
        "-f", "wav", "-",
    ]
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                          check=False, **_subprocess_kwargs())
    stderr_text = proc.stderr.decode("utf-8", errors="replace")
    if proc.returncode != 0 or not proc.stdout:
        last = stderr_text.strip().splitlines()[-1:] or ["unknown error"]
        raise RuntimeError(f"ffmpeg could not decode the file: {last[0]}")

    channels, sr, bits, offset = _parse_wav_header(proc.stdout)
    width = 4 if s32 else 2
    if bits != width * 8:
        raise RuntimeError(f"Unexpected PCM width from ffmpeg: {bits} bit")
    raw = proc.stdout[offset:]
    usable = len(raw) - (len(raw) % (width * channels))
    dtype = "<i4" if s32 else "<i2"
    samples = np.frombuffer(raw[:usable], dtype=dtype).reshape(-1, channels)

    if codec is None:
        codec, bit_depth, _ = _parse_input_stream(stderr_text)
    return {
        "samples": samples,
        "sample_width": width,
        "sr": sr,
        "channels": channels,
        "codec": codec or "unknown (via ffmpeg)",
        "bit_depth": bit_depth,
    }


def to_mono_int16(samples, sample_width):
    """Mix PCM frames to mono 16-bit exactly like pydub did in AudioQC <= 0.5
    (``set_channels(1)`` followed by ``set_sample_width(2)``).

    Stereo: ``floor(0.5 * L + 0.5 * R)`` (audioop.tomono); more channels:
    sum of ``sample // n_channels``. 32-bit data is then truncated to 16 bit
    (audioop.lin2lin). Keeping this bit-exact means reports produced with the
    new loader match those of earlier releases.
    """
    n_ch = samples.shape[1]
    bits = sample_width * 8
    lo, hi = -(1 << (bits - 1)), (1 << (bits - 1)) - 1
    if n_ch == 1:
        mono = samples[:, 0].astype(np.int64)
    elif n_ch == 2:
        s = samples.astype(np.float64)
        mono = np.floor(0.5 * s[:, 0] + 0.5 * s[:, 1]).astype(np.int64)
    else:
        mono = np.zeros(samples.shape[0], dtype=np.int64)
        for c in range(n_ch):
            mono += samples[:, c].astype(np.int64) // n_ch
        mono = np.clip(mono, lo, hi)
    if sample_width == 4:
        mono = mono >> 16
    return mono
