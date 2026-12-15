# AudioQC

[![Tests](https://github.com/StefFriend/audioqc/actions/workflows/ci.yml/badge.svg)](https://github.com/StefFriend/audioqc/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/StefFriend/audioqc)](https://github.com/StefFriend/audioqc/releases/latest)
[![Python](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
![License](https://img.shields.io/badge/License-GNU%20GPLv3-green)
![Platform](https://img.shields.io/badge/platform-Windows%20|%20macOS%20|%20Linux-lightgrey.svg)

*Forensic audio quality assessment (SNR/LUFS/LNR/STI), with **7-page** PDF reports and SHA-256 file integrity hash.*

---

## ✨ Features

* **Universal loader**

  * WAV/AIFF/FLAC/OGG/Opus/MP3 via `soundfile`, incl. **A-law/μ-law** WAV
  * **Any other format** FFmpeg can read (M4A/AAC, WMA, AMR, 3GP, CAF…); FFmpeg is bundled in the standalone apps
* **Robust SNR**

  * Adaptive silence detection, trimmed/median estimators, speech-weighted SNR (300–3400 Hz)
* **Standards-based Loudness (LUFS)**

  * ITU-R BS.1770-4 K-weighting, absolute/relative gating, momentary/short-term/integrated
* **LNR (LUFS-to-Noise Ratio)**

  * Computes average and **temporal LNR** (LU), comparing K-weighted signal LUFS to noise LUFS
* **STI (Speech Transmission Index)**

  * IEC 60268-16 modulation-transfer based **speech intelligibility** (0.00–1.00), temporal trend and per-octave band stats
  * Implementation inspired by: Costantini, G., Paoloni, A., & Todisco, M. (2010), *Objective Speech Intelligibility Measures Based on Speech Transmission Index for Forensic Applications*, AES 39th Int. Conf., Hillerød, Denmark
* **True Peak estimate**

  * 4× oversampling true-peak (dBTP) check
* **Frequency & spectral analysis**

  * Spectrogram; SNR by bands (Sub-bass → Brilliance); **spectral stats** (centroid, roll-off, ZCR)
* **Professional PDF output (A4, 7 pages)**

  1. Executive Summary (with **SHA256**)
  2. **SNR & LNR** Analysis
  3. **Loudness (LUFS)**
  4. Spectral Analysis
  5. **STI Analysis** *(dedicated page)*
  6. **Measurement Explanations**
  7. **Technical Standards Reference**
* **Practical ergonomics**

  * Auto mono conversion for multi-channel, metadata display, adjustable DPI, clean layout
* **Desktop app and command line**

  * **PyQt5** interface with drag & drop, batch processing, progress and live log
  * Standalone **Windows** and **macOS** builds (no Python needed)
  * Optional **JSON** export of all scalar results for research pipelines

---

## 📥 Download (standalone apps)

Ready-to-use builds are attached to every [GitHub Release](https://github.com/StefFriend/audioqc/releases/latest).
FFmpeg is included, so compressed formats work out of the box.

| Platform | File | How to start |
| --- | --- | --- |
| Windows 10/11 (x64) | `AudioQC-<version>-windows-x64.zip` | Unzip, run `AudioQC.exe` (command line: `audioqc-cli.exe`) |
| macOS, Apple Silicon | `AudioQC-<version>-macos-arm64.dmg` | Drag **AudioQC** to Applications |
| macOS, Intel | `AudioQC-<version>-macos-intel.dmg` | Drag **AudioQC** to Applications |

> **macOS:** the app is not notarised. On first launch right-click it and choose **Open**, or run
> `xattr -dr com.apple.quarantine /Applications/AudioQC.app`.
> The command line tool is inside the bundle: `/Applications/AudioQC.app/Contents/MacOS/audioqc-cli`.
>
> **Windows:** SmartScreen may warn about an unknown publisher: choose *More info → Run anyway*.

---

## 🔧 Installation from source

Requires Python **3.10+**.

```bash
git clone https://github.com/StefFriend/audioqc.git
cd audioqc
pip install ".[all]"          # core + GUI + bundled FFmpeg binary
# or: pip install .           # core only (WAV/FLAC/OGG/MP3/Opus)
# or: pip install -r requirements.txt
```

* `soundfile` (libsndfile) reads WAV, AIFF, FLAC, OGG/Vorbis, Opus and MP3.
* For M4A/AAC, WMA, AMR, 3GP… AudioQC needs **FFmpeg**: the `ffmpeg` extra (`imageio-ffmpeg`)
  provides it, otherwise install it system-wide (`brew install ffmpeg`, `sudo apt install ffmpeg`,
  `winget install ffmpeg`). A specific binary can be set with the `AUDIOQC_FFMPEG` environment variable.

---

## ▶️ Usage

### Desktop app

```bash
audioqc-gui            # or: audioqc --gui  /  python -m audioqc --gui
```

Choose (or drop) a file or folder, optionally a reports folder (default: `audioqc_reports` next to the
input), and press **Start Analysis**. Sub-folders and JSON export can be enabled from the options row.

### Command line

```bash
audioqc recording.wav                       # single file
audioqc /path/to/case_folder -r             # folder, including sub-folders
audioqc interview.m4a -o reports/ --dpi 150 --json
python -m audioqc recording.wav             # without installing the commands
```

| Flag | Default | Description |
| --- | ---: | --- |
| `input` | — | Audio file or folder to analyse |
| `-o, --output` | `audioqc_reports` | Output folder for the reports |
| `--dpi` | `100` | DPI of the PDF figures (higher = sharper, larger file) |
| `-r, --recursive` | off | Include sub-folders |
| `--json` | off | Also save scalar results as `<name>_analysis.json` |
| `-v, --verbose` | off | Show decoder details and tracebacks |
| `--gui` | — | Open the graphical interface |
| `--version` | — | Print the version |

Exit codes: `0` all files processed, `1` nothing processed / error, `2` some files failed.

### Python API

```python
from audioqc import AudioAnalyzer

analyzer = AudioAnalyzer("recording.wav")
results = analyzer.analyze()          # full results (arrays included)
print(analyzer.summary()["sti"])      # scalar results only
analyzer.save_report("recording_analysis.pdf")
```

### Output

* `<name>_analysis.pdf` for each file (and `<name>_analysis.json` with `--json`).
  If two inputs share a name (`a.wav`, `a.mp3`) the extension is added to keep both reports.
* PDF metadata includes title, author (AudioQC version) and the file's SHA-256.

---

## 🔊 Supported Audio Formats

* **Always:** WAV (PCM 8/16/24/32-bit, float, A-law, μ-law), AIFF, FLAC, OGG/Vorbis, Opus, MP3
* **With FFmpeg (bundled in the apps):** M4A/AAC, WMA, AMR, 3GP, CAF and anything else FFmpeg decodes

Multi-channel files are mixed to mono before analysis.

---

## 🧾 Report Contents

**Page 1 – Executive Summary**

* File metadata: format, channels, sample rate, duration, size, bit depth, **SHA256**

* Key measurements table:

  * Global SNR, **Speech-weighted SNR**, **LNR (LUFS-to-Noise)**, Integrated LUFS, Max Momentary, Max Short-term, **LRA**, **True Peak (dBTP)**, Noise Floor (dBFS & LUFS), Signal Level, **Dynamic Range**, **Crest Factor**, **Silence %**

* Waveform overview with **silence regions** shading

* Footer with analysis date & environment

**Page 2 – SNR & LNR Analysis**

* RMS energy with **Noise Floor** / **Signal Level**
* **Temporal SNR** and **Temporal LNR** timelines
* SNR by frequency band

**Page 3 – Loudness (LUFS)**

* Loudness timeline (Momentary, Short-term, Integrated line)
* LUFS distribution & amplitude histogram
* **LUFS detailed statistics** table (Integrated, Max M/ST, LRA, Noise Floor LUFS, **LNR**, **True Peak**)

**Page 4 – Spectral Analysis**

* Spectrogram (up to Nyquist)
* **Spectral statistics**: centroid, roll-off (≈85%), zero-crossing rate, peak & RMS levels

**Page 5 – STI Analysis**

* **STI over time** with mean line and quality bands
* **STI by octave band** (125–8k Hz)
* **STI distribution** with mean marker and **STI statistics** panel
* **STI interpretation guide** (Excellent → Bad ranges)

**Page 6 – Measurement Explanations**

* Plain-English notes on **SNR**, **LUFS (BS.1770-4)**, **LNR**, **STI** and an interpretation guide

**Page 7 – Technical Standards Reference**

* Matches the section below.

---

## 📐 Metrics (how they’re computed)

* **Global SNR (dB)**
  Adaptive silence detection → noise RMS (median/percentile) & signal RMS (trimmed mean) → `20·log10(signal/noise)`

* **Speech-weighted SNR**
  4th-order Butterworth band-pass **300–3400 Hz**, then SNR as above

* **LUFS** (BS.1770-4)
  K-weighting; momentary (400 ms), short-term (3 s), integrated with absolute (−70 LUFS) and relative (−10 LU) gating

* **LNR (LUFS-to-Noise, LU)**
  Compute **signal LUFS** (K-weighted) and **noise LUFS** (K-weighted; from silent/low-energy portions);
  `LNR = signal_LUFS − noise_LUFS`. Also reported **temporal LNR** over sliding windows.

* **STI (Speech Transmission Index)**
  IEC 60268-16 modulation-transfer approach across octave bands (125–8k Hz) and 14 modulation freqs (0.63–12.5 Hz).
  Output 0.00–1.00 with temporal curve and band means.
  *Implementation inspired by Costantini, Paoloni & Todisco (AES 39th, 2010).*

* **True Peak (dBTP)**
  4× oversampled peak amplitude → `20·log10(|peak|)`

* **Dynamic Range (dB)**
  Percentile range of **active** RMS frames (10th → 95th), gated by silence mask

* **LRA (LU)**
  95th − 10th percentile of short-term LUFS

* **Spectral stats**
  Spectral centroid & roll-off (≈85%), zero-crossing rate

> Note: True-peak is an estimate; for mastering-grade TP use a dedicated meter as well.

---

## 🧭 Technical Standards Reference (README aligned with report)

### Loudness Standards

* **ITU-R BS.1770-4 (2015)**
  Algorithms to measure audio programme loudness and true-peak audio level
  • Defines K-weighting filters for loudness measurement
  • Specifies gating algorithm for integrated loudness
  • True-peak measurement via oversampling
* **EBU R128 (2020)**
  Loudness normalisation and permitted maximum level of audio signals
  • Target Level: −23.0 LUFS (±0.5 LU tolerance)
  • Max True Peak: −1 dBTP
  • Loudness Range: 5–20 LU typical

### Speech Intelligibility Standards

* **IEC 60268-16 (2020)**
  Sound system equipment – Part 16: Speech transmission index
  • Defines STI calculation methodology
  • Specifies octave band weights and modulation frequencies
  • Validation procedures and measurement requirements
* **ISO 9921 (2003)**
  Ergonomics – Assessment of speech communication
  • STI application guidelines
  • Quality categories for different applications
  • Environmental correction factors

### Signal Quality Specifications

* **ITU-T P.56 (2011)**
  Objective measurement of active speech level
  • Defines speech-band filtering (300–3400 Hz)
  • Active speech level measurement methodology
* **AES17-2020**
  Standard method for digital audio engineering measurement
  • Dynamic range measurement procedures
  • Signal-to-noise ratio definitions
  • Measurement bandwidth specifications

### Streaming Platform Specifications

* **Spotify (2021):** −14 LUFS integrated, −1 dBTP max
* **Apple Music (2021):** −16 LUFS integrated, −1 dBTP max
* **YouTube (2021):** −14 LUFS integrated
* **Amazon Music (2021):** −14 to −9 LUFS integrated
* **Tidal (2021):** −14 LUFS integrated

### Measurement Notes

* All measurements in this report comply with:
  • **ITU-R BS.1770-4** for LUFS calculation
  • **IEC 60268-16** for STI measurement
  • **ITU-T P.56** for speech-weighted measurements
  • **AES17-2020** for dynamic range assessment
* **Calibration:** 0 dBFS = Full Scale Digital
* **Reference:** 1 kHz sine wave at −20 dBFS

---

## 🗂 Project Structure

```
audioqc/
├── audioqc/                  # Python package
│   ├── __main__.py           # python -m audioqc
│   ├── cli.py                # command line interface
│   ├── gui.py                # PyQt5 desktop app
│   ├── analyzer.py           # AudioAnalyzer + batch processing
│   ├── loader.py             # audio loading (soundfile / FFmpeg / WAV reader)
│   ├── ffmpeg.py             # FFmpeg discovery and decoding
│   ├── report.py             # 7-page PDF report
│   ├── version.py            # version (single source of truth)
│   ├── metrics/
│   │   ├── snr.py            # SNR, speech-weighted SNR
│   │   ├── lufs.py           # LUFS, LRA, true peak, LNR (BS.1770-4)
│   │   ├── sti.py            # STI (IEC 60268-16)
│   │   └── spectral.py       # band SNR and spectral statistics
│   └── resources/icon.png
├── tests/                    # pytest suite
├── packaging/                # PyInstaller spec, launchers, icons
├── .github/workflows/        # CI tests and release builds
├── pyproject.toml
├── requirements.txt
└── CHANGELOG.md
```

---

## 🧪 Development

```bash
pip install -e ".[dev]"
pytest
```

### Building the standalone apps

Releases are built by GitHub Actions (`.github/workflows/release.yml`):

1. Update `__version__` in `audioqc/version.py` and add a section to `CHANGELOG.md`.
2. Commit, then tag and push: `git tag v0.6.0 && git push origin v0.6.0`.
3. The workflow tests, builds Windows and macOS (Apple Silicon + Intel) apps, smoke-tests them and
   publishes a GitHub Release with the `.zip`/`.dmg` files.

The tag must match `audioqc/version.py`. Alternatively, publish from the web: *Actions → Release →
Run workflow* with **Publish** ticked creates the tag `vX.Y.Z` from `audioqc/version.py` on the selected
branch; tick **Replace** as well to rebuild an existing release (its files and notes are replaced,
the tag stays where it is). Without *Publish* the workflow only builds (unsigned workflow artifacts).

The Windows executables are signed on a self-hosted runner labelled `codesign` (the author's PC with the
code signing certificate): the release waits until that runner is online.
Local build: `pip install -r requirements.txt pyinstaller` then
`pyinstaller packaging/audioqc.spec --noconfirm --clean` (output in `dist/`).

---

## 🎛️ Tips & Tuning

* **File size vs. quality**: increase `--dpi` for sharper plots; decrease for smaller PDFs.
* **Silence detection**: percentile and minimum duration in `SNRAnalyzer.detect_silence()`.
* **Performance**: very long files benefit from a lower DPI.

---

## 🩺 Troubleshooting

* **"ffmpeg not found"** → install FFmpeg (see Installation) or use the standalone app.
* **"Could not load audio file"** → check path and permissions; run with `-v` to see each decoder's error.
* **GUI does not start from source** → `pip install PyQt5`.
* **macOS "app is damaged / cannot be opened"** → see the note in *Download*.
* **Very high/low SNR/LNR/STI** → content may be very quiet or very dynamic; check the silence regions on page 1.

---

## 🕰 Version History

See [CHANGELOG.md](CHANGELOG.md).

---

## 👤 Author

**Stefano Antonio Amico** – DIEEI, University of Catania  
GitHub: [@StefFriend](https://github.com/StefFriend)

---

## 📜 License

Copyright (C) 2025-2026 Stefano Antonio Amico

This project is licensed under the GNU General Public License v3.0 — see the [LICENSE](LICENSE) file for details.

---

## 📬 Contact

For issues or suggestions, please open an issue in this repository.
