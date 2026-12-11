# -*- mode: python ; coding: utf-8 -*-
"""
PyInstaller spec for the standalone AudioQC builds.

Produces, in dist/:
  Windows:  AudioQC/AudioQC.exe (desktop app) + AudioQC/audioqc-cli.exe
  macOS:    AudioQC.app (the command line tool is AudioQC.app/Contents/MacOS/audioqc-cli)

FFmpeg (for M4A/AAC/WMA/AMR...) is bundled from the imageio-ffmpeg package
installed in the build environment.

Build:  pyinstaller packaging/audioqc.spec --noconfirm --clean
"""
import os
import re
import shutil
import sys

ROOT = os.path.abspath(os.path.join(SPECPATH, ".."))
sys.path.insert(0, ROOT)

with open(os.path.join(ROOT, "audioqc", "version.py"), encoding="utf-8") as f:
    VERSION = re.search(r'__version__\s*=\s*"([^"]+)"', f.read()).group(1)

IS_MAC = sys.platform == "darwin"
IS_WIN = sys.platform == "win32"

# --- FFmpeg: stage the imageio-ffmpeg binary under a fixed name ---------------
binaries = []
try:
    import imageio_ffmpeg

    src = imageio_ffmpeg.get_ffmpeg_exe()
    stage = os.path.join(workpath, "ffmpeg_stage")
    os.makedirs(stage, exist_ok=True)
    dst = os.path.join(stage, "ffmpeg.exe" if IS_WIN else "ffmpeg")
    shutil.copy2(src, dst)
    os.chmod(dst, 0o755)
    binaries.append((dst, "ffmpeg"))
    print(f"[audioqc.spec] bundling ffmpeg from {src}")
except Exception as exc:  # build still works, compressed formats then need a system ffmpeg
    print(f"[audioqc.spec] WARNING: ffmpeg not bundled ({exc})")

datas = [(os.path.join(ROOT, "audioqc", "resources"), os.path.join("audioqc", "resources"))]

EXCLUDES = [
    "tkinter", "_tkinter", "IPython", "jupyter", "notebook", "pytest", "pandas", "lxml",
    "imageio_ffmpeg", "imageio", "pydub", "PyQt5.QtWebEngineWidgets",
    "PyQt5.QtWebEngineCore", "PyQt5.QtQml", "PyQt5.QtQuick", "PyQt5.QtMultimedia",
    "PyQt5.QtBluetooth", "PyQt5.QtNetwork", "PyQt5.QtSql", "PyQt5.QtTest",
    "matplotlib.backends.backend_qt5agg", "matplotlib.backends.backend_tkagg",
]


def analysis(script):
    return Analysis(
        [os.path.join(SPECPATH, script)],
        pathex=[ROOT],
        binaries=binaries,
        datas=datas,
        hiddenimports=[],
        excludes=EXCLUDES,
        noarchive=False,
    )


a_gui = analysis("launch_gui.py")
a_cli = analysis("launch_cli.py")

icon = os.path.join(SPECPATH, "icon.icns" if IS_MAC else "icon.ico")

pyz_gui = PYZ(a_gui.pure)
exe_gui = EXE(
    pyz_gui, a_gui.scripts, [],
    exclude_binaries=True,
    name="AudioQC",
    console=False,
    icon=icon,
    upx=False,
    argv_emulation=False,
)

pyz_cli = PYZ(a_cli.pure)
exe_cli = EXE(
    pyz_cli, a_cli.scripts, [],
    exclude_binaries=True,
    name="audioqc-cli",
    console=True,
    icon=icon,
    upx=False,
)

coll = COLLECT(
    exe_gui, a_gui.binaries, a_gui.datas,
    exe_cli, a_cli.binaries, a_cli.datas,
    name="AudioQC",
    upx=False,
)

if IS_MAC:
    app = BUNDLE(
        coll,
        name="AudioQC.app",
        icon=icon,
        bundle_identifier="com.steffriend.audioqc",
        version=VERSION,
        info_plist={
            "CFBundleName": "AudioQC",
            "CFBundleDisplayName": "AudioQC",
            "CFBundleShortVersionString": VERSION,
            "CFBundleVersion": VERSION,
            "NSHighResolutionCapable": True,
            "LSMinimumSystemVersion": "11.0",
            "NSHumanReadableCopyright": "GNU GPL v3",
        },
    )
