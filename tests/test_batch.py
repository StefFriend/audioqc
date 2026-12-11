import json
import os
import shutil

from audioqc.analyzer import find_audio_files, process_input_path, report_paths
from audioqc.cli import main as cli_main


def _pdf_pages(path):
    with open(path, "rb") as f:
        data = f.read()
    return data.count(b"/Type /Page\n") + data.count(b"/Type /Page ") + data.count(b"/Type /Page>")


def test_find_audio_files_case_insensitive_no_duplicates(tmp_path):
    for name in ["a.WAV", "b.wav", "c.Mp3", "notes.txt", ".hidden.wav"]:
        (tmp_path / name).write_bytes(b"")
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "d.flac").write_bytes(b"")
    flat = [os.path.basename(p) for p in find_audio_files(tmp_path)]
    assert flat == ["a.WAV", "b.wav", "c.Mp3"]
    assert len(find_audio_files(tmp_path, recursive=True)) == 4


def test_report_paths_avoid_overwrites(tmp_path):
    files = [str(tmp_path / "x.wav"), str(tmp_path / "x.mp3"), str(tmp_path / "y.wav")]
    out = report_paths(files, "out")
    assert len(set(out.values())) == 3
    assert out[files[2]].endswith("y_analysis")


def test_single_file_pdf_and_json(audio_dir, tmp_path):
    res = process_input_path(str(audio_dir / "speech16k.wav"), str(tmp_path), write_json=True)
    (entry,) = res.values()
    assert entry["status"] == "completed"
    assert _pdf_pages(entry["output_path"]) == 7
    with open(tmp_path / "speech16k_analysis.json", encoding="utf-8") as f:
        data = json.load(f)
    assert 0 <= data["sti"] <= 1 and len(data["sha256"]) == 64


def test_folder_continues_after_bad_file(audio_dir, tmp_path):
    src = tmp_path / "in"
    src.mkdir()
    shutil.copy(audio_dir / "alaw.wav", src / "good.wav")
    (src / "broken.wav").write_bytes(b"not audio at all")
    res = process_input_path(str(src), str(tmp_path / "out"))
    status = {os.path.basename(k): v["status"] for k, v in res.items()}
    assert status == {"broken.wav": "failed", "good.wav": "completed"}


def test_cli_exit_codes(audio_dir, tmp_path):
    assert cli_main([str(audio_dir / "ulaw.wav"), "-o", str(tmp_path)]) == 0
    assert (tmp_path / "ulaw_analysis.pdf").exists()
    assert cli_main([str(tmp_path / "missing.wav"), "-o", str(tmp_path)]) == 1
