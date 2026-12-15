"""AudioQC graphical interface (PyQt5)."""

import logging
import os
import sys

from PyQt5.QtCore import QObject, QThread, QUrl, Qt, pyqtSignal
from PyQt5.QtGui import QDesktopServices, QFont, QIcon, QPixmap
from PyQt5.QtWidgets import (
    QApplication, QCheckBox, QFileDialog, QFrame, QGridLayout, QHBoxLayout,
    QLabel, QLineEdit, QMessageBox, QProgressBar, QPushButton, QSpinBox,
    QTextEdit, QToolButton, QVBoxLayout, QWidget,
)

from .analyzer import AUDIO_EXTENSIONS, process_input_path
from .ffmpeg import ffmpeg_available, ffmpeg_version, find_ffmpeg
from .version import (
    __affiliation__, __author__, __copyright__, __full_name__, __license__, __url__,
)

log = logging.getLogger("audioqc")

DEFAULT_REPORT_DIR = "audioqc_reports"
ICON_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "resources", "icon.png")


class _LogBridge(QObject):
    message = pyqtSignal(str)


class _QtLogHandler(logging.Handler):
    """Forward log records (from any thread) to the GUI log panel."""

    def __init__(self, bridge):
        super().__init__(logging.INFO)
        self.bridge = bridge
        self.setFormatter(logging.Formatter("%(message)s"))

    def emit(self, record):
        try:
            self.bridge.message.emit(self.format(record).strip("\n"))
        except Exception:
            pass


class AnalysisWorker(QThread):
    """Runs the analysis off the GUI thread; stops cleanly between files."""

    file_progress = pyqtSignal(int, int)  # done, total
    finished_ok = pyqtSignal(dict)
    failed = pyqtSignal(str)

    def __init__(self, input_path, output_dir, dpi, recursive, write_json):
        super().__init__()
        self.input_path = input_path
        self.output_dir = output_dir
        self.dpi = dpi
        self.recursive = recursive
        self.write_json = write_json
        self._stop = False

    def request_stop(self):
        self._stop = True

    def run(self):
        try:
            results = process_input_path(
                self.input_path, self.output_dir, dpi=self.dpi,
                recursive=self.recursive, write_json=self.write_json,
                progress=lambda i, n, _p: self.file_progress.emit(i, n),
                should_stop=lambda: self._stop,
            )
            self.finished_ok.emit(results)
        except Exception as exc:
            self.failed.emit(str(exc))


class AudioQCGUI(QWidget):
    def __init__(self):
        super().__init__()
        self.worker = None
        self._output_is_auto = True
        self._log_bridge = _LogBridge()
        self._log_bridge.message.connect(self.log_message)
        self._log_handler = _QtLogHandler(self._log_bridge)
        log.addHandler(self._log_handler)
        log.setLevel(logging.INFO)
        self.init_ui()
        self.setAcceptDrops(True)

    # -- layout -----------------------------------------------------------
    def init_ui(self):
        self.setWindowTitle(f"{__full_name__} - Forensic Audio Quality Assessment")
        self.resize(680, 560)
        layout = QVBoxLayout()

        header = QHBoxLayout()
        title = QLabel(__full_name__)
        title.setFont(QFont("Arial", 16, QFont.Bold))
        title.setAlignment(Qt.AlignCenter)
        self.btn_info = QToolButton()
        self.btn_info.setText("i")
        self.btn_info.setToolTip("About AudioQC")
        self.btn_info.setCursor(Qt.PointingHandCursor)
        self.btn_info.setFixedSize(28, 28)
        self.btn_info.setStyleSheet(
            "QToolButton { border: 2px solid #1e3a5f; border-radius: 14px; color: #1e3a5f;"
            " font: bold italic 14px 'Georgia'; background: transparent; }"
            "QToolButton:hover { background: #1e3a5f; color: white; }")
        self.btn_info.clicked.connect(self.show_about)
        # spacer of the same width keeps the title centred
        spacer = QWidget()
        spacer.setFixedSize(28, 28)
        header.addWidget(spacer)
        header.addWidget(title, stretch=1)
        header.addWidget(self.btn_info)
        layout.addLayout(header)

        subtitle = QLabel("SNR · LUFS · LNR · STI · SHA-256 — PDF reports")
        subtitle.setAlignment(Qt.AlignCenter)
        layout.addWidget(subtitle)

        separator = QFrame()
        separator.setFrameShape(QFrame.HLine)
        separator.setFrameShadow(QFrame.Sunken)
        layout.addWidget(separator)

        grid = QGridLayout()
        grid.addWidget(QLabel("Input:"), 0, 0)
        self.input_path = QLineEdit()
        self.input_path.setPlaceholderText("Audio file or folder (you can also drop it on this window)")
        self.input_path.textChanged.connect(self._suggest_output)
        grid.addWidget(self.input_path, 0, 1)

        btns = QHBoxLayout()
        self.btn_file = QPushButton("Browse File…")
        self.btn_file.clicked.connect(self.browse_file)
        btns.addWidget(self.btn_file)
        self.btn_folder = QPushButton("Browse Folder…")
        self.btn_folder.clicked.connect(self.browse_folder)
        btns.addWidget(self.btn_folder)
        grid.addLayout(btns, 1, 1)

        grid.addWidget(QLabel("Reports folder:"), 2, 0)
        self.output_path = QLineEdit()
        self.output_path.setPlaceholderText(f"Default: '{DEFAULT_REPORT_DIR}' next to the input")
        self.output_path.textEdited.connect(self._output_edited)
        grid.addWidget(self.output_path, 2, 1)
        self.btn_output = QPushButton("Browse…")
        self.btn_output.clicked.connect(self.browse_output)
        grid.addWidget(self.btn_output, 3, 1)
        layout.addLayout(grid)

        options = QHBoxLayout()
        options.addWidget(QLabel("PDF DPI:"))
        self.dpi_spinbox = QSpinBox()
        self.dpi_spinbox.setRange(50, 300)
        self.dpi_spinbox.setValue(100)
        options.addWidget(self.dpi_spinbox)
        options.addSpacing(16)
        self.chk_recursive = QCheckBox("Include sub-folders")
        options.addWidget(self.chk_recursive)
        self.chk_json = QCheckBox("Also save JSON results")
        options.addWidget(self.chk_json)
        options.addStretch()
        layout.addLayout(options)

        actions = QHBoxLayout()
        self.btn_analyze = QPushButton("Start Analysis")
        self.btn_analyze.setStyleSheet(
            "QPushButton { background-color: #1e3a5f; color: white; font-weight: bold; padding: 8px; }"
            "QPushButton:disabled { background-color: #95a5a6; }")
        self.btn_analyze.clicked.connect(self.start_analysis)
        actions.addWidget(self.btn_analyze)
        self.btn_stop = QPushButton("Stop")
        self.btn_stop.setEnabled(False)
        self.btn_stop.clicked.connect(self.stop_analysis)
        actions.addWidget(self.btn_stop)
        self.btn_open = QPushButton("Open Reports Folder")
        self.btn_open.setEnabled(False)
        self.btn_open.clicked.connect(self.open_reports)
        actions.addWidget(self.btn_open)
        layout.addLayout(actions)

        self.progress_bar = QProgressBar()
        self.progress_bar.setVisible(False)
        layout.addWidget(self.progress_bar)

        self.log_output = QTextEdit()
        self.log_output.setReadOnly(True)
        self.log_output.setFont(QFont("Courier New", 9))
        self.log_output.setPlaceholderText("Analysis progress will be shown here…")
        layout.addWidget(self.log_output, stretch=1)

        self.setLayout(layout)

        if not ffmpeg_available():
            self.log_message("Note: ffmpeg not found - M4A/AAC/WMA/AMR files cannot be read.")

    # -- helpers ------------------------------------------------------------
    def _default_output_for(self, input_path):
        base = input_path if os.path.isdir(input_path) else os.path.dirname(input_path)
        return os.path.join(base or os.getcwd(), DEFAULT_REPORT_DIR)

    def _suggest_output(self, text):
        text = text.strip()
        if self._output_is_auto and text and os.path.exists(text):
            self.output_path.setText(self._default_output_for(text))

    def _output_edited(self, _text):
        self._output_is_auto = False

    def _set_running(self, running):
        for w in (self.btn_analyze, self.btn_file, self.btn_folder, self.btn_output,
                  self.input_path, self.output_path, self.dpi_spinbox,
                  self.chk_recursive, self.chk_json):
            w.setEnabled(not running)
        self.btn_stop.setEnabled(running)
        self.progress_bar.setVisible(running)

    # -- drag and drop ------------------------------------------------------
    def dragEnterEvent(self, event):
        if event.mimeData().hasUrls():
            event.acceptProposedAction()

    def dropEvent(self, event):
        urls = [u.toLocalFile() for u in event.mimeData().urls() if u.isLocalFile()]
        if urls and not (self.worker and self.worker.isRunning()):
            self.input_path.setText(urls[0])

    # -- actions ------------------------------------------------------------
    def browse_file(self):
        patterns = " ".join(f"*{ext}" for ext in AUDIO_EXTENSIONS)
        path, _ = QFileDialog.getOpenFileName(
            self, "Select Audio File", "", f"Audio Files ({patterns});;All Files (*)")
        if path:
            self.input_path.setText(path)

    def browse_folder(self):
        path = QFileDialog.getExistingDirectory(self, "Select Folder Containing Audio Files")
        if path:
            self.input_path.setText(path)

    def browse_output(self):
        path = QFileDialog.getExistingDirectory(self, "Select Reports Folder")
        if path:
            self._output_is_auto = False
            self.output_path.setText(path)

    def start_analysis(self):
        input_path = self.input_path.text().strip()
        if not input_path:
            self.log_message("Please select an input file or folder.")
            return
        if not os.path.exists(input_path):
            self.log_message(f"Input path does not exist: {input_path}")
            return
        output_dir = self.output_path.text().strip() or self._default_output_for(input_path)
        self.output_path.setText(output_dir)

        self.log_output.clear()
        self.progress_bar.setRange(0, 0)
        self._set_running(True)
        self.btn_open.setEnabled(False)

        self.worker = AnalysisWorker(input_path, output_dir, self.dpi_spinbox.value(),
                                     self.chk_recursive.isChecked(), self.chk_json.isChecked())
        self.worker.file_progress.connect(self._on_progress)
        self.worker.finished_ok.connect(self.analysis_finished)
        self.worker.failed.connect(self.analysis_error)
        self.worker.start()

    def stop_analysis(self):
        if self.worker and self.worker.isRunning():
            self.worker.request_stop()
            self.btn_stop.setEnabled(False)
            self.log_message("Stopping after the current file…")

    def _on_progress(self, done, total):
        self.progress_bar.setRange(0, max(total, 1))
        self.progress_bar.setValue(done)
        self.progress_bar.setFormat(f"{done} / {total} files")

    def analysis_finished(self, results):
        done = sum(1 for r in results.values() if r["status"] == "completed")
        failed = [p for p, r in results.items() if r["status"] == "failed"]
        msg = f"\nFinished: {done} report(s) created"
        if failed:
            msg += f", {len(failed)} file(s) failed: " + ", ".join(os.path.basename(p) for p in failed)
        self.log_message(msg)
        self._set_running(False)
        self.btn_open.setEnabled(done > 0)

    def analysis_error(self, error_msg):
        self.log_message(f"Error: {error_msg}")
        self._set_running(False)

    def open_reports(self):
        path = self.output_path.text().strip()
        if path and os.path.isdir(path):
            QDesktopServices.openUrl(QUrl.fromLocalFile(os.path.abspath(path)))

    def about_text(self):
        ff_exe = find_ffmpeg()
        ff = (f"{ffmpeg_version() or 'available'}<br><small>{ff_exe}</small>"
              if ff_exe else "not found (M4A/AAC/WMA/AMR cannot be read)")
        return (
            f"<h2>{__full_name__}</h2>"
            "<p>Forensic audio quality assessment: SNR, speech-weighted SNR, LUFS, "
            "LNR, STI and spectral statistics, with PDF reports and SHA-256 file hashing.</p>"
            f"<p><b>Author:</b> {__author__}<br>{__affiliation__}</p>"
            f"<p><b>Repository:</b> <a href='{__url__}'>{__url__.replace('https://', '')}</a></p>"
            f"<p><b>FFmpeg:</b> {ff}</p>"
            f"<p><small>{__copyright__}<br>Licensed under the {__license__}.</small></p>"
        )

    def show_about(self):
        box = QMessageBox(self)
        box.setWindowTitle("About AudioQC")
        box.setTextFormat(Qt.RichText)
        box.setTextInteractionFlags(Qt.TextBrowserInteraction)
        box.setText(self.about_text())
        if os.path.isfile(ICON_PATH):
            box.setIconPixmap(QPixmap(ICON_PATH).scaled(
                72, 72, Qt.KeepAspectRatio, Qt.SmoothTransformation))
        box.setStyleSheet("QLabel { min-width: 400px; }")
        box.setStandardButtons(QMessageBox.Close)
        for label in box.findChildren(QLabel):
            label.setOpenExternalLinks(True)
        box.exec_()

    def log_message(self, message):
        self.log_output.append(message)
        bar = self.log_output.verticalScrollBar()
        bar.setValue(bar.maximum())

    def closeEvent(self, event):
        if self.worker and self.worker.isRunning():
            answer = QMessageBox.question(
                self, "Analysis running",
                "An analysis is still running. Quit after the current file?",
                QMessageBox.Yes | QMessageBox.No, QMessageBox.No)
            if answer != QMessageBox.Yes:
                event.ignore()
                return
            self.worker.request_stop()
            self.worker.wait()
        log.removeHandler(self._log_handler)
        event.accept()


def main():
    if hasattr(Qt, "AA_EnableHighDpiScaling"):
        QApplication.setAttribute(Qt.AA_EnableHighDpiScaling, True)
    if hasattr(Qt, "AA_UseHighDpiPixmaps"):
        QApplication.setAttribute(Qt.AA_UseHighDpiPixmaps, True)
    app = QApplication.instance() or QApplication(sys.argv)
    app.setApplicationName("AudioQC")
    if os.path.isfile(ICON_PATH):
        app.setWindowIcon(QIcon(ICON_PATH))
    window = AudioQCGUI()
    window.show()
    return app.exec_()


if __name__ == "__main__":
    sys.exit(main())
