import sys 
import time
import cv2
from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtWidgets import (QApplication, QWidget, QVBoxLayout, QHBoxLayout, QLabel, QPushButton, QSizePolicy, QSlider, QListWidget, QMessageBox) 
from detect_threaded import Camera, Detector, Names, draw
from tracker import Tracker 
from history import History, HistoryDialog
from vocabulary import Vocabulary, VocabularyDialog
from deep_scan import ScanWorker, DeepScanDialog

class MainWindow(QWidget):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Object Vision")
        self.resize(1200, 680)
        self.setStyleSheet(""" QWidget { background-color: #516e96; color: #d8d8e6; font-size: 14px; } 
            QPushButton { background-color: #294275; border: none; border-radius: 6px; padding: 8px 16px; }
            QPushButton:hover:!disabled {background-color: #bf7caf; }
            QPushButton:disabled {background-color: #4a4a57; color: #d1c5c5; }
            QListWidget { background-color: #495447; border: none; border-radius: 6px; padding: 6px; }
            QSlider::groove:horizontal { height: 6px; background: #49495c; border-radius: 3px; }
            QSlider::handle:horizontal { background: #2055bd; width: 16px; margin: -6px 0; border-radius: 8px; }""")

        self.camera = None 
        self.detector = None
        self.tracker = None
        self.last_id = -1
        self.last_version = 0
        self.frames_shown = 0
        self.fps_start = time.time()
        self.view_fps = 0.0
        self.last_list_time = 0.0
        self.last_lines = []
        self.history = History()
        self.logged_ids = set()
        self.history_window = None
        self.vocab = Vocabulary()
        self.vocab_window = None
        self.scan_worker = None
        self.scan_frame = None

        self.video = QLabel("Press 'Start Camera' to begin")
        self.video.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.video.setMinimumSize(640, 360)
        self.video.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Ignored)
        self.video.setStyleSheet("background-color: #829fbd; color: #c1d6c7; font-size: 18px;")

        self.start_btn = QPushButton("Start Camera")
        self.stop_btn = QPushButton("Stop Camera")
        self.stop_btn.setEnabled(False)
        self.status = QLabel("Ready")

        buttons = QHBoxLayout()
        buttons.addWidget(self.start_btn)
        buttons.addWidget(self.stop_btn)
        buttons.addStretch()
        buttons.addWidget(self.status)

        left = QVBoxLayout()
        left.addWidget(self.video, 1)
        left.addLayout(buttons)

        self.count_label = QLabel("Objects: 0")
        self.count_label.setStyleSheet("font-size: 24px; font-weight: bold;")
        last_title = QLabel("Detected now")
        self.list = QListWidget()

        self.conf_label = QLabel("Confidence threshold: 25%")
        self.slider = QSlider(Qt.Orientation.Horizontal)
        self.slider.setRange(5, 95)
        self.slider.setValue(25)
 
        self.vocab_btn = QPushButton("Manage categories")
        self.deep_btn = QPushButton("Deep Scan")
        self.history_btn = QPushButton("Detections History")


        panel = QVBoxLayout()
        panel.addWidget(self.count_label)
        panel.addWidget(last_title)
        panel.addWidget(self.list, 1)
        panel.addWidget(self.conf_label)
        panel.addWidget(self.slider)
        panel.addWidget(self.deep_btn)
        panel.addWidget(self.vocab_btn)
        panel.addWidget(self.history_btn)

        panel_widget = QWidget()
        panel_widget.setLayout(panel)
        panel_widget.setFixedWidth(300)

        main = QHBoxLayout(self)
        main.addLayout(left, 1)
        main.addWidget(panel_widget)

        self.start_btn.clicked.connect(self.start_camera)
        self.stop_btn.clicked.connect(self.stop_camera)
        self.slider.valueChanged.connect(self.on_threshold)
        self.history_btn.clicked.connect(self.show_history)
        self.vocab_btn.clicked.connect(self.show_vocabulary)
        self.deep_btn.clicked.connect(self.start_deep_scan)

        self.timer = QTimer(self)
        self.timer.timeout.connect(self.update_frame)

    def start_deep_scan(self):
        if self.camera is None:
            QMessageBox.information(self, "Deep Scan", "Start the camera first.")
            return
        if self.scan_worker is not None and self.scan_worker.isRunning():
            return
        frame = self.camera.read()
        if frame is None:
            return
        self.scan_frame = frame
        self.deep_btn.setEnabled(False)
        self.deep_btn.setText("Scanning ...")
        self.scan_worker = ScanWorker(frame, list(self.vocab.names), self)
        self.scan_worker.done.connect(self.on_scan_done)
        self.scan_worker.failed.connect(self.on_scan_failed)
        self.scan_worker.start()

    def reset_deep_button(self):
        self.deep_btn.setEnabled(True)
        self.deep_btn.setText("Deep Scan")

    def on_scan_done(self, results):
        self.reset_deep_button()
        DeepScanDialog(self.scan_frame, results, self).show()

    def on_scan_failed(self, message):
        self.reset_deep_button()
        QMessageBox.warning(self, "Deep Scan failed", message)
            
    def show_history(self):
        if self.history_window is None:
            self.history_window = HistoryDialog(self.history, self)
        self.history_window.show()
        self.history_window.raise_()
        self.history_window.activateWindow()

    def show_vocabulary(self):
        if self.vocab_window is None:
            self.vocab_window = VocabularyDialog(self.vocab, self.apply_vocabulary, self)
        self.vocab_window.show()
        self.vocab_window.raise_()
        self.vocab_window.activateWindow()

    def apply_vocabulary(self, names):
        if self.detector:
            self.detector.set_vocabulary(names)
        
    def on_threshold(self, value):
        self.conf_label.setText(f"Confidence threshold: {value}%")
        if self.detector:
            self.detector.conf = value / 100

    def start_camera(self):
        self.start_btn.setEnabled(False)
        self.status.setText("Loading model...")
        QApplication.processEvents()

        try:
            self.camera = Camera()
        except SystemExit:
            self.status.setText("Could not open the webcam")
            self.start_btn.setEnabled(True)
            return
        self.detector = Detector(self.camera, "yoloe-11m-seg.pt", Names, conf = self.slider.value() / 100)
        self.tracker = Tracker()
        self.last_id, self.last_version = -1, 0
        self.timer.start(10)
        self.stop_btn.setEnabled(True)

    def stop_camera(self):
        self.timer.stop()
        if self.detector:
            self.detector.stop()
            self.detector = None
        if self.camera:
            self.camera.stop()
            self.camera = None
        self.video.clear()
        self.video.setText("Camera stopped")
        self.status.setText("Camera stopped")
        self.list.clear()
        self.last_lines = []
        self.count_label.setText("Objects: 0")
        self.start_btn.setEnabled(True)
        self.stop_btn.setEnabled(False)

    def update_object_list(self, tracks, now):
        if now - self.last_list_time < 0.5:
            return
        self.last_list_time = now

        groups = {}
        for t in tracks:
            g = groups.setdefault(t.name, [0, 0.0])
            g[0] += 1
            g[1] = max(g[1], t.conf)
        lines = [f"{name}  x{n}  (best {best:.0%})"  for name,  (n, best) in sorted(groups.items())]

        self.count_label.setText(f"Objects: {len(tracks)}")
        if lines != self.last_lines:
            self.list.clear()
            self.list.addItems(lines)
            self.last_lines = lines

    def update_frame(self):
        if self.camera is None or self.camera.counter == self.last_id:
            return
        frame = self.camera.read()
        if frame is None:
            return
        self.last_id = self.camera.counter

        now = time.time()
        detections, det_fps, version = self.detector.get()
        if version != self.last_version:
            self.tracker.update(detections, now)
            self.last_version = version
        self.tracker.ease()
        tracks = self.tracker.visible(now)
        draw(frame, tracks, now)
        self.update_object_list(tracks, now)

        for t in tracks:
            if t.id not in self.logged_ids:
                self.logged_ids.add(t.id)
                self.history.add(t.name, t.conf)

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb.shape
        image = QImage(rgb.data, w, h, ch * w, QImage.Format.Format_RGB888)
        pixmap = QPixmap.fromImage(image)
        self.video.setPixmap(pixmap.scaled(self.video.size(), Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation))
        self.frames_shown += 1
        if now - self.fps_start >= 1.0:
            self.view_fps = self.frames_shown / (now - self.fps_start)
            self.frames_shown, self.fps_start = 0, now
        self.status.setText(f"Video {self.view_fps:.0f} FPS | AI {det_fps:.1f} FPS")

    def closeEvent(self, event):
        if self.scan_worker is not None and self.scan_worker.isRunning():
            self.scan_worker.wait(30000)
        if self.history_window is not None:
            self.history_window.close()
        if self.vocab_window is not None:
            self.vocab_window.close()
        self.stop_camera()
        self.history.close()
        event.accept()


if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = MainWindow()
    window.show()
    sys.exit(app.exec())
