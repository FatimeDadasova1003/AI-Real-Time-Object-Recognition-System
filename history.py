import sqlite3
import time

from PySide6.QtCore import QTimer
from PySide6.QtWidgets import (QDialog, QVBoxLayout, QLabel, QTableWidget, QTableWidgetItem, QPushButton, QHeaderView)


class History:
    def __init__(self, path = "history.db"):
        self.db = sqlite3.connect(path)
        self.db.execute(""" 
                CREATE TABLE IF NOT EXISTS detections (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                time REAL NOT NULL,
                name TEXT NOT NULL, 
                confidence REAL NOT NULL)""")
        self.db.commit()

    def add(self, name, confidence):
        self.db.execute("INSERT INTO detections (time, name, confidence) VALUES (?, ?, ?)", (time.time(), name, confidence))
        self.db.commit()

    def latest(self, limit = 200):
        return self.db.execute(
            "SELECT time, name, confidence FROM detections ORDER BY id DESC LIMIT ?", (limit, )).fetchall()

    def count(self):
        return self.db.execute("SELECT COUNT(*) FROM detections").fetchone()[0]

    def clear(self):
        self.db.execute("DELETE FROM detections")
        self.db.commit()

    def close(self):
        self.db.close()

class HistoryDialog(QDialog):
    def __init__(self, history, parent = None):
        super().__init__(parent)
        self.history = history
        self.last_total = -1
        self.setWindowTitle("Detections history")
        self.resize(520, 480)
       

        self.info = QLabel()
        self.table = QTableWidget(0, 3)
        self.table.setHorizontalHeaderLabels(["Time", "Object", "Confidence"])
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.clear_btn = QPushButton("Clear History")
        self.clear_btn.clicked.connect(self.clear)

        layout = QVBoxLayout(self)
        layout.addWidget(self.info)
        layout.addWidget(self.table, 1)
        layout.addWidget(self.clear_btn)

        self.timer = QTimer(self)
        self.timer.timeout.connect(self.refresh)

    def showEvent(self, event):
        self.refresh(force = True)
        self.timer.start(1000)
        super().showEvent(event)

    def hideEvent(self, event):
        self.timer.stop()
        super().hideEvent(event)
    
    def refresh(self, force = False):
        total = self.history.count()
        if total == self.last_total and not force:
            return
        self.last_total = total


        rows = self.history.latest(200)
        self.table.setRowCount(len(rows))
        for r, (t, name, conf) in enumerate(rows):
            stamp = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(t))
            self.table.setItem(r, 0, QTableWidgetItem(stamp))
            self.table.setItem(r, 1, QTableWidgetItem(name))
            self.table.setItem(r, 2, QTableWidgetItem(f"{conf:.0%}"))
        self.info.setText(f"{self.history.count()} records saved"  f"(showing the latest {len(rows)})")

    def clear(self):
        self.history.clear()
        self.refresh(force = True)
